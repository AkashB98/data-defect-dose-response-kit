"""The dose-response experiment: 16 arms x 10 paired seeds.

Arms: clean; label_noise / near_duplicate / class_imbalance /
stale_vocabulary at 3 doses each; plus a matched unique-row control
for each near-duplicate dose. The same seed set is used for every arm
(paired), and every arm trains on 400 row presentations.
"""
import random
import statistics

from . import defects
from .generator import CLASSES, clean_train, make_split
from .model import NaiveBayes, evaluate

SEEDS = [11, 22, 33, 44, 55, 66, 77, 88, 99, 111]
N_TRAIN = 400


def _arm_rows(pool, clean, arm, dose, seed):
    # Deterministic per-arm RNG offset (never hash(): it is randomised
    # per process and would break byte-stable evals).
    offset = ARM_SPECS.index((arm, dose)) if (arm, dose) in ARM_SPECS else 0
    rng = random.Random(seed * 10007 + offset * 131)
    if arm == "clean":
        return list(clean), len({t for t, _ in clean})
    if arm == "label_noise":
        return defects.apply_label_noise(clean, dose, rng), len({t for t, _ in clean})
    if arm == "near_duplicate":
        rows, u = defects.apply_near_duplicates(clean, dose, rng)
        return rows, u
    if arm == "near_duplicate_control":
        rows, u = defects.duplicate_control(clean, dose, rng)
        return rows, u
    if arm == "class_imbalance":
        rows = defects.apply_class_imbalance(pool, dose)
        return rows, len({t for t, _ in rows})
    if arm == "stale_vocabulary":
        return defects.apply_stale_vocabulary(clean, dose, rng), len({t for t, _ in clean})
    raise ValueError(arm)


ARM_SPECS = (
    [("clean", None)]
    + [("label_noise", d) for d in defects.LABEL_NOISE_DOSES]
    + [("near_duplicate", d) for d in defects.DUPLICATE_DOSES]
    + [("near_duplicate_control", d) for d in defects.DUPLICATE_DOSES]
    + [("class_imbalance", d) for d in defects.IMBALANCE_DOSES]
    + [("stale_vocabulary", d) for d in defects.STALE_DOSES]
)


def arm_name(arm, dose):
    return "clean" if dose is None else f"{arm}_{dose}"


def run_experiment(seeds=SEEDS):
    per_arm = {}
    overlap_ok = True
    for arm, dose in ARM_SPECS:
        name = arm_name(arm, dose)
        accs, recalls, uniques, steps_set, rows_set = [], [], [], set(), set()
        for seed in seeds:
            pool, test = make_split(seed)
            if {t for t, _ in pool} & {t for t, _ in test}:
                overlap_ok = False
            clean = clean_train(pool)
            rows, unique_n = _arm_rows(pool, clean, arm, dose, seed)
            model = NaiveBayes().fit(rows)
            acc, rec = evaluate(model, test)
            accs.append(round(acc, 4))
            recalls.append(rec)
            uniques.append(unique_n)
            steps_set.add(model.steps)
            rows_set.add(len(rows))
        per_arm[name] = {
            "arm": arm,
            "dose": dose,
            "mean_accuracy": round(statistics.mean(accs), 4),
            "std_accuracy": round(statistics.pstdev(accs), 4) if len(accs) > 1 else 0.0,
            "per_seed_accuracy": accs,
            "mean_recall": {CLASSES[c]: round(statistics.mean(r[c] for r in recalls), 4)
                            for c in range(len(CLASSES))},
            "mean_unique_rows": round(statistics.mean(uniques), 1),
            "training_steps": sorted(steps_set),
            "train_rows": sorted(rows_set),
        }
    clean_acc = per_arm["clean"]["mean_accuracy"]
    checks = {
        "zero_train_test_overlap": overlap_ok,
        "clean_accuracy_in_85_92_range": 0.85 <= clean_acc <= 0.92,
        "all_arms_400_rows_400_steps": all(
            a["train_rows"] == [N_TRAIN] and a["training_steps"] == [N_TRAIN]
            for a in per_arm.values()),
        "label_noise_monotone_decreasing": _monotone(per_arm, "label_noise"),
        "stale_vocabulary_monotone_decreasing": _monotone(per_arm, "stale_vocabulary"),
        "imbalance_minority_recall_decreasing": _minority_monotone(per_arm),
        "duplicate_unique_rows_decreasing": (
            per_arm["near_duplicate_0.3"]["mean_unique_rows"]
            > per_arm["near_duplicate_0.5"]["mean_unique_rows"]
            > per_arm["near_duplicate_0.7"]["mean_unique_rows"]),
    }
    return {
        "task": "synthetic support-ticket intent classification (4 classes)",
        "model": "multinomial Naive Bayes over token counts, from scratch, stdlib only",
        "seeds": list(seeds),
        "n_seeds": len(seeds),
        "chance_accuracy": 0.25,
        "arms": per_arm,
        "checks": checks,
        "notes": ("Paired seeds across arms; 400 rows / 400 training steps per arm. "
                  "near_duplicate_control matches the defect arm's unique-row count "
                  "with uniform cycling. class_imbalance is led by minority-class "
                  "(shipping) recall. stale_vocabulary keeps labels correct; only "
                  "the words are outdated."),
    }


def _monotone(per_arm, prefix):
    vals = [per_arm[k]["mean_accuracy"] for k in sorted(
        (k for k in per_arm if k.startswith(prefix + "_")),
        key=lambda k: float(k.rsplit("_", 1)[1]))]
    return all(a >= b for a, b in zip(vals, vals[1:]))


def _minority_monotone(per_arm):
    # doses are listed 0.25, 0.15, 0.10 in the arm names; sort descending
    keys = ["class_imbalance_0.25", "class_imbalance_0.15", "class_imbalance_0.1"]
    vals = [per_arm[k]["mean_recall"]["shipping"] for k in keys]
    return all(a >= b for a, b in zip(vals, vals[1:]))
