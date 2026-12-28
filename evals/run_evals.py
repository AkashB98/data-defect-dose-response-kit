"""Golden evals for data-defect-dose-response-kit.

Runs the full 16-arm x 10-seed experiment, writes eval_report.json at
the repo root, and asserts the golden values pinned from the real run
below (tolerance +/- 0.005 on mean accuracy / minority recall -- the
pipeline is fully seeded, so repeated runs should match exactly).
Also asserts the structural checks (zero overlap, equal rows/steps,
clean arm in the declared 85-92% band, monotone dose-responses).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from defect_dose.experiment import run_experiment

TOL = 0.005
# (mean_accuracy, minority/shipping recall) pinned from the real run.
GOLDEN = {
    "class_imbalance_0.1": (0.814, 0.44),
    "class_imbalance_0.15": (0.8445, 0.568),
    "class_imbalance_0.25": (0.862, 0.642),
    "clean": (0.8935, 0.878),
    "label_noise_0.1": (0.882, 0.854),
    "label_noise_0.2": (0.8455, 0.838),
    "label_noise_0.3": (0.811, 0.758),
    "near_duplicate_0.3": (0.8965, 0.888),
    "near_duplicate_0.5": (0.8795, 0.874),
    "near_duplicate_0.7": (0.859, 0.872),
    "near_duplicate_control_0.3": (0.8975, 0.896),
    "near_duplicate_control_0.5": (0.888, 0.892),
    "near_duplicate_control_0.7": (0.8575, 0.87),
    "stale_vocabulary_0.3": (0.895, 0.896),
    "stale_vocabulary_0.6": (0.8935, 0.886),
    "stale_vocabulary_0.9": (0.866, 0.856),
}

CASES = []


def case(name):
    def deco(fn):
        CASES.append((name, fn))
        return fn
    return deco


R = run_experiment()
OUT = Path(__file__).resolve().parent.parent / "eval_report.json"
OUT.write_text(json.dumps(R, indent=2, sort_keys=True) + "\n", encoding="utf-8")


@case("golden: all 16 arm accuracies + shipping recalls match pins")
def _():
    assert set(GOLDEN) == set(R["arms"]), (set(GOLDEN) ^ set(R["arms"]))
    for name, (acc, rec) in GOLDEN.items():
        a = R["arms"][name]
        assert abs(a["mean_accuracy"] - acc) <= TOL, (name, a["mean_accuracy"], acc)
        assert abs(a["mean_recall"]["shipping"] - rec) <= TOL, (name, a["mean_recall"]["shipping"], rec)


@case("clean arm in declared 85-92% band")
def _():
    assert 0.85 <= R["arms"]["clean"]["mean_accuracy"] <= 0.92


@case("zero train/test overlap")
def _():
    assert R["checks"]["zero_train_test_overlap"] is True


@case("every arm: 400 rows, 400 training steps")
def _():
    assert R["checks"]["all_arms_400_rows_400_steps"] is True
    for a in R["arms"].values():
        assert a["train_rows"] == [400] and a["training_steps"] == [400]


@case("label noise: monotone accuracy drop with dose")
def _():
    assert R["checks"]["label_noise_monotone_decreasing"] is True
    assert R["arms"]["label_noise_0.3"]["mean_accuracy"] < R["arms"]["clean"]["mean_accuracy"] - 0.05


@case("class imbalance: minority recall collapses while accuracy hides it")
def _():
    assert R["checks"]["imbalance_minority_recall_decreasing"] is True
    a = R["arms"]["class_imbalance_0.1"]
    assert a["mean_recall"]["shipping"] < 0.50
    assert a["mean_accuracy"] > 0.78  # accuracy alone would miss the damage


@case("near-duplicates: defect arm within 0.01 of matched unique-row control at every dose")
def _():
    for d in ("0.3", "0.5", "0.7"):
        diff = abs(R["arms"][f"near_duplicate_{d}".replace("{d}", d)]["mean_accuracy"]
                   - R["arms"][f"near_duplicate_control_{d}".replace("{d}", d)]["mean_accuracy"])
        assert diff <= 0.01, (d, diff)


@case("stale vocabulary: highest dose costs accuracy, labels were correct")
def _():
    assert R["arms"]["stale_vocabulary_0.9"]["mean_accuracy"] < R["arms"]["clean"]["mean_accuracy"] - 0.015


@case("10 paired seeds, chance = 0.25")
def _():
    assert R["n_seeds"] == 10 and R["chance_accuracy"] == 0.25


def main():
    failed = 0
    for name, fn in CASES:
        try:
            fn()
            print(f"PASS  {name}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {name}: {e}")
    print(f"\n{len(CASES) - failed}/{len(CASES)} golden evals passed; wrote {OUT}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
