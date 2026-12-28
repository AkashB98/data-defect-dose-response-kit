#!/usr/bin/env python3
"""CLI for data-defect-dose-response-kit.

Usage:
  python3 cli.py generate   # sample rows + split counts for one seed
  python3 cli.py train      # train the clean arm for one seed, print accuracy
  python3 cli.py eval       # full 16-arm experiment -> eval_report.json + table
  python3 cli.py check      # integrity checks only (exit 0 = all pass)
  python3 cli.py demo       # same as eval, without writing the report file
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))

from defect_dose import defects
from defect_dose.experiment import SEEDS, run_experiment
from defect_dose.generator import CLASSES, clean_train, make_split
from defect_dose.model import NaiveBayes, evaluate
from defect_dose.report import dose_response_markdown


def cmd_generate():
    pool, test = make_split(SEEDS[0])
    clean = clean_train(pool)
    print(f"seed {SEEDS[0]}: train rows {len(clean)}, test rows {len(test)}, "
          f"overlap {len({t for t, _ in clean} & {t for t, _ in test})}")
    for text, y in clean[:8]:
        print(f"  [{CLASSES[y]:9s}] {text}")
    return 0


def cmd_train():
    pool, test = make_split(SEEDS[0])
    clean = clean_train(pool)
    model = NaiveBayes().fit(clean)
    acc, recall = evaluate(model, test)
    print(f"clean arm, seed {SEEDS[0]}: accuracy {acc:.4f} over {model.steps} steps")
    print("per-class recall:", {CLASSES[c]: round(recall[c], 4) for c in range(4)})
    return 0


def cmd_eval(write=True):
    report = run_experiment()
    if write:
        out = pathlib.Path(__file__).parent / "eval_report.json"
        out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Wrote {out}")
    print(dose_response_markdown(report))
    print("checks:", json.dumps(report["checks"]))
    return 0 if all(report["checks"].values()) else 1


def cmd_check():
    pool, test = make_split(SEEDS[0])
    clean = clean_train(pool)
    rng_pool = __import__("random").Random(7)
    checks = {
        "zero_overlap": not ({t for t, _ in pool} & {t for t, _ in test}),
        "clean_is_400_balanced": len(clean) == 400,
        "noise_keeps_400": len(defects.apply_label_noise(clean, 0.2, rng_pool)) == 400,
        "imbalance_keeps_400": len(defects.apply_class_imbalance(pool, 0.15)) == 400,
        "stale_keeps_labels": [y for _, y in defects.apply_stale_vocabulary(clean, 1.0, rng_pool)] == [y for _, y in clean],
    }
    print(json.dumps(checks, indent=1))
    print("ALL CHECKS PASS" if all(checks.values()) else "CHECKS FAILED")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "demo"
    if cmd == "generate":
        raise SystemExit(cmd_generate())
    elif cmd == "train":
        raise SystemExit(cmd_train())
    elif cmd == "eval":
        raise SystemExit(cmd_eval(write=True))
    elif cmd == "check":
        raise SystemExit(cmd_check())
    elif cmd == "demo":
        raise SystemExit(cmd_eval(write=False))
    else:
        print(__doc__)
        raise SystemExit(2)
