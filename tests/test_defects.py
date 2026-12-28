import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from defect_dose import defects
from defect_dose.experiment import ARM_SPECS, run_experiment
from defect_dose.generator import (CLASSES, STALE_MAP, clean_train,
                                   generate_pool, make_split)
from defect_dose.model import NaiveBayes, evaluate

POOL, TEST = make_split(11)
CLEAN = clean_train(POOL)


def test_zero_train_test_overlap():
    assert not ({t for t, _ in POOL} & {t for t, _ in TEST})


def test_clean_is_balanced_400():
    from collections import Counter
    assert len(CLEAN) == 400
    assert Counter(y for _, y in CLEAN) == {i: 100 for i in range(4)}


def test_test_is_balanced_200():
    from collections import Counter
    assert len(TEST) == 200
    assert Counter(y for _, y in TEST) == {i: 50 for i in range(4)}


def test_generator_deterministic():
    a = generate_pool(random.Random(3), 10)
    b = generate_pool(random.Random(3), 10)
    assert a == b


def test_clean_model_learns():
    acc, _ = evaluate(NaiveBayes().fit(CLEAN), TEST)
    assert acc > 0.80


def test_label_noise_keeps_rows_and_changes_some_labels():
    out = defects.apply_label_noise(CLEAN, 0.3, random.Random(5))
    assert len(out) == 400
    changed = sum(1 for (_, y0), (_, y1) in zip(CLEAN, out) if y0 != y1)
    assert 60 < changed < 180  # ~30% of 400


def test_label_noise_zero_dose_is_identity():
    assert defects.apply_label_noise(CLEAN, 0.0, random.Random(5)) == CLEAN


def test_near_duplicate_unique_counts():
    for dose, expected in [(0.3, 280), (0.5, 200), (0.7, 120)]:
        rows, u = defects.apply_near_duplicates(CLEAN, dose, random.Random(5))
        assert len(rows) == 400 and u == expected
        assert len({t for t, _ in rows}) <= expected


def test_duplicate_control_matches_unique_and_steps():
    for dose in defects.DUPLICATE_DOSES:
        rows, u = defects.duplicate_control(CLEAN, dose, random.Random(5))
        _, u2 = defects.apply_near_duplicates(CLEAN, dose, random.Random(5))
        assert u == u2 and len(rows) == 400


def test_imbalance_counts_and_total():
    for dose, minority_n in [(0.25, 25), (0.15, 15), (0.10, 10)]:
        rows = defects.apply_class_imbalance(POOL, dose)
        assert len(rows) == 400
        assert sum(1 for _, y in rows if y == defects.MINORITY) == minority_n
        assert len({t for t, _ in rows}) == 400  # no duplication used to fill


def test_stale_labels_unchanged_and_words_outdated():
    out = defects.apply_stale_vocabulary(CLEAN, 1.0, random.Random(5))
    assert [y for _, y in out] == [y for _, y in CLEAN]
    test_vocab = {tok for t, _ in TEST for tok in t.split()}
    stale_words = set(STALE_MAP.values())
    assert not (stale_words & test_vocab)  # stale words never in current test vocab
    assert any(tok in stale_words for t, _ in out for tok in t.split())


def test_stale_zero_dose_is_identity():
    assert defects.apply_stale_vocabulary(CLEAN, 0.0, random.Random(5)) == CLEAN


def test_arm_specs_count():
    assert len(ARM_SPECS) == 16  # clean + 4x3 defects + 3 controls


def test_experiment_checks_and_equal_steps():
    r = run_experiment(seeds=[11, 22])
    assert r["checks"]["zero_train_test_overlap"]
    assert r["checks"]["all_arms_400_rows_400_steps"]
    assert r["arms"]["clean"]["mean_accuracy"] > 0.80
