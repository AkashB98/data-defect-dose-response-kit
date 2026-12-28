"""The four training-data defects, each applied at 3 doses.

Every defect preserves the total training-row count (400) so arms are
compared at equal rows and equal training steps (row presentations).
The one documented exception in spirit is the near-duplicate control:
it has the same unique-row count as its defect arm and is cycled to
the same 400 presentations, but its duplication is uniform.
"""
import random

from .generator import CLASS_ID, STALE_MAP

MINORITY = CLASS_ID["shipping"]

LABEL_NOISE_DOSES = [0.10, 0.20, 0.30]
DUPLICATE_DOSES = [0.30, 0.50, 0.70]
IMBALANCE_DOSES = [0.25, 0.15, 0.10]  # fraction of balanced minority count
STALE_DOSES = [0.30, 0.60, 0.90]


def apply_label_noise(rows, dose, rng):
    out = []
    for text, y in rows:
        if rng.random() < dose:
            y = rng.choice([c for c in range(4) if c != y])
        out.append((text, y))
    return out


def apply_near_duplicates(rows, dose, rng):
    """Keep U = N*(1-dose) unique rows; duplicate randomly back to N."""
    n = len(rows)
    unique_n = round(n * (1 - dose))
    unique = list(rows[:unique_n])
    out = list(unique)
    while len(out) < n:
        out.append(rng.choice(unique))
    rng.shuffle(out)
    return out, unique_n


def duplicate_control(rows, dose, rng):
    """Matched control: same unique-row count, uniform cycling to N rows.

    Isolates 'fewer unique rows' from 'uneven random duplication': if
    the defect arm and this control score the same, near-duplicates
    only cost unique rows.
    """
    n = len(rows)
    unique_n = round(n * (1 - dose))
    unique = list(rows[:unique_n])
    out = [unique[i % unique_n] for i in range(n)]
    return out, unique_n


def apply_class_imbalance(pool, dose, train_per_class=100):
    """Minority class cut to dose * its balanced count; total stays 400.

    Majority classes draw extra rows from the same seed's pool so no
    row is ever duplicated to fill the quota.
    """
    total = train_per_class * 4
    minority_n = round(train_per_class * dose)
    rest = total - minority_n
    per_majority = [rest // 3 + (1 if i < rest % 3 else 0) for i in range(3)]
    by_class = {c: [] for c in range(4)}
    for text, y in pool:
        by_class[y].append((text, y))
    out = list(by_class[MINORITY][:minority_n])
    majors = [c for c in range(4) if c != MINORITY]
    for c, k in zip(majors, per_majority):
        out.extend(by_class[c][:k])
    return out


def apply_stale_vocabulary(rows, dose, rng):
    """Replace current strong words with outdated synonyms (labels stay
    correct). Dose = probability a row is converted. Test data always
    uses current vocabulary, so converted rows teach words the test
    set never contains."""
    out = []
    for text, y in rows:
        if rng.random() < dose:
            text = " ".join(STALE_MAP.get(tok, tok) for tok in text.split())
        out.append((text, y))
    return out
