"""Synthetic support-ticket intent generator (4 classes).

Every text is built from a strong class word, two ambiguous shared
words, and a filler word, shuffled. With probability CONFUSE_RATE one
strong word is swapped for another class's strong word -- that planted
ambiguity is what keeps the clean arm in the ~85-92% range instead of
saturating at 100%.

Zero train/test text overlap is guaranteed by construction: the test
set is generated with the full train pool in an avoid-set, and any
collision is resampled. Tests assert the disjointness.
"""
import random

CLASSES = ["billing", "technical", "account", "shipping"]
CLASS_ID = {c: i for i, c in enumerate(CLASSES)}

STRONG = {
    "billing": ["invoice", "charge", "refund", "payment", "billing", "receipt"],
    "technical": ["crash", "error", "freeze", "bug", "timeout", "glitch"],
    "account": ["passcode", "login", "profile", "username", "access", "account"],
    "shipping": ["package", "delivery", "tracking", "shipment", "parcel", "courier"],
}
SHARED = {
    ("billing", "technical"): ["card", "screen"],
    ("billing", "account"): ["email", "update"],
    ("technical", "account"): ["reset", "locked"],
    ("account", "shipping"): ["address", "order"],
    ("billing", "shipping"): ["paid", "item"],
    ("technical", "shipping"): ["delay", "status"],
}
FILLER = ["please", "help", "today", "issue", "request",
          "still", "really", "thanks", "quickly", "again"]
CONFUSE_RATE = 0.45

# Outdated synonyms used ONLY by the stale_vocabulary defect. Each stale
# word is a distinct token that never appears in current vocabulary, so
# a model trained on stale rows has simply never seen the current word.
STALE_MAP = {
    "invoice": "billdoc", "charge": "feenote", "refund": "moneyback_old",
    "payment": "paynote", "billing": "billdesk", "receipt": "paystub_old",
    "crash": "crashold", "error": "faultmsg", "freeze": "hangold",
    "bug": "defectold", "timeout": "waitfail", "glitch": "hitchold",
    "passcode": "passphrase_old", "login": "signin_old", "profile": "profpage",
    "username": "userid_old", "access": "entryold", "account": "acctold",
    "package": "parcelold", "delivery": "dropold", "tracking": "trackold",
    "shipment": "shipnote", "parcel": "bundleold", "courier": "runnerold",
}


def _one_text(rng, cls):
    strong = rng.choice(STRONG[cls])
    pairs = [v for k, v in SHARED.items() if cls in k]
    w1 = rng.choice(rng.choice(pairs))
    w2 = rng.choice(rng.choice(pairs))
    toks = [strong, w1, w2, rng.choice(FILLER)]
    rng.shuffle(toks)
    if rng.random() < CONFUSE_RATE:
        other = rng.choice([c for c in CLASSES if c != cls])
        for i, tok in enumerate(toks):
            if tok == strong:
                toks[i] = rng.choice(STRONG[other])
                break
    return " ".join(toks)


def generate_pool(rng, per_class, avoid=None):
    """Generate `per_class` unique texts per class, avoiding `avoid`."""
    used = set(avoid or ())
    rows = []
    for cls in CLASSES:
        made = 0
        while made < per_class:
            text = _one_text(rng, cls)
            if text in used:
                continue
            used.add(text)
            rows.append((text, CLASS_ID[cls]))
            made += 1
    rng.shuffle(rows)
    return rows


def make_split(seed, pool_per_class=160, train_per_class=100, test_per_class=50):
    """Return (train_pool, test) for one seed.

    train_pool has pool_per_class rows/class (the clean arm uses the
    first train_per_class of each class; the imbalance arm draws more
    of the majority classes from the same pool). Test is disjoint from
    the entire pool by construction.
    """
    rng = random.Random(seed)
    pool = generate_pool(rng, pool_per_class)
    test = generate_pool(rng, test_per_class, avoid={t for t, _ in pool})
    assert not ({t for t, _ in pool} & {t for t, _ in test}), "train/test overlap"
    return pool, test


def clean_train(pool, train_per_class=100):
    """First `train_per_class` rows of each class from the pool."""
    counts = {i: 0 for i in range(len(CLASSES))}
    out = []
    for text, y in pool:
        if counts[y] < train_per_class:
            out.append((text, y))
            counts[y] += 1
    return out
