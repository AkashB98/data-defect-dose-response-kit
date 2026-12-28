"""Multinomial Naive Bayes over token counts, pure stdlib.

Trained from scratch per arm: fit() counts tokens per class from the
arm's (possibly defective) training rows and nothing else.
"""
import math
from collections import Counter


class NaiveBayes:
    def __init__(self, n_classes=4, alpha=1.0):
        self.n_classes = n_classes
        self.alpha = alpha
        self.class_docs = [0] * n_classes
        self.token_counts = [Counter() for _ in range(n_classes)]
        self.class_tokens = [0] * n_classes
        self.vocab = set()
        self.steps = 0  # row presentations seen in fit()

    def fit(self, rows):
        for text, y in rows:
            self.class_docs[y] += 1
            self.steps += 1
            for tok in text.split():
                self.token_counts[y][tok] += 1
                self.class_tokens[y] += 1
                self.vocab.add(tok)
        return self

    def predict(self, text):
        toks = text.split()
        v = len(self.vocab)
        n = sum(self.class_docs)
        best, best_score = 0, None
        for c in range(self.n_classes):
            score = math.log((self.class_docs[c] + self.alpha)
                             / (n + self.alpha * self.n_classes))
            denom = self.class_tokens[c] + self.alpha * v
            for tok in toks:
                score += math.log((self.token_counts[c][tok] + self.alpha) / denom)
            if best_score is None or score > best_score:
                best, best_score = c, score
        return best


def evaluate(model, test):
    """Return (accuracy, per-class recall list)."""
    correct = 0
    tp = [0] * model.n_classes
    support = [0] * model.n_classes
    for text, y in test:
        support[y] += 1
        if model.predict(text) == y:
            correct += 1
            tp[y] += 1
    recall = [tp[c] / support[c] if support[c] else 0.0
              for c in range(model.n_classes)]
    return correct / len(test), recall
