"""Shortcut check: how well do simple counts predict the label?

A model can score well without chaining rules if surface counts give the
answer away. For each attribute outside the starting set (those inside are
trivially in the closure), this module predicts "in the closure or not" from
counts alone and reports the accuracy.

The predictor is a lookup table: for each value of the count features seen
in training, predict the majority label seen with that value. On the
training data no other predictor using only those features does better, so
its test accuracy shows how much the counts give away.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Callable, Iterable

from fdclosure.generate import Instance

Feature = Callable[[Instance, int], tuple]


def _in_degree(inst: Instance, a: int) -> int:
    return sum(1 for fd in inst.fds if fd.rhs == a)


FEATURE_SETS: dict[str, Feature] = {
    "number of FDs": lambda inst, a: (len(inst.fds),),
    "FDs deriving the attribute": lambda inst, a: (_in_degree(inst, a),),
    "both, plus size of start set": lambda inst, a: (
        len(inst.fds),
        _in_degree(inst, a),
        len(inst.start),
    ),
}


def _examples(instances: Iterable[Instance]):
    for inst in instances:
        for a in range(inst.n_attrs):
            if a not in inst.start:
                yield inst, a, int(a in inst.depths)


def count_baselines(train: list[Instance], test: list[Instance]) -> dict[str, float]:
    """Test accuracy of the majority-class guess and of each count predictor."""
    train_labels = Counter(label for _, _, label in _examples(train))
    majority = max(train_labels, key=train_labels.get)
    test_examples = list(_examples(test))
    total = len(test_examples)

    results = {
        "always guess the majority label": sum(
            label == majority for _, _, label in test_examples
        )
        / total
    }
    for name, feature in FEATURE_SETS.items():
        table: dict[tuple, Counter] = defaultdict(Counter)
        for inst, a, label in _examples(train):
            table[feature(inst, a)][label] += 1
        correct = 0
        for inst, a, label in test_examples:
            votes = table.get(feature(inst, a))
            guess = max(votes, key=votes.get) if votes else majority
            correct += guess == label
        results[name] = correct / total
    return results
