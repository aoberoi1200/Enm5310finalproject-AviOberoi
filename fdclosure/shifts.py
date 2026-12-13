"""Dependency sets unlike the ones the networks trained on.

Training problems all look alike: 16 attributes, exactly 20 FDs, left sides
of one or two attributes, drawn at random. Each *shift* here changes one of
those things and leaves the rest alone, so a drop in accuracy can be pinned
on the one thing that changed.

Every problem is still solved exactly, so every prediction can be checked.
"""

from __future__ import annotations

import random
from typing import Callable

from fdclosure.closure import FD, closure_depths
from fdclosure.generate import Instance

TRAIN_ATTRS, TRAIN_FDS = 16, 20


def _instance(n_attrs: int, fds, start) -> Instance:
    fds, start = tuple(fds), frozenset(start)
    return Instance(n_attrs, fds, start, closure_depths(fds, start))


def _random_fds(rng: random.Random, n_attrs: int, n_fds: int, lhs_sizes) -> list[FD]:
    """`n_fds` distinct FDs with left sides of the given sizes."""
    fds: dict[FD, None] = {}
    while len(fds) < n_fds:
        lhs = rng.sample(range(n_attrs), rng.choice(lhs_sizes))
        rhs = rng.choice([a for a in range(n_attrs) if a not in lhs])
        fds[FD.of(lhs, rhs)] = None
    return list(fds)


def _random_start(rng: random.Random, n_attrs: int, sizes=(1, 2)) -> list[int]:
    return rng.sample(range(n_attrs), rng.choice(sizes))  # (1, 2) is as in training


def random_sets(n_attrs=TRAIN_ATTRS, n_fds=TRAIN_FDS, lhs_sizes=(1, 2),
                start_sizes=(1, 2)) -> Callable:
    """Random FDs, as in training unless an argument says otherwise.

    Problems where nothing at all can be derived are skipped: they say
    little, and under some shifts they would be most of the sample.
    """
    if max(start_sizes) < min(lhs_sizes):
        raise ValueError("no FD could ever fire: starting sets are smaller than every left side")

    def make(rng: random.Random) -> Instance:
        for _ in range(100_000):
            inst = _instance(n_attrs, _random_fds(rng, n_attrs, n_fds, lhs_sizes),
                             _random_start(rng, n_attrs, start_sizes))
            if inst.max_depth >= 1:
                return inst
        raise RuntimeError("could not sample a problem in which anything is derivable")
    return make


def chain(rng: random.Random) -> Instance:
    """A -> B -> C -> ... through all 16 attributes, started somewhere along it.

    Started at the head, the last attribute has depth 15.
    """
    order = rng.sample(range(TRAIN_ATTRS), TRAIN_ATTRS)
    fds = [FD.of([order[i]], order[i + 1]) for i in range(TRAIN_ATTRS - 1)]
    return _instance(TRAIN_ATTRS, fds, [order[rng.randrange(TRAIN_ATTRS - 1)]])


def cycle(rng: random.Random) -> Instance:
    """A ring of 16 attributes: any one of them derives all the others."""
    order = rng.sample(range(TRAIN_ATTRS), TRAIN_ATTRS)
    fds = [FD.of([order[i]], order[(i + 1) % TRAIN_ATTRS]) for i in range(TRAIN_ATTRS)]
    return _instance(TRAIN_ATTRS, fds, [rng.randrange(TRAIN_ATTRS)])


def key(rng: random.Random) -> Instance:
    """One attribute (a key) determines every other, plus five random FDs."""
    hub = rng.randrange(TRAIN_ATTRS)
    fds = {FD.of([hub], a): None for a in range(TRAIN_ATTRS) if a != hub}
    for fd in _random_fds(rng, TRAIN_ATTRS, 5, (1, 2)):
        fds[fd] = None
    return _instance(TRAIN_ATTRS, fds, _random_start(rng, TRAIN_ATTRS))


def merge(rng: random.Random) -> Instance:
    """Two chains that have to be combined: the last step needs both ends.

    A0 -> ... -> A6 and B0 -> ... -> B6, then {A6, B6} -> C -> D. Started
    from both heads, D has depth 8; started from one head, C and D are not
    derivable at all.
    """
    order = rng.sample(range(TRAIN_ATTRS), TRAIN_ATTRS)
    a, b, c, d = order[:7], order[7:14], order[14], order[15]
    fds = [FD.of([a[i]], a[i + 1]) for i in range(6)]
    fds += [FD.of([b[i]], b[i + 1]) for i in range(6)]
    fds += [FD.of([a[6], b[6]], c), FD.of([c], d)]
    start = [a[0], b[0]] if rng.random() < 0.5 else [rng.choice([a[0], b[0]])]
    return _instance(TRAIN_ATTRS, fds, start)


# name -> (what changed, generator)
SHIFTS: dict[str, tuple[str, Callable]] = {
    "as trained": ("random, 16 attributes, 20 FDs, left sides of 1-2", random_sets()),
    # A left side of 3 can only fire from a starting set of at least 3, so
    # this shift has to use larger starting sets too.
    "left sides 3-4": ("left sides of 3 or 4 attributes, starting sets of 4 to 6",
                       random_sets(lhs_sizes=(3, 4), start_sizes=(4, 5, 6))),
    "left sides 1-4": ("left sides of 1 to 4 attributes", random_sets(lhs_sizes=(1, 2, 3, 4))),
    "10 FDs": ("half as many FDs", random_sets(n_fds=10)),
    "40 FDs": ("twice as many FDs", random_sets(n_fds=40)),
    "12 attributes": ("12 attributes, 15 FDs", random_sets(n_attrs=12, n_fds=15)),
    "20 attributes": ("20 attributes, 25 FDs", random_sets(n_attrs=20, n_fds=25)),
    "chain": ("one chain through all 16 attributes, depth up to 15", chain),
    "cycle": ("a ring of 16 attributes, depth up to 15", cycle),
    "key": ("one attribute determines all the others", key),
    "merge": ("two chains joined by one two-attribute FD", merge),
}


def sample(name: str, count: int, seed: int = 0) -> list[Instance]:
    """`count` problems under the named shift."""
    rng = random.Random(f"{name}-{seed}")
    make = SHIFTS[name][1]
    return [make(rng) for _ in range(count)]
