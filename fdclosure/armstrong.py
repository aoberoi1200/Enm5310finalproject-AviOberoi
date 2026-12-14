"""Armstrong relations: one example table that stands in for a set of FDs.

An Armstrong relation for F satisfies exactly the FDs that follow from F.
With it, A is in the closure of X exactly when every pair of rows that
agrees on all of X also agrees on A.

The table has one reference row of zeros and one row per meet-irreducible
closed set M. That row matches the reference row on M and holds a fresh
value everywhere else.

Attribute sets are stored as bitmasks. Everything is brute force over all
2^n attribute sets, so n must be small.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

from fdclosure.closure import FD

MAX_ATTRS = 20  #brute force is too slow beyond 2^20 attribute sets


def to_mask(attrs: Iterable[int]) -> int:
    mask = 0
    for a in attrs:
        mask |= 1 << a
    return mask


def closure_table(fds: Sequence[FD], n_attrs: int) -> np.ndarray:
    """table[S] = closure of the attribute set S, for every one of the 2^n sets."""
    if n_attrs > MAX_ATTRS:
        raise ValueError(f"closure_table enumerates 2^n sets; n_attrs must be at most {MAX_ATTRS}")
    table = np.arange(1 << n_attrs, dtype=np.uint32)
    rules = [(np.uint32(to_mask(fd.lhs)), np.uint32(1 << fd.rhs)) for fd in fds]
    while True:
        before = table.copy()
        for lhs, rhs in rules:
            fires = (table & lhs) == lhs
            table[fires] |= rhs
        if np.array_equal(before, table):
            return table


def closed_sets(fds: Sequence[FD], n_attrs: int) -> np.ndarray:
    """Every closed set, as sorted bitmasks. Always includes the full set."""
    return np.unique(closure_table(fds, n_attrs))


def meet_irreducibles(fds: Sequence[FD], n_attrs: int) -> np.ndarray:
    """The closed sets that are not an intersection of other closed sets.

    A closed set M other than the full set is meet-irreducible when the
    closed sets strictly above it intersect to something larger than M.
    Each of those contains the closure of M with one more attribute added,
    so it is enough to intersect these closures.
    """
    table = closure_table(fds, n_attrs)
    full = np.uint32((1 << n_attrs) - 1)
    closed = np.unique(table)
    closed = closed[closed != full]
    above = np.full(len(closed), full, dtype=np.uint32)
    for a in range(n_attrs):
        bit = np.uint32(1 << a)
        step = table[closed | bit]
        step[(closed & bit) != 0] = full  #a is already in M
        above &= step
    return closed[above != closed]


def agree_table(fds: Sequence[FD], n_attrs: int) -> np.ndarray:
    """The Armstrong relation as a 0/1 array, one row per non-reference row.

    Entry [i, a] is 1 when row i agrees with the reference row on attribute a.
    Shape [rows, n_attrs], float32.
    """
    sets = meet_irreducibles(fds, n_attrs)
    return ((sets[:, None] >> np.arange(n_attrs, dtype=np.uint32)) & 1).astype(np.float32)


def armstrong_relation(fds: Sequence[FD], n_attrs: int) -> list[tuple[int, ...]]:
    """The Armstrong relation as an actual table of values.

    Row 0 is all zeros. Each later row i holds 0 on the attributes of the
    i-th meet-irreducible closed set and the value i everywhere else.
    """
    rows = [tuple([0] * n_attrs)]
    for i, agree in enumerate(agree_table(fds, n_attrs), start=1):
        rows.append(tuple(0 if agree[a] else i for a in range(n_attrs)))
    return rows


def satisfies(relation: Sequence[Sequence[int]], lhs: Iterable[int], rhs: int) -> bool:
    """Does the table satisfy the FD lhs -> rhs? Checks every pair of rows."""
    lhs = list(lhs)
    for i, r in enumerate(relation):
        for s in relation[i + 1:]:
            if all(r[a] == s[a] for a in lhs) and r[rhs] != s[rhs]:
                return False
    return True


def closure_from_table(agree: np.ndarray, start: Iterable[int]) -> frozenset[int]:
    """The closure of `start`, read off the table with no chaining.

    It is the set of attributes present in every row that contains all of
    `start`. If no row contains `start`, the closure is every attribute.
    """
    start = list(start)
    n_attrs = agree.shape[1]
    containing = agree[agree[:, start].all(axis=1)] if start else agree
    if len(containing) == 0:
        return frozenset(range(n_attrs))
    return frozenset(np.flatnonzero(containing.all(axis=0)).tolist())
