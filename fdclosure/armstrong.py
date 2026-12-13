"""Armstrong relations: one example table that stands in for a set of FDs.

A set of attributes is *closed* under F when it equals its own closure.
An Armstrong relation for F is a table that satisfies exactly the FDs that
follow from F and violates every other FD. With such a table in hand, the
question "is A in the closure of X?" needs no chaining:

    A is in the closure of X   exactly when   every pair of rows that
    agrees on all of X also agrees on A.

The table built here has one reference row of zeros and one further row
per *meet-irreducible* closed set M: that row equals the reference row on
the attributes in M and holds its own fresh value everywhere else. The
meet-irreducible closed sets are the closed sets that are not the
intersection of other closed sets; every closed set is an intersection of
them, which is why they are enough.

Attribute sets are stored as bitmasks (bit a set = attribute a present).
Everything is exact and brute force over all 2^n attribute sets, so it is
meant for small n.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

from fdclosure.closure import FD

MAX_ATTRS = 20  # 2^20 attribute sets is about a million; beyond that, brute force is too slow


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

    A closed set M (other than the full set) is meet-irreducible when the
    closed sets strictly above it have an intersection strictly larger than
    M. Every closed set strictly above M contains closure(M + a) for some
    attribute a outside M, so it is enough to intersect those.
    """
    table = closure_table(fds, n_attrs)
    full = np.uint32((1 << n_attrs) - 1)
    closed = np.unique(table)
    closed = closed[closed != full]
    above = np.full(len(closed), full, dtype=np.uint32)
    for a in range(n_attrs):
        bit = np.uint32(1 << a)
        step = table[closed | bit]
        step[(closed & bit) != 0] = full  # a is already in M: not a step up
        above &= step
    return closed[above != closed]


def agree_table(fds: Sequence[FD], n_attrs: int) -> np.ndarray:
    """The Armstrong relation as a 0/1 array, one row per non-reference row.

    Entry [i, a] is 1 when row i agrees with the reference row on attribute
    a. Shape [rows, n_attrs], dtype float32.
    """
    sets = meet_irreducibles(fds, n_attrs)
    return ((sets[:, None] >> np.arange(n_attrs, dtype=np.uint32)) & 1).astype(np.float32)


def armstrong_relation(fds: Sequence[FD], n_attrs: int) -> list[tuple[int, ...]]:
    """The Armstrong relation as an actual table of values.

    Row 0 is all zeros. Row i (i >= 1) holds 0 on the attributes of the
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
