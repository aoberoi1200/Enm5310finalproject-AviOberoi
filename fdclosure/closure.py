"""Exact attribute closure under functional dependencies.

Attributes are the integers 0 .. n-1. A functional dependency (FD) has a
non-empty set of attributes on the left and a single attribute on the right;
an FD with several attributes on the right is equivalent to one FD per
right-hand attribute, so nothing is lost.

The closure X+ of a starting set X is everything derivable from X. It is
computed by forward chaining: in each round, every FD whose whole left side
is already derived adds its right side. The depth of an attribute is the
round in which it first appears (0 for the attributes of X itself).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class FD:
    """A functional dependency lhs -> rhs."""

    lhs: frozenset[int]
    rhs: int

    def __post_init__(self) -> None:
        if not self.lhs:
            raise ValueError("an FD needs at least one attribute on the left")

    @staticmethod
    def of(lhs: Iterable[int], rhs: int) -> "FD":
        return FD(frozenset(lhs), rhs)


def closure_depths(fds: Iterable[FD], start: Iterable[int]) -> dict[int, int]:
    """Return {attribute: depth} for every attribute in the closure of `start`.

    Depth 0 is the starting set. An attribute has depth t if round t of
    forward chaining is the first to derive it. Attributes outside the
    closure are absent from the result.

    All FDs in a round fire on the set as it stood at the start of that
    round, so depth is the length of the shortest derivation, counted in
    rounds.
    """
    fds = list(fds)
    depth = {a: 0 for a in start}
    round_number = 0
    while True:
        round_number += 1
        derived_now = {
            fd.rhs
            for fd in fds
            if fd.rhs not in depth and all(a in depth for a in fd.lhs)
        }
        if not derived_now:
            return depth
        for a in derived_now:
            depth[a] = round_number


def closure(fds: Iterable[FD], start: Iterable[int]) -> frozenset[int]:
    """Return the closure of `start` under `fds`."""
    return frozenset(closure_depths(fds, start))
