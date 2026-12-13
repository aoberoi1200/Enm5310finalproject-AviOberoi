"""Random closure instances.

This is the plain generator. It samples rule sets uniformly at random, which
gives mostly shallow instances; balancing by depth is a separate step built
on top of it.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from fdclosure.closure import FD, closure_depths


@dataclass(frozen=True)
class Instance:
    """One closure problem with its exact answer.

    depths maps each attribute of the closure to the round in which it is
    derived; attributes outside the closure are absent.
    """

    n_attrs: int
    fds: tuple[FD, ...]
    start: frozenset[int]
    depths: dict[int, int]

    @property
    def closure(self) -> frozenset[int]:
        return frozenset(self.depths)

    @property
    def max_depth(self) -> int:
        return max(self.depths.values(), default=0)

    def labels(self) -> list[int]:
        """Per-attribute target: 1 if the attribute is in the closure, else 0."""
        return [1 if a in self.depths else 0 for a in range(self.n_attrs)]


def random_instance(
    rng: random.Random,
    n_attrs: int,
    n_fds: int,
    max_lhs: int = 3,
    max_start: int = 2,
) -> Instance:
    """Sample one instance.

    Each FD gets a left side of 1 to `max_lhs` distinct attributes and a
    right-side attribute not on its left. Duplicate FDs are dropped, so an
    instance can have fewer than `n_fds` FDs. The starting set has 1 to
    `max_start` attributes.
    """
    if n_attrs < 2:
        raise ValueError("need at least 2 attributes")
    max_lhs = min(max_lhs, n_attrs - 1)
    max_start = min(max_start, n_attrs)

    fds: dict[FD, None] = {}
    for _ in range(n_fds):
        lhs = rng.sample(range(n_attrs), rng.randint(1, max_lhs))
        rhs = rng.choice([a for a in range(n_attrs) if a not in lhs])
        fds[FD.of(lhs, rhs)] = None

    start = frozenset(rng.sample(range(n_attrs), rng.randint(1, max_start)))
    fd_tuple = tuple(fds)
    return Instance(n_attrs, fd_tuple, start, closure_depths(fd_tuple, start))


def with_start(inst: Instance, start) -> Instance:
    """The same FDs asked about a different starting set, with the exact answer."""
    start = frozenset(start)
    return Instance(inst.n_attrs, inst.fds, start, closure_depths(inst.fds, start))


def attr_name(a: int) -> str:
    """A, B, ..., Z, then A1, B1, ... for display."""
    letter = chr(ord("A") + a % 26)
    return letter if a < 26 else f"{letter}{a // 26}"


def format_instance(inst: Instance) -> str:
    """Human-readable form of an instance, for checking closures by hand."""

    def names(attrs) -> str:
        return "".join(attr_name(a) for a in sorted(attrs)) or "(none)"

    lines = [
        f"Attributes: {names(range(inst.n_attrs))}",
        "FDs: " + ",  ".join(f"{names(fd.lhs)} -> {attr_name(fd.rhs)}" for fd in inst.fds),
        f"Start X: {names(inst.start)}",
        f"Closure X+: {names(inst.closure)}",
    ]
    for d in range(1, inst.max_depth + 1):
        lines.append(f"  round {d} adds: {names(a for a, k in inst.depths.items() if k == d)}")
    outside = set(range(inst.n_attrs)) - inst.closure
    lines.append(f"Not derivable: {names(outside)}")
    return "\n".join(lines)
