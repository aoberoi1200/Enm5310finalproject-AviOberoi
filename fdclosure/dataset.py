"""Depth-balanced datasets of closure instances.

Random rule sets are mostly shallow, so a plain sample has almost no deep
instances. `balanced_pool` keeps sampling and accepts an instance only while
its depth bucket still has room, which gives the same number of instances at
every depth from 0 to `max_depth`.

An instance's depth is its largest attribute depth: the number of rounds of
forward chaining before nothing new is derived.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Iterable

from fdclosure.closure import FD
from fdclosure.generate import Instance, random_instance


def balanced_pool(
    rng: random.Random,
    per_depth: int,
    max_depth: int,
    n_attrs: int = 16,
    fds_range: tuple[int, int] = (20, 20),
    max_lhs: int = 2,
    max_start: int = 2,
    max_attempts: int = 20_000_000,
) -> tuple[list[Instance], Counter]:
    """Sample `per_depth` distinct instances at each depth 0..max_depth.

    Each instance has exactly the number of FDs drawn from `fds_range`; a
    sample that comes up short because of duplicate FDs is discarded. With
    the default range every instance has exactly 20 FDs, so shallow and deep
    instances differ in depth and not in size.

    Returns the pool and a Counter of the depths of every instance sampled
    along the way, which is the depth distribution of plain random sampling.
    Instances deeper than `max_depth` are counted there but never kept.
    """
    quota = {d: per_depth for d in range(max_depth + 1)}
    remaining = per_depth * (max_depth + 1)
    seen: set[tuple[frozenset[FD], frozenset[int]]] = set()
    raw_depths: Counter = Counter()
    pool: list[Instance] = []

    for _ in range(max_attempts):
        if remaining == 0:
            return pool, raw_depths
        n_fds = rng.randint(*fds_range)
        inst = random_instance(rng, n_attrs, n_fds, max_lhs=max_lhs, max_start=max_start)
        if len(inst.fds) != n_fds:
            continue
        depth = inst.max_depth
        raw_depths[depth] += 1
        if quota.get(depth, 0) == 0:
            continue
        key = (frozenset(inst.fds), inst.start)
        if key in seen:
            continue
        seen.add(key)
        pool.append(inst)
        quota[depth] -= 1
        remaining -= 1

    if remaining:
        short = {d: q for d, q in quota.items() if q}
        raise RuntimeError(
            f"gave up after {max_attempts} samples; depth buckets still short: {short}"
        )
    return pool, raw_depths


def split_pool(
    rng: random.Random,
    pool: Iterable[Instance],
    val_frac: float = 0.1,
    test_frac: float = 0.1,
) -> dict[str, list[Instance]]:
    """Split into train/val/test with the same share of every depth in each."""
    by_depth: dict[int, list[Instance]] = {}
    for inst in pool:
        by_depth.setdefault(inst.max_depth, []).append(inst)

    splits: dict[str, list[Instance]] = {"train": [], "val": [], "test": []}
    for depth in sorted(by_depth):
        group = by_depth[depth]
        rng.shuffle(group)
        n_val = round(len(group) * val_frac)
        n_test = round(len(group) * test_frac)
        splits["val"] += group[:n_val]
        splits["test"] += group[n_val : n_val + n_test]
        splits["train"] += group[n_val + n_test :]
    for part in splits.values():
        rng.shuffle(part)
    return splits


def to_record(inst: Instance) -> dict:
    """JSON-ready form. `depth` has one entry per attribute, -1 if not derivable."""
    return {
        "n_attrs": inst.n_attrs,
        "fds": [[sorted(fd.lhs), fd.rhs] for fd in inst.fds],
        "start": sorted(inst.start),
        "depth": [inst.depths.get(a, -1) for a in range(inst.n_attrs)],
    }


def from_record(record: dict) -> Instance:
    return Instance(
        n_attrs=record["n_attrs"],
        fds=tuple(FD.of(lhs, rhs) for lhs, rhs in record["fds"]),
        start=frozenset(record["start"]),
        depths={a: d for a, d in enumerate(record["depth"]) if d >= 0},
    )


def save_jsonl(path: str | Path, instances: Iterable[Instance]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for inst in instances:
            f.write(json.dumps(to_record(inst)) + "\n")


def load_jsonl(path: str | Path, max_depth: int | None = None) -> list[Instance]:
    """Load instances, keeping only those of depth <= `max_depth` if given.

    Training on shallow problems is done with this filter: the files hold
    every depth, and the cut-off K is chosen when loading.
    """
    with Path(path).open() as f:
        instances = [from_record(json.loads(line)) for line in f if line.strip()]
    if max_depth is not None:
        instances = [i for i in instances if i.max_depth <= max_depth]
    return instances
