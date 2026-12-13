"""Tests for depth balancing, splitting, saving, and the shortcut check."""

import random
from collections import Counter

import pytest

from fdclosure import FD, closure_depths
from fdclosure.dataset import (
    balanced_pool,
    from_record,
    load_jsonl,
    save_jsonl,
    split_pool,
    to_record,
)
from fdclosure.generate import Instance
from fdclosure.shortcuts import count_baselines


@pytest.fixture(scope="module")
def pool():
    instances, raw = balanced_pool(random.Random(0), per_depth=60, max_depth=4, n_attrs=12)
    return instances, raw


def test_pool_is_balanced(pool):
    instances, _ = pool
    assert Counter(i.max_depth for i in instances) == {d: 60 for d in range(5)}


def test_every_instance_has_exactly_the_requested_number_of_fds(pool):
    instances, _ = pool
    assert {len(i.fds) for i in instances} == {20}


def test_fd_count_can_vary_when_asked():
    instances, _ = balanced_pool(
        random.Random(2), per_depth=20, max_depth=2, n_attrs=12, fds_range=(6, 14)
    )
    counts = {len(i.fds) for i in instances}
    assert len(counts) > 1 and min(counts) >= 6 and max(counts) <= 14


def test_pool_has_no_duplicates(pool):
    instances, _ = pool
    keys = {(frozenset(i.fds), i.start) for i in instances}
    assert len(keys) == len(instances)


def test_pool_labels_are_exact(pool):
    instances, _ = pool
    for inst in instances:
        assert inst.depths == closure_depths(inst.fds, inst.start)


def test_raw_depths_count_every_sample(pool):
    instances, raw = pool
    assert sum(raw.values()) >= len(instances)
    # Plain sampling is shallow-heavy: depth 0 is the most common outcome.
    assert raw.most_common(1)[0][0] == 0


def test_balanced_pool_is_reproducible():
    first, _ = balanced_pool(random.Random(3), per_depth=10, max_depth=3, n_attrs=10)
    second, _ = balanced_pool(random.Random(3), per_depth=10, max_depth=3, n_attrs=10)
    assert first == second


def test_balanced_pool_reports_unreachable_depths():
    with pytest.raises(RuntimeError):
        balanced_pool(random.Random(0), per_depth=5, max_depth=30, n_attrs=6, max_attempts=2000)


def test_split_is_stratified_and_disjoint(pool):
    instances, _ = pool
    splits = split_pool(random.Random(1), instances)
    assert sum(len(p) for p in splits.values()) == len(instances)
    for name, expected in (("train", 48), ("val", 6), ("test", 6)):
        assert Counter(i.max_depth for i in splits[name]) == {d: expected for d in range(5)}
    keys = [{(frozenset(i.fds), i.start) for i in splits[s]} for s in ("train", "val", "test")]
    assert not (keys[0] & keys[1]) and not (keys[0] & keys[2]) and not (keys[1] & keys[2])


def test_record_round_trip(pool):
    instances, _ = pool
    for inst in instances[:50]:
        assert from_record(to_record(inst)) == inst


def test_save_and_load(tmp_path, pool):
    instances, _ = pool
    path = tmp_path / "sub" / "pool.jsonl"
    save_jsonl(path, instances)
    assert load_jsonl(path) == instances
    shallow = load_jsonl(path, max_depth=2)
    assert len(shallow) == 180
    assert all(i.max_depth <= 2 for i in shallow)


def _instance(n_attrs, fds, start):
    fds = tuple(fds)
    return Instance(n_attrs, fds, frozenset(start), closure_depths(fds, start))


def test_count_baselines_detect_a_planted_shortcut():
    # Label is fully determined by whether any FD derives the attribute.
    derivable = _instance(3, [FD.of([0], 1)], [0])  # 1 in closure, 2 not
    data = [derivable] * 20
    results = count_baselines(data, data)
    assert results["FDs deriving the attribute"] == 1.0
    assert results["always guess the majority label"] == 0.5


def test_count_baselines_ignore_start_attributes():
    # Only attribute 1 is outside the start set, and it is never derivable.
    inst = _instance(2, [FD.of([1], 0)], [0])
    results = count_baselines([inst], [inst])
    assert all(v == 1.0 for v in results.values())
