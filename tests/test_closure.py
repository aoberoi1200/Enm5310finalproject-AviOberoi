"""Tests for the exact closure and the random generator.

The hand-worked cases pin the definition down. The randomized tests compare
forward chaining against two checks written independently of it: a
counter-based linear-time closure, and the defining properties of a closure.
"""

import random
from collections import deque

import pytest

from fdclosure import FD, closure, closure_depths, random_instance

A, B, C, D, E = range(5)


def test_chain():
    fds = [FD.of([A], B), FD.of([B], C)]
    assert closure_depths(fds, [A]) == {A: 0, B: 1, C: 2}


def test_no_fds():
    assert closure_depths([], [A, C]) == {A: 0, C: 0}


def test_empty_start():
    assert closure([FD.of([A], B)], []) == frozenset()


def test_conjunction_needs_every_left_attribute():
    fds = [FD.of([A, B], C)]
    assert closure(fds, [A]) == {A}
    assert closure_depths(fds, [A, B]) == {A: 0, B: 0, C: 1}


def test_depth_is_shortest_derivation():
    # D is reachable by a 3-step chain and by a 1-step rule; depth is 1.
    fds = [FD.of([A], B), FD.of([B], C), FD.of([C], D), FD.of([A], D)]
    assert closure_depths(fds, [A])[D] == 1


def test_depth_of_conjunction_is_one_more_than_its_deepest_premise():
    # B at depth 1, C at depth 2, so BC -> D fires in round 3.
    fds = [FD.of([A], B), FD.of([B], C), FD.of([B, C], D)]
    assert closure_depths(fds, [A]) == {A: 0, B: 1, C: 2, D: 3}


def test_cycle_terminates():
    fds = [FD.of([A], B), FD.of([B], A)]
    assert closure_depths(fds, [A]) == {A: 0, B: 1}


def test_unreachable_attribute_is_absent():
    fds = [FD.of([A], B), FD.of([C, D], A)]
    depths = closure_depths(fds, [A])
    assert C not in depths and D not in depths and E not in depths


def test_fd_rejects_empty_left_side():
    with pytest.raises(ValueError):
        FD.of([], A)


def counter_closure(n_attrs, fds, start):
    """Linear-time closure: count unmet left-side attributes per FD."""
    fds = list(fds)
    unmet = [len(fd.lhs) for fd in fds]
    uses = [[] for _ in range(n_attrs)]
    for i, fd in enumerate(fds):
        for a in fd.lhs:
            uses[a].append(i)
    derived = set(start)
    queue = deque(derived)
    while queue:
        a = queue.popleft()
        for i in uses[a]:
            unmet[i] -= 1
            if unmet[i] == 0 and fds[i].rhs not in derived:
                derived.add(fds[i].rhs)
                queue.append(fds[i].rhs)
    return frozenset(derived)


def random_instances(count, seed):
    rng = random.Random(seed)
    for _ in range(count):
        n_attrs = rng.randint(2, 12)
        yield random_instance(
            rng,
            n_attrs=n_attrs,
            n_fds=rng.randint(0, 20),
            max_lhs=rng.randint(1, 3),
            max_start=rng.randint(1, 3),
        )


def test_matches_counter_based_closure():
    for inst in random_instances(2000, seed=1):
        assert inst.closure == counter_closure(inst.n_attrs, inst.fds, inst.start)


def test_closure_properties():
    for inst in random_instances(2000, seed=2):
        result = inst.closure
        # Contains the starting set.
        assert inst.start <= result
        # Closed: no FD can add anything more.
        for fd in inst.fds:
            if fd.lhs <= result:
                assert fd.rhs in result
        # Idempotent: the closure of the closure is itself.
        assert closure(inst.fds, result) == result


def test_depths_satisfy_their_recurrence():
    for inst in random_instances(2000, seed=3):
        for a, d in inst.depths.items():
            if a in inst.start:
                assert d == 0
                continue
            # Depth is 1 + the deepest premise, minimized over the FDs that
            # derive this attribute and whose premises are all derivable.
            candidates = [
                1 + max(inst.depths[p] for p in fd.lhs)
                for fd in inst.fds
                if fd.rhs == a and all(p in inst.depths for p in fd.lhs)
            ]
            assert candidates and d == min(candidates)


def test_monotone_in_the_starting_set():
    for inst in random_instances(500, seed=4):
        extra = (min(inst.start) + 1) % inst.n_attrs
        assert inst.closure <= closure(inst.fds, inst.start | {extra})


def test_generator_output_is_well_formed():
    for inst in random_instances(500, seed=5):
        assert 1 <= len(inst.start) <= 3
        assert len(set(inst.fds)) == len(inst.fds)
        for fd in inst.fds:
            assert fd.rhs not in fd.lhs
            assert all(0 <= a < inst.n_attrs for a in fd.lhs | {fd.rhs})
        assert len(inst.labels()) == inst.n_attrs
        assert sum(inst.labels()) == len(inst.closure)


def test_generator_is_reproducible():
    first = [i for i in random_instances(20, seed=7)]
    second = [i for i in random_instances(20, seed=7)]
    assert first == second
