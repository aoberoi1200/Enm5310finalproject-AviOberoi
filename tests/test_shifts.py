import random

import pytest

from fdclosure.closure import closure_depths
from fdclosure.shifts import SHIFTS, chain, cycle, merge, random_sets, sample


@pytest.mark.parametrize("name", list(SHIFTS))
def test_every_shift_gives_valid_exactly_solved_problems(name):
    problems = sample(name, 20)
    assert len(problems) == 20
    for q in problems:
        assert q.depths == closure_depths(q.fds, q.start)
        assert q.start and all(0 <= a < q.n_attrs for a in q.start)
        assert len(set(q.fds)) == len(q.fds)
        assert all(fd.rhs not in fd.lhs for fd in q.fds)


def test_samples_are_repeatable_and_differ_by_seed():
    assert sample("as trained", 10) == sample("as trained", 10)
    assert sample("as trained", 10, seed=1) != sample("as trained", 10)


def test_each_shift_changes_what_it_says():
    assert all(len(q.fds) == 20 and q.n_attrs == 16 for q in sample("as trained", 30))
    assert all(max(len(fd.lhs) for fd in q.fds) <= 2 for q in sample("as trained", 30))
    assert all(min(len(fd.lhs) for fd in q.fds) >= 3 for q in sample("left sides 3-4", 30))
    assert all(len(q.fds) == 10 for q in sample("10 FDs", 30))
    assert all(len(q.fds) == 40 for q in sample("40 FDs", 30))
    assert all(q.n_attrs == 12 for q in sample("12 attributes", 30))
    assert all(q.n_attrs == 20 for q in sample("20 attributes", 5))
    # Random shifts skip problems in which nothing is derivable.
    assert all(q.max_depth >= 1 for q in sample("10 FDs", 30))


def test_chain_and_cycle_reach_depth_15():
    rng = random.Random(0)
    chains = [chain(rng) for _ in range(200)]
    assert max(q.max_depth for q in chains) == 15
    assert all(len(q.closure) == q.max_depth + 1 for q in chains)  # one new attribute per round
    rings = [cycle(rng) for _ in range(20)]
    assert all(q.max_depth == 15 and len(q.closure) == 16 for q in rings)


def test_merge_needs_both_chains():
    rng = random.Random(0)
    depths = set()
    for _ in range(100):
        q = merge(rng)
        if len(q.start) == 2:
            assert q.max_depth == 8 and len(q.closure) == 16
        else:
            assert q.max_depth == 6 and len(q.closure) == 7  # one chain only
        depths.add(q.max_depth)
    assert depths == {6, 8}


def test_a_shift_in_which_nothing_could_fire_is_refused():
    with pytest.raises(ValueError):
        random_sets(lhs_sizes=(3, 4), start_sizes=(1, 2))
