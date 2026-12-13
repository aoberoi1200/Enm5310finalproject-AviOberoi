import itertools
import random

import numpy as np
import pytest

from fdclosure.armstrong import (
    agree_table, armstrong_relation, closed_sets, closure_from_table, closure_table,
    meet_irreducibles, satisfies, to_mask,
)
from fdclosure.closure import FD, closure
from fdclosure.generate import random_instance


def subsets(n):
    for size in range(n + 1):
        yield from itertools.combinations(range(n), size)


def random_fds(seed, n_attrs=6, n_fds=6):
    return list(random_instance(random.Random(seed), n_attrs, n_fds, max_lhs=2, max_start=2).fds)


def test_closure_table_matches_forward_chaining():
    for seed in range(20):
        fds = random_fds(seed)
        table = closure_table(fds, 6)
        for s in subsets(6):
            assert table[to_mask(s)] == to_mask(closure(fds, s))


def test_no_fds_means_every_set_is_closed():
    assert len(closed_sets([], 4)) == 16
    # The meet-irreducible ones are the four sets missing exactly one attribute.
    assert sorted(meet_irreducibles([], 4).tolist()) == sorted(15 ^ (1 << a) for a in range(4))


def test_a_chain_of_fds():
    # A -> B -> C: the closed sets are {}, C, BC, ABC.
    fds = [FD.of([0], 1), FD.of([1], 2)]
    assert closed_sets(fds, 3).tolist() == [0b000, 0b100, 0b110, 0b111]
    assert meet_irreducibles(fds, 3).tolist() == [0b000, 0b100, 0b110]


def test_meet_irreducibles_match_the_definition():
    for seed in range(20):
        fds = random_fds(seed)
        closed = set(closed_sets(fds, 6).tolist())
        full = (1 << 6) - 1
        expected = []
        for m in closed - {full}:
            above = [c for c in closed if c != m and c & m == m]
            meet = full
            for c in above:
                meet &= c
            if meet != m:
                expected.append(m)
        assert sorted(meet_irreducibles(fds, 6).tolist()) == sorted(expected)


def test_every_closed_set_is_an_intersection_of_meet_irreducibles():
    for seed in range(20):
        fds = random_fds(seed)
        irreducible = meet_irreducibles(fds, 6).tolist()
        full = (1 << 6) - 1
        for c in closed_sets(fds, 6).tolist():
            meet = full
            for m in irreducible:
                if m & c == c:
                    meet &= m
            assert meet == c


def test_the_table_satisfies_exactly_the_fds_that_follow():
    """The defining property of an Armstrong relation, checked for every FD."""
    for seed in range(12):
        fds = random_fds(seed, n_attrs=5, n_fds=5)
        relation = armstrong_relation(fds, 5)
        for lhs in subsets(5):
            implied = closure(fds, lhs)
            for rhs in range(5):
                assert satisfies(relation, lhs, rhs) == (rhs in implied)


def test_closure_is_read_off_the_table_without_chaining():
    rng = random.Random(0)
    for seed in range(40):
        inst = random_instance(rng, 10, 12, max_lhs=2, max_start=2)
        table = agree_table(inst.fds, 10)
        assert closure_from_table(table, inst.start) == inst.closure
        assert closure_from_table(table, []) == closure(inst.fds, [])


def test_start_set_in_no_row_gives_every_attribute():
    fds = [FD.of([0], 1), FD.of([1], 0), FD.of([0, 1], 2)]
    table = agree_table(fds, 3)
    assert closure_from_table(table, [0]) == frozenset({0, 1, 2}) == closure(fds, [0])


def test_agree_table_shape_and_type():
    table = agree_table([FD.of([0], 1)], 3)
    assert table.dtype == np.float32 and table.shape[1] == 3
    assert set(np.unique(table)) <= {0.0, 1.0}


def test_too_many_attributes_is_refused():
    with pytest.raises(ValueError):
        closure_table([], 21)
