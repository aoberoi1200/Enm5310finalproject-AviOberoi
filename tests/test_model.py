"""Tests for the message-passing network.

These check structural properties that hold for any weights, trained or
not: output shape, padding, relabelling, and the K-round locality limit.
"""

import random

import pytest

torch = pytest.importorskip("torch")

from fdclosure import FD, closure_depths  # noqa: E402
from fdclosure.generate import Instance, random_instance  # noqa: E402
from fdclosure.model import ClosureNet, accuracy, collate, loss_fn  # noqa: E402


def make(n_attrs, fds, start):
    fds = tuple(fds)
    return Instance(n_attrs, fds, frozenset(start), closure_depths(fds, start))


def chain(length, start):
    """B0 -> B1 -> ... -> B_length, as an instance with length+1 attributes."""
    return make(length + 1, [FD.of([i], i + 1) for i in range(length)], start)


@pytest.fixture
def instances():
    rng = random.Random(0)
    return [random_instance(rng, n_attrs=10, n_fds=rng.randint(3, 12)) for _ in range(8)]


def test_collate_encodes_the_instance():
    inst = make(4, [FD.of([0, 1], 2), FD.of([2], 3)], [0, 1])
    batch = collate([inst])
    assert batch.start.tolist() == [[1, 1, 0, 0]]
    assert batch.lhs[0].tolist() == [[1, 1, 0, 0], [0, 0, 1, 0]]
    assert batch.rhs[0].tolist() == [[0, 0, 1, 0], [0, 0, 0, 1]]
    assert batch.fd_mask.tolist() == [[1, 1]]
    assert batch.label.tolist() == [[1, 1, 1, 1]]
    assert batch.depth.tolist() == [[0, 0, 1, 2]]


def test_collate_pads_and_marks_underivable_attributes():
    short = make(3, [FD.of([0], 1)], [0])
    long = make(3, [FD.of([0], 1), FD.of([1], 2)], [2])
    batch = collate([short, long])
    assert batch.fd_mask.tolist() == [[1, 0], [1, 1]]
    assert batch.depth.tolist() == [[0, 1, -1], [-1, -1, 0]]
    assert batch.label.tolist() == [[1, 1, 0], [0, 0, 1]]


def test_collate_rejects_mixed_attribute_counts():
    with pytest.raises(ValueError):
        collate([chain(2, [0]), chain(3, [0])])


@pytest.mark.parametrize("tied", [False, True])
def test_output_shape(instances, tied):
    model = ClosureNet(rounds=3, hidden=16, tied=tied)
    assert model(collate(instances)).shape == (8, 10)


def test_padding_does_not_change_outputs(instances):
    torch.manual_seed(0)
    model = ClosureNet(rounds=3, hidden=16)
    alone = [model(collate([inst]))[0] for inst in instances]
    together = model(collate(instances))
    for i, expected in enumerate(alone):
        assert torch.allclose(together[i], expected, atol=1e-5)


def test_relabelling_attributes_relabels_outputs():
    torch.manual_seed(0)
    model = ClosureNet(rounds=3, hidden=16)
    rng = random.Random(1)
    inst = random_instance(rng, n_attrs=10, n_fds=12)
    perm = list(range(10))
    rng.shuffle(perm)  # attribute a is renamed perm[a]
    renamed = make(
        10,
        [FD.of([perm[a] for a in fd.lhs], perm[fd.rhs]) for fd in inst.fds],
        [perm[a] for a in inst.start],
    )
    out = model(collate([inst]))[0]
    out_renamed = model(collate([renamed]))[0]
    for a in range(10):
        assert torch.allclose(out[a], out_renamed[perm[a]], atol=1e-5)


@pytest.mark.parametrize("rounds", [1, 2, 3, 5])
def test_k_rounds_cannot_see_past_depth_k(rounds):
    """The locality limit: on a chain of length K+1, the last attribute's
    output is the same whether or not the first attribute is in the starting
    set, although its true label differs."""
    torch.manual_seed(0)
    model = ClosureNet(rounds=rounds, hidden=16)
    reachable = chain(rounds + 1, start=[0])
    unreachable = chain(rounds + 1, start=[])
    assert reachable.depths[rounds + 1] == rounds + 1
    assert rounds + 1 not in unreachable.depths
    out_yes = model(collate([reachable]))[0, -1]
    out_no = model(collate([unreachable]))[0, -1]
    assert torch.equal(out_yes, out_no)


def run_in_double_precision(model, instance):
    """Output for the last attribute, computed in 64-bit floats."""
    batch = collate([instance])
    for name in ("start", "lhs", "rhs", "fd_mask", "label"):
        setattr(batch, name, getattr(batch, name).double())
    return model.double()(batch)[0, -1]


@pytest.mark.parametrize("rounds", [1, 2, 3, 5])
def test_k_rounds_can_see_depth_k(rounds):
    """One step closer, the starting set does reach the last attribute.

    With untrained weights the effect shrinks at every round and can fall
    below 32-bit rounding error, so this is checked in 64-bit floats.
    """
    torch.manual_seed(0)
    model = ClosureNet(rounds=rounds, hidden=16)
    out_yes = run_in_double_precision(model, chain(rounds, start=[0]))
    out_no = run_in_double_precision(model, chain(rounds, start=[]))
    assert abs((out_yes - out_no).item()) > 1e-10


def test_tied_model_can_run_more_rounds(instances):
    model = ClosureNet(rounds=2, hidden=16, tied=True)
    batch = collate(instances)
    assert model(batch, rounds=6).shape == (8, 10)
    assert len(list(model.layers)) == 1


def test_untied_model_refuses_a_different_round_count(instances):
    model = ClosureNet(rounds=2, hidden=16)
    with pytest.raises(ValueError):
        model(collate(instances), rounds=4)


def test_accuracy_ignores_start_attributes():
    inst = make(3, [FD.of([0], 1)], [0])  # labels: 1, 1, 0; attribute 0 is the start
    batch = collate([inst])
    # Wrong on the start attribute only: still 100% on the scored ones.
    assert accuracy(torch.tensor([[-5.0, 5.0, -5.0]]), batch) == 1.0
    assert accuracy(torch.tensor([[5.0, -5.0, -5.0]]), batch) == 0.5


def test_loss_is_low_for_confident_correct_logits():
    batch = collate([make(3, [FD.of([0], 1)], [0])])
    good = loss_fn(torch.tensor([[9.0, 9.0, -9.0]]), batch)
    bad = loss_fn(torch.tensor([[-9.0, -9.0, 9.0]]), batch)
    assert good < 0.01 < bad


def test_a_few_training_steps_reduce_the_loss(instances):
    torch.manual_seed(0)
    model = ClosureNet(rounds=3, hidden=32)
    batch = collate(instances)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    first = loss_fn(model(batch), batch).item()
    for _ in range(30):
        loss = loss_fn(model(batch), batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < first


def test_fixpoint_needs_a_looped_model(instances):
    with pytest.raises(ValueError):
        ClosureNet(rounds=2, hidden=16).run_to_fixpoint(collate(instances))


def test_fixpoint_stops_at_the_round_limit_or_when_stable(instances):
    torch.manual_seed(0)
    model = ClosureNet(rounds=2, hidden=16, tied=True)
    batch = collate(instances)
    logits, rounds = model.run_to_fixpoint(batch, max_rounds=5, tolerance=0.0)
    assert logits.shape == (8, 10) and 1 <= rounds <= 5
    # With a huge tolerance it stops after the first round.
    assert model.run_to_fixpoint(batch, tolerance=1.0)[1] == 1
    # The logits it returns are those of a plain run with the same round count.
    assert torch.allclose(logits, model(batch, rounds=rounds), atol=1e-6)
