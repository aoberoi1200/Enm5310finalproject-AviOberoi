import random

import pytest
import torch

from fdclosure.closure import FD, closure_depths
from fdclosure.generate import Instance, random_instance, with_start
from fdclosure.model import loss_fn
from fdclosure.table_model import (
    TableReader, collate_tables, load_table_reader, predict_tables,
)
from fdclosure.train import by_depth
from fdclosure.train_table import (
    SHALLOW_DEPTH, TableConfig, save_table_run, shallow_part, train_table,
)


def some_instances(n=24, seed=0):
    rng = random.Random(seed)
    return [random_instance(rng, 8, 8, max_lhs=2, max_start=2) for _ in range(n)]


def test_collate_pads_tables_and_copies_labels():
    insts = some_instances()
    data = collate_tables(insts)
    assert data.table.shape[0] == len(insts) and data.table.shape[2] == 8
    for i, inst in enumerate(insts):
        rows = int(data.row_mask[i].sum())
        assert data.table[i, rows:].sum() == 0  # padding is empty
        assert set(torch.nonzero(data.label[i]).flatten().tolist()) == set(inst.closure)
        assert set(torch.nonzero(data.start[i]).flatten().tolist()) == set(inst.start)


@pytest.mark.parametrize("aggregate", ["sum", "max"])
def test_padding_rows_do_not_change_the_output(aggregate):
    insts = some_instances(6)
    model = TableReader(hidden=16, aggregate=aggregate).eval()
    together = model(collate_tables(insts))
    for i, inst in enumerate(insts):
        alone = model(collate_tables([inst]))
        assert torch.allclose(together[i], alone[0], atol=1e-5)


@pytest.mark.parametrize("aggregate", ["sum", "max"])
def test_reordering_rows_or_attributes_changes_nothing_else(aggregate):
    inst = some_instances(1, seed=3)[0]
    data = collate_tables([inst])
    model = TableReader(hidden=16, aggregate=aggregate).eval()
    out = model(data)

    rows = torch.randperm(data.table.shape[1], generator=torch.Generator().manual_seed(0))
    shuffled = collate_tables([inst])
    shuffled.table, shuffled.row_mask = data.table[:, rows], data.row_mask[:, rows]
    assert torch.allclose(model(shuffled), out, atol=1e-5)

    attrs = torch.randperm(8, generator=torch.Generator().manual_seed(1))
    moved = collate_tables([inst])
    moved.table, moved.start = data.table[:, :, attrs], data.start[:, attrs]
    assert torch.allclose(model(moved), out[:, attrs], atol=1e-5)


@pytest.mark.parametrize("aggregate", ["sum", "max"])
def test_one_round_can_represent_the_exact_answer(aggregate):
    """Weights set by hand: the reader computes the closure exactly, at any depth.

    The same weights work whether messages are summed or maxed.
    """
    model = TableReader(hidden=4, aggregate=aggregate)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        # cell: fires (value 1) when an attribute is in the start set and missing from the row.
        model.cell[0].weight[0] = torch.tensor([1.0, -1.0]); model.cell[0].bias[0] = 0.0
        # row: state[0] = 1 when no such attribute exists, i.e. the row contains the start set.
        model.row[0].weight[0, 0] = -1.0; model.row[0].bias[0] = 1.0
        model.row[2].weight[0, 0] = 1.0
        # message: fires when the row contains the start set and lacks this attribute.
        model.message[0].weight[0, 0] = 1.0; model.message[0].weight[0, 4] = -1.0
        # readout: derivable unless some row objected; start attributes are always in.
        model.readout[0].weight[0, 0] = 1.0
        model.readout[2].weight[0, 0] = -20.0; model.readout[2].bias[0] = 10.0

    # A chain of depth 7, far deeper than one round of rule reading could follow.
    fds = [FD.of([i], i + 1) for i in range(7)]
    chain = Instance(8, tuple(fds), frozenset([0]), closure_depths(fds, [0]))
    insts = some_instances(40, seed=5) + [chain]
    data = collate_tables(insts)
    prob = predict_tables(model, data)
    assert ((prob > 0.5).float() == data.label).all()
    assert data.depth.max() == 7

    # The same weights stay exact for starting sets of any size.
    rng = random.Random(9)
    wide = [with_start(i, rng.sample(range(8), rng.randint(3, 7))) for i in insts]
    wide_data = collate_tables(wide)
    assert ((predict_tables(model, wide_data) > 0.5).float() == wide_data.label).all()


def test_training_learns_and_saved_runs_load_back(tmp_path):
    train, val = collate_tables(some_instances(200, seed=1)), collate_tables(some_instances(60, seed=2))
    before = loss_fn(TableReader(hidden=32)(val), val).item()
    config = TableConfig(epochs=20, hidden=32, lr=5e-3)
    model, record = train_table(config, train, val, log=lambda _: None)
    # A loose bar on purpose: the point is that the loss falls, not by how much.
    assert record["history"][-1]["train_loss"] < 0.9 * before
    assert record["reader"] == "table" and 1 <= record["best_epoch"] <= 20
    assert set(record["val_by_depth"]) == set(by_depth(predict_tables(model, val), val))

    run_dir = save_table_run(model, record, tmp_path)
    assert run_dir.name == "tablemax_mixed_seed0"
    again = load_table_reader(run_dir)
    assert torch.allclose(predict_tables(again, val), predict_tables(model, val))


def test_shallow_design_trains_on_shallow_problems_only():
    data = collate_tables(some_instances(80, seed=4))
    part = shallow_part(data)
    assert 0 < len(part) < len(data)
    assert part.depth.max() <= SHALLOW_DEPTH
    assert TableConfig(design="shallow").epochs > TableConfig(design="mixed").epochs
    assert TableConfig(design="shallow", seed=3).name == "tablemax_shallow_seed3"


def test_the_two_kinds_of_reader_are_named_apart():
    assert TableConfig(aggregate="max", seed=2).name == "tablemax_mixed_seed2"
    assert TableConfig(aggregate="sum", seed=2).name == "table_mixed_seed2"


def test_a_max_reader_saves_and_loads_as_a_max_reader(tmp_path):
    data = collate_tables(some_instances(40, seed=6))
    model, record = train_table(TableConfig(epochs=1, hidden=8, aggregate="max"), data, data, log=lambda _: None)
    again = load_table_reader(save_table_run(model, record, tmp_path))
    assert again.aggregate == "max"
    assert torch.allclose(predict_tables(again, data), predict_tables(model, data))


def test_with_start_recomputes_the_answer():
    fds = [FD.of([0], 1), FD.of([1, 2], 3)]
    base = Instance(4, tuple(fds), frozenset([0]), closure_depths(fds, [0]))
    asked = with_start(base, [0, 2])
    assert asked.fds == base.fds and asked.start == frozenset([0, 2])
    assert asked.depths == {0: 0, 2: 0, 1: 1, 3: 2}
