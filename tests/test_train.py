"""Tests for training and per-depth scoring, on a tiny dataset."""

import json
import random

import pytest

torch = pytest.importorskip("torch")

from fdclosure import FD, closure_depths  # noqa: E402
from fdclosure.dataset import balanced_pool, save_jsonl, split_pool  # noqa: E402
from fdclosure.generate import Instance  # noqa: E402
from fdclosure.model import collate  # noqa: E402
from fdclosure.train import (  # noqa: E402
    TrainConfig,
    accuracy_within_reach,
    by_depth,
    format_scores,
    load_training_data,
    save_run,
    train,
)


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("data")
    pool, _ = balanced_pool(random.Random(0), per_depth=40, max_depth=4, n_attrs=12)
    for name, part in split_pool(random.Random(0), pool).items():
        save_jsonl(path / f"{name}.jsonl", part)
    return path


def test_by_depth_scores_each_depth_separately():
    # Chain 0 -> 1 -> 2, attribute 3 unreachable; start = {0}.
    fds = (FD.of([0], 1), FD.of([1], 2))
    inst = Instance(4, fds, frozenset([0]), closure_depths(fds, [0]))
    data = collate([inst])
    prob = torch.tensor([[0.0, 0.9, 0.2, 0.1]])  # wrong only on attribute 2
    scores = by_depth(prob, data)
    assert set(scores) == {"not derivable", "1", "2"}
    assert scores["1"]["accuracy"] == 1.0 and scores["1"]["attributes"] == 1
    assert scores["2"]["accuracy"] == 0.0
    assert scores["not derivable"]["accuracy"] == 1.0
    assert scores["2"]["mean_probability"] == pytest.approx(0.2)
    assert accuracy_within_reach(scores, rounds=1) == 1.0
    assert accuracy_within_reach(scores, rounds=2) == 0.5


def test_shallow_design_trains_only_on_shallow_problems(data_dir):
    shallow, val = load_training_data(TrainConfig(rounds=2, design="shallow", data_dir=str(data_dir)))
    mixed, _ = load_training_data(TrainConfig(rounds=2, design="mixed", data_dir=str(data_dir)))
    assert max(i.max_depth for i in shallow) == 2
    assert max(i.max_depth for i in mixed) == 4
    assert max(i.max_depth for i in val) == 4


def test_unknown_design_is_rejected():
    with pytest.raises(ValueError):
        TrainConfig(rounds=2, design="hard")


def test_training_runs_and_records_results(data_dir, tmp_path):
    config = TrainConfig(rounds=2, epochs=3, hidden=16, data_dir=str(data_dir))
    lines = []
    model, record = train(config, log=lines.append)
    assert len(record["history"]) == 3
    losses = [h["val_loss"] for h in record["history"]]
    assert record["best_epoch"] == losses.index(min(losses)) + 1
    assert record["history"][-1]["train_loss"] < record["history"][0]["train_loss"]
    assert "4" in record["val_by_depth"]
    assert "beyond 2 rounds" in format_scores(record["val_by_depth"], rounds=2)

    run_dir = save_run(model, record, tmp_path)
    assert run_dir.name == "mixed_K2_seed0"
    assert (run_dir / "model.pt").exists()
    assert json.loads((run_dir / "metrics.json").read_text())["config"]["rounds"] == 2


def test_training_is_reproducible(data_dir):
    config = TrainConfig(rounds=1, epochs=1, hidden=8, data_dir=str(data_dir))
    _, first = train(config, log=lambda _: None)
    _, second = train(config, log=lambda _: None)
    assert first["history"] == second["history"]


def test_looped_model_trains_and_is_scored_at_its_fixpoint(data_dir, tmp_path):
    config = TrainConfig(rounds=2, design="shallow", tied=True, epochs=2, hidden=16, data_dir=str(data_dir))
    model, record = train(config, log=lambda _: None)
    assert model.tied and len(list(model.layers)) == 1
    assert save_run(model, record, tmp_path).name == "shallow_K2_looped_seed0"
    assert "4" in record["val_by_depth"]
