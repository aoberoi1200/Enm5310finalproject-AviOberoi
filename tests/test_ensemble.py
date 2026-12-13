import math

import pytest
import torch

from fdclosure.ensemble import (
    auroc, available_seeds, binary_entropy, load_model, member_probabilities,
    reliability, uncertainty,
)
from fdclosure.closure import FD
from fdclosure.generate import Instance
from fdclosure.closure import closure_depths
from fdclosure.model import ClosureNet, collate
from fdclosure.train import TrainConfig, predict, save_run


def test_binary_entropy_known_values():
    h = binary_entropy(torch.tensor([0.5, 0.0, 1.0, 0.25]))
    assert h[0].item() == pytest.approx(1.0)
    assert h[1].item() == pytest.approx(0.0, abs=1e-5)
    assert h[2].item() == pytest.approx(0.0, abs=1e-5)
    assert h[3].item() == pytest.approx(-(0.25 * math.log2(0.25) + 0.75 * math.log2(0.75)))


def test_copies_that_agree_have_no_disagreement():
    members = torch.full((5, 2, 3), 0.5)
    u = uncertainty(members)
    assert torch.allclose(u["total"], torch.ones(2, 3))
    assert torch.allclose(u["disagreement"], torch.zeros(2, 3), atol=1e-6)


def test_copies_that_split_have_full_disagreement():
    members = torch.tensor([0.0, 1.0]).view(2, 1, 1)
    u = uncertainty(members)
    assert u["probability"].item() == pytest.approx(0.5)
    assert u["total"].item() == pytest.approx(1.0)
    assert u["disagreement"].item() == pytest.approx(1.0, abs=1e-4)


def test_disagreement_is_between_zero_and_total():
    members = torch.rand(5, 40, 16, generator=torch.Generator().manual_seed(0))
    u = uncertainty(members)
    assert (u["disagreement"] >= 0).all()
    assert (u["disagreement"] <= u["total"] + 1e-6).all()


def test_auroc_known_values():
    positive = torch.tensor([0, 0, 1, 1])
    assert auroc(torch.tensor([0.1, 0.2, 0.8, 0.9]), positive) == pytest.approx(1.0)
    assert auroc(torch.tensor([0.9, 0.8, 0.2, 0.1]), positive) == pytest.approx(0.0)
    assert auroc(torch.tensor([0.1, 0.4, 0.35, 0.8]), positive) == pytest.approx(0.75)
    assert auroc(torch.zeros(4), positive) == pytest.approx(0.5)  # all tied
    assert math.isnan(auroc(torch.rand(4), torch.zeros(4)))


def test_auroc_matches_counting_pairs():
    g = torch.Generator().manual_seed(1)
    score = torch.randint(0, 5, (200,), generator=g).float()  # many ties
    positive = torch.rand(200, generator=g) < 0.3
    pos, neg = score[positive], score[~positive]
    wins = (pos[:, None] > neg[None, :]).double() + 0.5 * (pos[:, None] == neg[None, :]).double()
    assert auroc(score, positive) == pytest.approx(wins.mean().item(), abs=1e-9)


def test_reliability_of_a_calibrated_and_a_miscalibrated_predictor():
    g = torch.Generator().manual_seed(2)
    prob = torch.rand(50_000, generator=g)
    label = (torch.rand(50_000, generator=g) < prob).float()
    assert reliability(prob, label)["calibration_error"] < 0.02
    always_no = reliability(torch.zeros(1000), torch.cat([torch.ones(300), torch.zeros(700)]))
    assert always_no["calibration_error"] == pytest.approx(0.3)
    assert sum(b["count"] for b in always_no["bins"]) == 1000


def test_saved_runs_load_back_as_an_ensemble(tmp_path):
    fds = [FD.of([0], 1), FD.of([1], 2)]
    inst = Instance(4, tuple(fds), frozenset([0]), closure_depths(fds, [0]))
    data = collate([inst])
    originals = {}
    for seed in (0, 3):
        torch.manual_seed(seed)
        model = ClosureNet(rounds=2, hidden=8)
        config = TrainConfig(rounds=2, seed=seed, hidden=8)
        record = {"config": config.__dict__ | {}, "history": []}
        save_run(model, record, tmp_path)
        originals[seed] = predict(model, data)

    assert available_seeds(tmp_path, "mixed", 2) == [0, 3]
    assert available_seeds(tmp_path, "shallow", 2) == []
    members = member_probabilities(tmp_path, "mixed", 2, data)
    assert members.shape == (2, 1, 4)
    assert torch.allclose(members[0], originals[0])
    assert torch.allclose(members[1], originals[3])
    assert isinstance(load_model(tmp_path / "mixed_K2_seed0"), ClosureNet)
