"""Ensembles: several copies of one network, trained from different seeds.

Every copy sees the same data and has the same design; only the random
starting weights and the shuffling differ. Where the data pins the answer
down, the copies agree. Where it does not, they are free to differ. Two
numbers per attribute summarise this, both in bits (0 to 1):

  total uncertainty   entropy of the averaged prediction. High when the
                      ensemble as a whole is unsure, for any reason.
  disagreement        total uncertainty minus the average entropy of the
                      individual copies. High only when the copies give
                      different answers from each other.

A copy that says 0.5 on its own is unsure. Five copies that all say 0.5
have high total uncertainty and zero disagreement. Five copies split
between 0.02 and 0.98 have high disagreement.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from fdclosure.model import Batch, ClosureNet
from fdclosure.train import TrainConfig, predict

EPS = 1e-7


def load_model(run_dir: str | Path) -> ClosureNet:
    """Rebuild the trained network saved in one run folder."""
    run_dir = Path(run_dir)
    saved = json.loads((run_dir / "metrics.json").read_text())["config"]
    model = ClosureNet(rounds=saved["rounds"], hidden=saved["hidden"], tied=saved["tied"])
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu"))
    return model.eval()


def available_seeds(runs_dir: str | Path, design: str, rounds: int, tied: bool = False) -> list[int]:
    """Seeds for which a finished run exists."""
    stem = TrainConfig(rounds=rounds, design=design, tied=tied).name.rsplit("seed", 1)[0]
    seeds = []
    for path in Path(runs_dir).glob(f"{stem}seed*/model.pt"):
        seeds.append(int(path.parent.name.rsplit("seed", 1)[1]))
    return sorted(seeds)


def member_probabilities(
    runs_dir: str | Path, design: str, rounds: int, data: Batch,
    seeds: list[int] | None = None, tied: bool = False,
) -> torch.Tensor:
    """Each copy's predictions, shape [copies, instances, attributes]."""
    seeds = available_seeds(runs_dir, design, rounds, tied) if seeds is None else seeds
    if not seeds:
        raise FileNotFoundError(f"no {design} runs with {rounds} rounds in {runs_dir}")
    members = []
    for seed in seeds:
        name = TrainConfig(rounds=rounds, design=design, tied=tied, seed=seed).name
        members.append(predict(load_model(Path(runs_dir) / name), data))
    return torch.stack(members)


def binary_entropy(p: torch.Tensor) -> torch.Tensor:
    """Entropy in bits of a yes/no prediction with probability p of yes."""
    p = p.clamp(EPS, 1 - EPS)
    return -(p * p.log2() + (1 - p) * (1 - p).log2())


def uncertainty(members: torch.Tensor) -> dict[str, torch.Tensor]:
    """Ensemble prediction and its two uncertainties, each [instances, attributes]."""
    mean = members.mean(dim=0)
    total = binary_entropy(mean)
    within = binary_entropy(members).mean(dim=0)
    return {
        "probability": mean,
        "total": total,
        # Never negative in exact arithmetic (entropy is concave); clamp rounding noise.
        "disagreement": (total - within).clamp(min=0.0),
    }


def log_loss(prob: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
    p = prob.clamp(EPS, 1 - EPS)
    return -(label * p.log() + (1 - label) * (1 - p).log())


def auroc(score: torch.Tensor, positive: torch.Tensor) -> float:
    """Chance that a random positive has a higher score than a random negative.

    0.5 means the score carries no information; 1.0 means it separates the
    two groups perfectly. Ties count half.
    """
    score, positive = score.flatten().double(), positive.flatten().bool()
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = torch.argsort(score)
    ranks = torch.empty_like(score)
    ranks[order] = torch.arange(1, len(score) + 1, dtype=torch.double)
    # Give tied scores the average of their ranks.
    values, inverse, counts = torch.unique(score, return_inverse=True, return_counts=True)
    if len(values) < len(score):
        sums = torch.zeros(len(values), dtype=torch.double).scatter_add_(0, inverse, ranks)
        ranks = (sums / counts)[inverse]
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def reliability(prob: torch.Tensor, label: torch.Tensor, bins: int = 10) -> dict:
    """Compare predicted probabilities with how often the attribute is derivable.

    Predictions are grouped into equal-width bins. In a calibrated model, of
    the attributes given probability near 0.7, about 70% are derivable. The
    calibration error is the average gap between the two, weighted by how
    many predictions fall in each bin.
    """
    prob, label = prob.flatten(), label.flatten()
    index = (prob * bins).long().clamp(max=bins - 1)
    rows, error = [], 0.0
    for b in range(bins):
        inside = index == b
        count = int(inside.sum())
        if count == 0:
            continue
        predicted = prob[inside].mean().item()
        observed = label[inside].mean().item()
        rows.append({"low": b / bins, "high": (b + 1) / bins, "count": count,
                     "predicted": predicted, "observed": observed})
        error += count / len(prob) * abs(predicted - observed)
    return {"bins": rows, "calibration_error": error, "count": len(prob)}


def analyze(members: torch.Tensor, data, rounds: int) -> dict:
    """Everything reported for one ensemble.

    `data` is any batch with start, label and depth; `rounds` is the
    ensemble's reach, used to decide which attributes count as beyond it.
    """
    u = uncertainty(members)
    prob = u["probability"]
    scored = data.start == 0  # starting attributes are given, so they are not scored
    correct = (prob > 0.5) == (data.label > 0.5)
    member_correct = (members > 0.5) == (data.label > 0.5)
    loss = log_loss(prob, data.label)
    member_loss = log_loss(members, data.label.expand_as(members))

    by_depth = {}
    for d in [-1] + list(range(1, int(data.depth.max()) + 1)):
        mask = (data.depth == d) & scored
        if not mask.any():
            continue
        per_copy = member_correct[:, mask].float().mean(dim=1)
        by_depth["not derivable" if d < 0 else str(d)] = {
            "attributes": int(mask.sum()),
            "accuracy": correct[mask].float().mean().item(),
            "copy_accuracy_mean": per_copy.mean().item(),
            "copy_accuracy_std": per_copy.std().item() if len(per_copy) > 1 else 0.0,
            "probability": prob[mask].mean().item(),
            "total": u["total"][mask].mean().item(),
            "disagreement": u["disagreement"][mask].mean().item(),
            "log_loss": loss[mask].mean().item(),
            "copy_log_loss": member_loss[:, mask].mean().item(),
        }

    beyond = (data.depth > rounds)[scored]
    wrong = (~correct)[scored]
    detect = {
        name: {
            "beyond_reach": auroc(u[name][scored], beyond),
            "errors": auroc(u[name][scored], wrong),
        }
        for name in ("total", "disagreement")
    }
    copy_errors = [reliability(m[scored], data.label[scored])["calibration_error"] for m in members]
    return {
        "copies": members.shape[0],
        "by_depth": by_depth,
        "detect": detect,
        "attributes_beyond_reach": int(beyond.sum()),
        "attributes_wrong": int(wrong.sum()),
        "reliability": reliability(prob[scored], data.label[scored]),
        "copy_calibration_error": sum(copy_errors) / len(copy_errors),
    }


def show(title: str, rounds: int, result: dict, divider: str = "") -> None:
    """Print one ensemble's table. A dividing line goes after depth `rounds`."""
    print(f"\n{title}, {result['copies']} copies")
    print(f"{'depth':>14} {'attributes':>10} {'accuracy':>9} {'± copies':>9} {'probability':>12} "
          f"{'total unc.':>11} {'disagreement':>13} {'log loss':>9}")
    for key, s in result["by_depth"].items():
        if key == str(rounds + 1):
            print(f"{'':>14} {divider or f'--- beyond K = {rounds} ---'}")
        print(f"{key:>14} {s['attributes']:>10,} {100 * s['accuracy']:>8.1f}% "
              f"{100 * s['copy_accuracy_std']:>8.1f}% {s['probability']:>12.3f} "
              f"{s['total']:>11.3f} {s['disagreement']:>13.3f} {s['log_loss']:>9.3f}")
    d = result["detect"]
    if result["attributes_beyond_reach"]:
        print(f"  Detecting attributes beyond reach (AUROC): total uncertainty "
              f"{d['total']['beyond_reach']:.3f}, disagreement {d['disagreement']['beyond_reach']:.3f}")
    if result["attributes_wrong"]:
        print(f"  Detecting the ensemble's errors (AUROC):   total uncertainty "
              f"{d['total']['errors']:.3f}, disagreement {d['disagreement']['errors']:.3f}")
    print(f"  Calibration error: ensemble {result['reliability']['calibration_error']:.4f}, "
          f"single copy {result['copy_calibration_error']:.4f}")
