"""Training and per-depth evaluation.

Two designs share this code:

  mixed    train on problems of every depth
  shallow  train only on problems whose depth is at most the number of rounds

A looped model (tied=True) reuses one round's weights. During training each
batch runs a random number of rounds between `rounds` and twice that, so
the model learns that extra rounds must leave a finished answer alone. When
scored, it repeats the round until its predictions stop changing.

Evaluation always uses problems of every depth and reports each attribute
by its own depth, so a model's behaviour at and beyond its round count can
be read off directly.
"""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import torch

from fdclosure.dataset import load_jsonl
from fdclosure.generate import Instance
from fdclosure.model import Batch, ClosureNet, collate, loss_fn

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class TrainConfig:
    rounds: int
    design: str = "mixed"  # "mixed" or "shallow"
    tied: bool = False
    hidden: int = 64
    epochs: int = 40
    batch_size: int = 64
    lr: float = 1e-3
    grad_clip: float = 1.0  # largest allowed gradient norm per step; 0 turns it off
    seed: int = 0
    data_dir: str = str(ROOT / "data")

    def __post_init__(self) -> None:
        if self.design not in ("mixed", "shallow"):
            raise ValueError("design must be 'mixed' or 'shallow'")

    @property
    def name(self) -> str:
        tied = "_looped" if self.tied else ""
        return f"{self.design}_K{self.rounds}{tied}_seed{self.seed}"


def take(batch: Batch, index: torch.Tensor) -> Batch:
    """The rows of a batch selected by `index`."""
    return Batch(*(t[index] for t in batch.__dict__.values()))


@torch.no_grad()
def predict(model: ClosureNet, data: Batch, batch_size: int = 1024) -> torch.Tensor:
    """Predicted probabilities, shape [instances, attributes]."""
    model.eval()
    parts = []
    for i in range(0, len(data.start), batch_size):
        batch = take(data, torch.arange(i, min(i + batch_size, len(data.start))))
        logits = model.run_to_fixpoint(batch)[0] if model.tied else model(batch)
        parts.append(torch.sigmoid(logits))
    return torch.cat(parts)


def by_depth(prob: torch.Tensor, data: Batch) -> dict[str, dict[str, float]]:
    """Scores for each attribute depth, on attributes outside the start set.

    Keys are "not derivable", "1", "2", ...; each value holds the number of
    attributes, the accuracy, the mean predicted probability, and the mean
    log loss.
    """
    eps = 1e-7
    p = prob.clamp(eps, 1 - eps)
    log_loss = -(data.label * p.log() + (1 - data.label) * (1 - p).log())
    correct = (prob > 0.5) == (data.label > 0.5)

    results: dict[str, dict[str, float]] = {}
    depths = [-1] + list(range(1, int(data.depth.max().item()) + 1))
    for d in depths:
        mask = (data.depth == d) & (data.start == 0)
        if not mask.any():
            continue
        results["not derivable" if d < 0 else str(d)] = {
            "attributes": int(mask.sum()),
            "accuracy": correct[mask].float().mean().item(),
            "mean_probability": prob[mask].mean().item(),
            "log_loss": log_loss[mask].mean().item(),
        }
    return results


def accuracy_within_reach(scores: dict[str, dict[str, float]], rounds: int) -> float:
    """Accuracy over derivable attributes of depth 1..rounds, pooled."""
    reachable = [scores[str(d)] for d in range(1, rounds + 1) if str(d) in scores]
    total = sum(s["attributes"] for s in reachable)
    if total == 0:
        return float("nan")
    return sum(s["accuracy"] * s["attributes"] for s in reachable) / total


def load_training_data(config: TrainConfig) -> tuple[list[Instance], list[Instance]]:
    data_dir = Path(config.data_dir)
    cut = config.rounds if config.design == "shallow" else None
    train = load_jsonl(data_dir / "train.jsonl", max_depth=cut)
    val = load_jsonl(data_dir / "val.jsonl")
    return train, val


def train(
    config: TrainConfig,
    log: Callable[[str], None] = print,
) -> tuple[ClosureNet, dict]:
    """Train one model. Returns it with a record of the run.

    The model returned is the one from the epoch with the lowest validation
    loss, not necessarily the last epoch. Training can sit on a plateau and
    then improve abruptly, and it can also get worse late on, so the last
    epoch is not a safe choice.
    """
    torch.manual_seed(config.seed)
    train_instances, val_instances = load_training_data(config)
    train_data, val_data = collate(train_instances), collate(val_instances)
    # In the shallow design, validation loss is tracked on the same depths
    # the model trains on; the per-depth table still covers every depth.
    if config.design == "shallow":
        shallow_val = collate([i for i in val_instances if i.max_depth <= config.rounds])
    else:
        shallow_val = val_data

    model = ClosureNet(rounds=config.rounds, hidden=config.hidden, tied=config.tied)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    shuffle = torch.Generator().manual_seed(config.seed)
    n = len(train_data.start)

    log(
        f"{config.name}: {n:,} training problems, "
        f"{sum(p.numel() for p in model.parameters()):,} parameters"
    )
    log(f"{'epoch':>5} {'train loss':>11} {'val loss':>10}")

    history = []
    best_loss, best_epoch, best_state = float("inf"), 0, copy.deepcopy(model.state_dict())
    for epoch in range(1, config.epochs + 1):
        model.train()
        order = torch.randperm(n, generator=shuffle)
        total = 0.0
        for i in range(0, n, config.batch_size):
            batch = take(train_data, order[i : i + config.batch_size])
            if config.tied:
                extra = torch.randint(0, config.rounds + 1, (1,), generator=shuffle).item()
                logits = model(batch, rounds=config.rounds + extra)
            else:
                logits = model(batch)
            loss = loss_fn(logits, batch)
            optimizer.zero_grad()
            loss.backward()
            if config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()
            total += loss.item() * len(batch.start)

        val_prob = predict(model, shallow_val).clamp(1e-7, 1 - 1e-7)
        val_loss = torch.nn.functional.binary_cross_entropy(val_prob, shallow_val.label).item()
        history.append({"epoch": epoch, "train_loss": total / n, "val_loss": val_loss})
        log(f"{epoch:>5} {total / n:>11.4f} {val_loss:>10.4f}")
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    log(f"Keeping the model from epoch {best_epoch} (lowest validation loss, {best_loss:.4f}).")
    scores = by_depth(predict(model, val_data), val_data)
    record = {
        "config": asdict(config),
        "history": history,
        "best_epoch": best_epoch,
        "val_by_depth": scores,
        "val_accuracy_within_reach": accuracy_within_reach(scores, config.rounds),
    }
    return model, record


def save_run(model: ClosureNet, record: dict, out_dir: str | Path) -> Path:
    """Write model.pt and metrics.json into out_dir/<run name>/."""
    config = TrainConfig(**record["config"])
    run_dir = Path(out_dir) / config.name
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), run_dir / "model.pt")
    (run_dir / "metrics.json").write_text(json.dumps(record, indent=2))
    return run_dir


def format_scores(scores: dict[str, dict[str, float]], rounds: int) -> str:
    """The per-depth table, with a line marking where the model's reach ends."""
    lines = [f"{'attribute depth':>16} {'attributes':>11} {'accuracy':>9} {'mean predicted prob.':>21}"]
    for key, s in scores.items():
        if key == str(rounds + 1):
            lines.append(f"{'':>16} {'--- beyond ' + str(rounds) + ' rounds ---':>43}")
        lines.append(
            f"{key:>16} {s['attributes']:>11,} {100 * s['accuracy']:>8.1f}% "
            f"{s['mean_probability']:>21.3f}"
        )
    return "\n".join(lines)
