"""Training for the table reader, mirroring train.py.

The two designs mean the same as for the rule reader. The table reader
always has one round, so its shallow design trains only on problems of
depth at most 1.
"""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import torch

from fdclosure.model import loss_fn
from fdclosure.table_model import TableBatch, TableReader, predict_tables
from fdclosure.train import accuracy_within_reach, by_depth

SHALLOW_DEPTH = TableReader.rounds  # the shallow design sees depth <= 1 only
DEFAULT_EPOCHS = {"mixed": 15, "shallow": 60}  # roughly the same number of training steps


@dataclass
class TableConfig:
    design: str = "mixed"  # "mixed" or "shallow"
    aggregate: str = "max"  # "max" or "sum"; see TableReader
    hidden: int = 64
    epochs: int = 0  # 0 = the default for the design
    batch_size: int = 64
    lr: float = 1e-3
    grad_clip: float = 1.0
    seed: int = 0

    def __post_init__(self) -> None:
        if self.design not in DEFAULT_EPOCHS:
            raise ValueError("design must be 'mixed' or 'shallow'")
        if self.epochs <= 0:
            self.epochs = DEFAULT_EPOCHS[self.design]

    @property
    def name(self) -> str:
        kind = "table" if self.aggregate == "sum" else f"table{self.aggregate}"
        return f"{kind}_{self.design}_seed{self.seed}"


def shallow_part(data: TableBatch) -> TableBatch:
    """The problems whose depth is at most SHALLOW_DEPTH."""
    keep = data.depth.max(dim=1).values <= SHALLOW_DEPTH
    return data.take(torch.nonzero(keep).squeeze(-1))


def train_table(
    config: TableConfig, train_data: TableBatch, val_data: TableBatch,
    log: Callable[[str], None] = print,
) -> tuple[TableReader, dict]:
    """Train one table reader. `train_data` and `val_data` hold every depth;
    the shallow design picks out its own part of each.

    As in train.py, the model returned is the one from the epoch with the
    lowest validation loss.
    """
    torch.manual_seed(config.seed)
    if config.design == "shallow":
        train_data, watched = shallow_part(train_data), shallow_part(val_data)
    else:
        watched = val_data

    model = TableReader(hidden=config.hidden, aggregate=config.aggregate)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    shuffle = torch.Generator().manual_seed(config.seed)
    n = len(train_data)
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
            batch = train_data.take(order[i : i + config.batch_size])
            loss = loss_fn(model(batch), batch)
            optimizer.zero_grad()
            loss.backward()
            if config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()
            total += loss.item() * len(batch)

        prob = predict_tables(model, watched).clamp(1e-7, 1 - 1e-7)
        val_loss = torch.nn.functional.binary_cross_entropy(prob, watched.label).item()
        history.append({"epoch": epoch, "train_loss": total / n, "val_loss": val_loss})
        log(f"{epoch:>5} {total / n:>11.4f} {val_loss:>10.4f}")
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    log(f"Keeping the model from epoch {best_epoch} (lowest validation loss, {best_loss:.4f}).")
    scores = by_depth(predict_tables(model, val_data), val_data)
    deepest = int(val_data.depth.max())
    record = {
        "reader": "table",
        "config": asdict(config),
        "history": history,
        "best_epoch": best_epoch,
        "val_by_depth": scores,
        "val_accuracy_within_reach": accuracy_within_reach(scores, SHALLOW_DEPTH),
        "val_accuracy_all_depths": accuracy_within_reach(scores, deepest),
    }
    return model, record


def save_table_run(model: TableReader, record: dict, out_dir: str | Path) -> Path:
    """Write model.pt and metrics.json into out_dir/<run name>/."""
    run_dir = Path(out_dir) / TableConfig(**record["config"]).name
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), run_dir / "model.pt")
    (run_dir / "metrics.json").write_text(json.dumps(record, indent=2))
    return run_dir
