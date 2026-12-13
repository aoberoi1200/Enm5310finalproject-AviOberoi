"""A network that answers closure questions by reading an Armstrong relation.

The rule reader in model.py is handed the FDs and has to chain them, one
round of message passing per derivation step. This network is handed the
same FD set in a different form, its Armstrong relation (see armstrong.py),
and uses a single round:

  1. every row looks at all attributes: which are in the starting set, and
     which does the row contain;
  2. every row sends a message to every attribute;
  3. every attribute combines the messages it received into one logit.

One round is enough in principle, because an attribute is in the closure
exactly when no row contains the whole starting set and lacks the
attribute. As in the rule reader, there are no attribute identities and no
row identities, so reordering attributes or rows changes nothing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn

from fdclosure.armstrong import agree_table
from fdclosure.generate import Instance


@dataclass
class TableBatch:
    """A batch of instances, each with its Armstrong relation.

    B instances, N attributes, R rows (shorter tables are padded).

    start:    [B, N]     1 where the attribute is in the starting set
    table:    [B, R, N]  1 where the row contains the attribute
    row_mask: [B, R]     1 for real rows, 0 for padding
    label:    [B, N]     1 where the attribute is in the closure
    depth:    [B, N]     round in which the attribute is derived, -1 if never
    """

    start: torch.Tensor
    table: torch.Tensor
    row_mask: torch.Tensor
    label: torch.Tensor
    depth: torch.Tensor

    def __len__(self) -> int:
        return len(self.start)

    def take(self, index: torch.Tensor) -> "TableBatch":
        return TableBatch(*(t[index] for t in vars(self).values()))


def collate_tables(
    instances: Sequence[Instance], tables: Sequence[np.ndarray] | None = None
) -> TableBatch:
    """Build each instance's Armstrong relation (unless given) and batch them."""
    n_attrs = instances[0].n_attrs
    if any(i.n_attrs != n_attrs for i in instances):
        raise ValueError("all instances in a batch need the same number of attributes")
    if tables is None:
        tables = [agree_table(i.fds, n_attrs) for i in instances]
    b, r = len(instances), max(1, max(len(t) for t in tables))

    start = torch.zeros(b, n_attrs)
    table = torch.zeros(b, r, n_attrs)
    row_mask = torch.zeros(b, r)
    depth = torch.full((b, n_attrs), -1, dtype=torch.long)
    for i, (inst, rows) in enumerate(zip(instances, tables)):
        start[i, list(inst.start)] = 1.0
        table[i, : len(rows)] = torch.from_numpy(rows)
        row_mask[i, : len(rows)] = 1.0
        for a, d in inst.depths.items():
            depth[i, a] = d
    return TableBatch(start, table, row_mask, (depth >= 0).float(), depth)


class TableReader(nn.Module):
    """One round of message passing: attributes -> rows -> attributes."""

    rounds = 1

    def __init__(self, hidden: int = 64, aggregate: str = "max") -> None:
        """`aggregate` is how messages are combined: "sum" adds them up,
        "max" keeps the largest value in each position. A sum counts how
        many messages said something; a max only records whether any did.
        The closure question is of the second kind ("does any row object?"),
        and a network trained with sums stops being reliable once a count
        goes past what it saw in training, for example with larger starting
        sets. See scripts/check_start_sizes.py.
        """
        super().__init__()
        if aggregate not in ("sum", "max"):
            raise ValueError("aggregate must be 'sum' or 'max'")
        self.aggregate = aggregate
        self.cell = nn.Sequential(nn.Linear(2, hidden), nn.ReLU())
        self.row = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU()
        )
        self.message = nn.Sequential(nn.Linear(hidden + 1, hidden), nn.ReLU())
        self.readout = nn.Sequential(nn.Linear(hidden + 1, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, batch: TableBatch) -> torch.Tensor:
        """Return logits of shape [B, N]."""
        b, r, n = batch.table.shape
        # 1. Each row sums over attributes what it sees in each cell:
        #    (is the attribute in the starting set, does the row contain it).
        cells = torch.stack([batch.start[:, None, :].expand(b, r, n), batch.table], dim=-1)
        seen = self.cell(cells)  # [B, R, N, H]
        row = self.row(seen.sum(dim=2) if self.aggregate == "sum" else seen.amax(dim=2))  # [B, R, H]
        # 2. Each row sends each attribute a message that depends on the
        #    row's state and on whether the row contains that attribute.
        pair = torch.cat([row[:, :, None, :].expand(b, r, n, -1), batch.table[..., None]], dim=-1)
        message = self.message(pair) * batch.row_mask[:, :, None, None]
        # 3. Each attribute combines its messages. Padded rows sent zeros, which
        #    change neither a sum nor a max (messages are never negative).
        received = message.sum(dim=1) if self.aggregate == "sum" else message.amax(dim=1)  # [B, N, H]
        return self.readout(torch.cat([received, batch.start[..., None]], dim=-1)).squeeze(-1)


@torch.no_grad()
def predict_tables(model: TableReader, data: TableBatch, batch_size: int = 256) -> torch.Tensor:
    """Predicted probabilities, shape [instances, attributes]."""
    model.eval()
    parts = []
    for i in range(0, len(data), batch_size):
        parts.append(torch.sigmoid(model(data.take(torch.arange(i, min(i + batch_size, len(data)))))))
    return torch.cat(parts)


def load_table_reader(run_dir: str | Path) -> TableReader:
    """Rebuild the trained table reader saved in one run folder."""
    run_dir = Path(run_dir)
    config = json.loads((run_dir / "metrics.json").read_text())["config"]
    model = TableReader(hidden=config["hidden"], aggregate=config.get("aggregate", "sum"))
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu"))
    return model.eval()
