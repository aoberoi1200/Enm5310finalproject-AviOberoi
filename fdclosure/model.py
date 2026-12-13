"""Message-passing network for attribute closure.

Each instance is a graph with one node per attribute and one node per FD.
One round of message passing mirrors one round of forward chaining:

  1. every FD gathers the states of the attributes on its left side,
  2. every FD sends a message to the attribute on its right side,
  3. every attribute updates its state from the messages it received.

After the last round each attribute's state is turned into one number, the
logit of the probability that the attribute is in the closure.

Information moves one FD per round and only in the direction left side ->
right side. So after K rounds an attribute's output depends only on what
lies within K rule applications of it. The network uses no attribute
identities and no statistics shared across nodes, so relabelling the
attributes relabels the outputs and changes nothing else.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn

from fdclosure.generate import Instance


@dataclass
class Batch:
    """A batch of instances as dense tensors.

    B instances, N attributes, M FDs (instances with fewer FDs are padded).

    start:   [B, N]     1 where the attribute is in the starting set
    lhs:     [B, M, N]  1 where the attribute is on the FD's left side
    rhs:     [B, M, N]  1 where the attribute is the FD's right side
    fd_mask: [B, M]     1 for real FDs, 0 for padding
    label:   [B, N]     1 where the attribute is in the closure
    depth:   [B, N]     round in which the attribute is derived, -1 if never
    """

    start: torch.Tensor
    lhs: torch.Tensor
    rhs: torch.Tensor
    fd_mask: torch.Tensor
    label: torch.Tensor
    depth: torch.Tensor

    def to(self, device) -> "Batch":
        return Batch(*(t.to(device) for t in self.__dict__.values()))


def collate(instances: Sequence[Instance]) -> Batch:
    """Turn instances into a Batch. All must have the same number of attributes."""
    n_attrs = instances[0].n_attrs
    if any(i.n_attrs != n_attrs for i in instances):
        raise ValueError("all instances in a batch need the same number of attributes")
    b, m = len(instances), max(1, max(len(i.fds) for i in instances))

    start = torch.zeros(b, n_attrs)
    lhs = torch.zeros(b, m, n_attrs)
    rhs = torch.zeros(b, m, n_attrs)
    fd_mask = torch.zeros(b, m)
    depth = torch.full((b, n_attrs), -1, dtype=torch.long)

    for i, inst in enumerate(instances):
        start[i, list(inst.start)] = 1.0
        for j, fd in enumerate(inst.fds):
            lhs[i, j, list(fd.lhs)] = 1.0
            rhs[i, j, fd.rhs] = 1.0
            fd_mask[i, j] = 1.0
        for a, d in inst.depths.items():
            depth[i, a] = d

    return Batch(start, lhs, rhs, fd_mask, (depth >= 0).float(), depth)


class Round(nn.Module):
    """One round of message passing: attributes -> FDs -> attributes."""

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.premise = nn.Linear(hidden, hidden)
        self.fire = nn.Sequential(nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.update = nn.GRUCell(hidden, hidden)

    def forward(self, h: torch.Tensor, batch: Batch) -> torch.Tensor:
        b, n, hidden = h.shape
        # 1. Each FD sums the transformed states of its left-side attributes.
        gathered = batch.lhs @ self.premise(h)  # [B, M, H]
        # 2. Each FD turns that into a message; padded FDs send nothing.
        message = self.fire(gathered) * batch.fd_mask.unsqueeze(-1)
        # 3. Each attribute sums the messages from FDs that derive it.
        received = batch.rhs.transpose(1, 2) @ message  # [B, N, H]
        updated = self.update(received.reshape(b * n, hidden), h.reshape(b * n, hidden))
        return updated.reshape(b, n, hidden)


class ClosureNet(nn.Module):
    """K rounds of message passing, then a per-attribute logit.

    tied=False: each round has its own weights (the fixed K-round model).
    tied=True:  one set of weights is reused every round (the looped model),
                so the number of rounds can be changed at call time.
    """

    def __init__(self, rounds: int, hidden: int = 64, tied: bool = False) -> None:
        super().__init__()
        if rounds < 0:
            raise ValueError("rounds must be >= 0")
        self.rounds = rounds
        self.tied = tied
        self.embed = nn.Embedding(2, hidden)  # not in start set / in start set
        self.layers = nn.ModuleList(Round(hidden) for _ in range(1 if tied else rounds))
        self.readout = nn.Linear(hidden, 1)

    def forward(self, batch: Batch, rounds: int | None = None) -> torch.Tensor:
        """Return logits of shape [B, N]."""
        if rounds is None:
            rounds = self.rounds
        elif not self.tied and rounds != self.rounds:
            raise ValueError("only a tied model can change its number of rounds")
        h = self.embed(batch.start.long())
        for r in range(rounds):
            layer = self.layers[0] if self.tied else self.layers[r]
            h = layer(h, batch)
        return self.readout(h).squeeze(-1)

    @torch.no_grad()
    def run_to_fixpoint(
        self, batch: Batch, max_rounds: int = 32, tolerance: float = 1e-3
    ) -> tuple[torch.Tensor, int]:
        """Looped model only: repeat the round until predictions stop changing.

        Stops at the first round after which no predicted probability in the
        batch moved by more than `tolerance`, or after `max_rounds`. Returns
        the logits and the number of rounds run.
        """
        if not self.tied:
            raise ValueError("only a looped (tied) model can run to a fixpoint")
        layer = self.layers[0]
        h = self.embed(batch.start.long())
        previous = torch.sigmoid(self.readout(h).squeeze(-1))
        for rounds in range(1, max_rounds + 1):
            h = layer(h, batch)
            logits = self.readout(h).squeeze(-1)
            current = torch.sigmoid(logits)
            if (current - previous).abs().max() <= tolerance:
                return logits, rounds
            previous = current
        return logits, max_rounds


def loss_fn(logits: torch.Tensor, batch: Batch) -> torch.Tensor:
    """Cross-entropy over every attribute: the Bernoulli negative log-likelihood."""
    return nn.functional.binary_cross_entropy_with_logits(logits, batch.label)


@torch.no_grad()
def accuracy(logits: torch.Tensor, batch: Batch) -> float:
    """Share of correct predictions on attributes outside the starting set.

    Attributes in the starting set are in the closure by definition, so
    they are left out of the score.
    """
    scored = batch.start == 0
    correct = (logits > 0) == (batch.label > 0.5)
    return (correct & scored).sum().item() / scored.sum().item()
