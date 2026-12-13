"""Find the trained networks in runs/ and score them on any set of problems."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch

from fdclosure.armstrong import agree_table
from fdclosure.ensemble import available_seeds, member_probabilities
from fdclosure.generate import Instance
from fdclosure.model import collate
from fdclosure.table_model import collate_tables, load_table_reader, predict_tables

TABLE_KINDS = {"tablemax": "table reader (max)", "table": "table reader (sum)"}
DESIGNS = {"mixed": "every depth", "shallow": "shallow only"}


def find_networks(runs: str | Path) -> dict[str, dict]:
    """Every ensemble worth testing, keyed by a short name.

    Table readers of both kinds and both designs, the rule reader with the
    most rounds (trained on every depth), and any looped rule readers.
    """
    runs = Path(runs)
    found: dict[str, dict] = {}
    for kind, kind_name in TABLE_KINDS.items():
        for design, design_name in DESIGNS.items():
            folders = sorted(runs.glob(f"{kind}_{design}_seed*/model.pt"))
            if folders:
                found[f"{kind}_{design}"] = {
                    "name": f"{kind_name}, {design_name}", "reader": "table",
                    "models": [load_table_reader(f.parent) for f in folders],
                }
    deepest = max((k for k in range(1, 33) if available_seeds(runs, "mixed", k)), default=0)
    if deepest:
        found["rules"] = {"name": f"rule reader, K = {deepest}, every depth", "reader": "rules",
                          "design": "mixed", "rounds": deepest, "tied": False}
    for k in range(1, 33):
        for design in DESIGNS:
            if available_seeds(runs, design, k, tied=True):
                found[f"looped_{design}_K{k}"] = {
                    "name": f"looped rule reader, trained to depth {k}" if design == "shallow"
                    else f"looped rule reader, K = {k}, every depth",
                    "reader": "rules", "design": design, "rounds": k, "tied": True}
    return found


def predict_members(network: dict, runs: str | Path, instances: Sequence[Instance],
                    tables=None) -> tuple[torch.Tensor, object]:
    """Each copy's predictions [copies, problems, attributes], and the batch."""
    if network["reader"] == "table":
        if tables is None:
            tables = [agree_table(i.fds, i.n_attrs) for i in instances]
        data = collate_tables(instances, tables)
        return torch.stack([predict_tables(m, data) for m in network["models"]]), data
    data = collate(instances)
    members = member_probabilities(runs, network["design"], network["rounds"], data,
                                   tied=network["tied"])
    return members, data


def score(members: torch.Tensor, data) -> dict:
    """Accuracy over the attributes outside the starting set.

    Reported for the averaged prediction and for the worst single copy, and
    separately for attributes that are and are not derivable.
    """
    scored = data.start == 0
    truth = data.label > 0.5
    right = (members.mean(dim=0) > 0.5) == truth
    per_copy = [((m > 0.5) == truth)[scored].float().mean().item() for m in members]

    def rate(mask):
        return right[mask].float().mean().item() if mask.any() else None

    return {
        "ensemble": rate(scored),
        "derivable": rate(scored & truth),
        "not_derivable": rate(scored & ~truth),
        "copy_mean": sum(per_copy) / len(per_copy),
        "copy_min": min(per_copy),
        "copy_max": max(per_copy),
        "copies": len(per_copy),
    }
