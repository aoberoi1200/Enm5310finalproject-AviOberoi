"""How confident is each shallow-trained rule reader beyond its reach?

    python scripts/check_shallow_confidence.py

For every K-round rule reader trained on depth <= K, looks at each test
attribute of depth > K one at a time and records the largest probability any
single copy gives it, and the largest total uncertainty and disagreement of
the five-copy ensemble. The per-depth averages are in
results/ensemble_test.json; this script backs the report's per-attribute
statement. Writes results/shallow_beyond_reach.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fdclosure.dataset import load_jsonl  # noqa: E402
from fdclosure.ensemble import available_seeds, member_probabilities, uncertainty  # noqa: E402
from fdclosure.model import collate  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--runs", type=Path, default=ROOT / "runs")
    p.add_argument("--data", type=Path, default=ROOT / "data" / "test.jsonl")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "shallow_beyond_reach.json")
    args = p.parse_args()

    data = collate(load_jsonl(args.data))
    scored = data.start == 0
    out = {"split": "test", "problems": len(data.start), "rounds": {}}
    print(f"{'K':>2} {'beyond':>7} {'max member p':>13} {'max total':>10} {'max disagr.':>12} {'right':>6}")
    for k in range(1, 8):
        seeds = available_seeds(args.runs, "shallow", k)
        if not seeds:
            continue
        with torch.no_grad():
            members = member_probabilities(args.runs, "shallow", k, data, seeds)
        u = uncertainty(members)
        beyond = (data.depth > k) & scored
        row = {
            "copies": len(seeds),
            "attributes_beyond_reach": int(beyond.sum()),
            "max_member_probability": members[:, beyond].max().item(),
            "mean_probability": members.mean(0)[beyond].mean().item(),
            "max_total_bits": u["total"][beyond].max().item(),
            "max_disagreement_bits": u["disagreement"][beyond].max().item(),
            "ensemble_correct": int((members.mean(0)[beyond] > 0.5).sum()),
        }
        out["rounds"][str(k)] = row
        print(f"{k:>2} {row['attributes_beyond_reach']:>7} {row['max_member_probability']:>13.2e} "
              f"{row['max_total_bits']:>10.2e} {row['max_disagreement_bits']:>12.2e} {row['ensemble_correct']:>6}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
