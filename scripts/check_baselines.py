"""Count baselines on the test set, next to each ensemble's overall accuracy.

    python scripts/check_baselines.py

The count baselines predict each label from surface counts alone, using a
lookup fitted on the training set. Overall accuracy is the share of scored
test attributes an ensemble gets right, read from the saved results.
Writes results/count_baselines.json. Needs no trained networks.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fdclosure.dataset import load_jsonl  #noqa: E402
from fdclosure.shortcuts import count_baselines  #noqa: E402


def overall(entry: dict) -> float:
    """Share of scored attributes an ensemble classifies correctly."""
    scored = sum(b["count"] for b in entry["reliability"]["bins"])
    return 1 - entry["attributes_wrong"] / scored


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--results", type=Path, default=ROOT / "results")
    args = p.parse_args()

    train = load_jsonl(args.data / "train.jsonl")
    test = load_jsonl(args.data / "test.jsonl")
    out = {"split": "test", "baselines": count_baselines(train, test), "ensembles": {}}
    print("Count baselines, test accuracy")
    for name, accuracy in out["baselines"].items():
        print(f"  {name:<34} {100 * accuracy:5.1f}%")
    best = max(out["baselines"].values())

    rules = json.loads((args.results / "ensemble_test.json").read_text())["designs"]
    for design in ("mixed", "shallow"):
        for k, entry in rules[design].items():
            out["ensembles"][f"rules {design} K={k}"] = overall(entry)
    tables = json.loads((args.results / "tablemax_test.json").read_text())["designs"]
    for design in ("mixed", "shallow"):
        out["ensembles"][f"max table {design}"] = overall(tables[design])

    print("Ensembles, overall test accuracy")
    for name, accuracy in out["ensembles"].items():
        note = "  below the best count baseline" if accuracy < best else ""
        print(f"  {name:<34} {100 * accuracy:5.1f}%{note}")
    (args.results / "count_baselines.json").write_text(json.dumps(out, indent=1))
    print(f"wrote {args.results / 'count_baselines.json'}")


if __name__ == "__main__":
    main()
