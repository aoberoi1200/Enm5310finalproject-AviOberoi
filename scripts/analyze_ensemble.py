"""Score the ensembles: five copies of each network, differing only in seed.

For every design and number of rounds this loads all the copies found in
runs/, predicts on the held-out test problems, and reports for each
attribute depth:

  accuracy            of the averaged prediction, and its spread across copies
  probability         the averaged prediction itself
  total uncertainty   how unsure the averaged prediction is (bits, 0 to 1)
  disagreement        how much of that comes from the copies differing (bits)
  log loss            of the averaged prediction, and of a single copy

It also asks two yes/no detection questions of each uncertainty measure,
scored by AUROC (0.5 = useless, 1.0 = perfect):

  beyond reach   does it pick out attributes deeper than the network's rounds?
  errors         does it pick out the attributes the ensemble gets wrong?

and measures calibration: when the ensemble says 70%, is it right 70% of
the time?

Usage:
    python scripts/analyze_ensemble.py
    python scripts/analyze_ensemble.py --split val --designs mixed

Writes results/ensemble_<split>.json. Next: python scripts/plot_uncertainty.py
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from fdclosure.dataset import load_jsonl  # noqa: E402
from fdclosure.ensemble import analyze, available_seeds, member_probabilities, show  # noqa: E402
from fdclosure.model import collate  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--designs", nargs="+", choices=["mixed", "shallow"], default=["mixed", "shallow"])
    p.add_argument("--rounds", nargs="+", type=int, default=list(range(1, 9)))
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--runs", type=Path, default=ROOT / "runs")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    source = args.data / f"{args.split}.jsonl"
    if not source.exists():
        sys.exit(f"{source} not found. Run: python scripts/make_dataset.py")
    instances = load_jsonl(source)
    data = collate(instances)
    print(f"{len(instances):,} {args.split} problems")

    results = {"split": args.split, "problems": len(instances), "designs": {}}
    for design in args.designs:
        for rounds in args.rounds:
            seeds = available_seeds(args.runs, design, rounds)
            if len(seeds) < 2:
                print(f"\n{design}, K = {rounds}: found {len(seeds)} copies, need at least 2. Skipping.")
                continue
            members = member_probabilities(args.runs, design, rounds, data, seeds)
            result = analyze(members, data, rounds)
            result["seeds"] = seeds
            results["designs"].setdefault(design, {})[str(rounds)] = result
            show(f"{design}, K = {rounds}", rounds, result)

    if not results["designs"]:
        sys.exit("No ensembles found. Run: python scripts/sweep.py --seeds 0 1 2 3 4")
    out = args.out or ROOT / "results" / f"ensemble_{args.split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {out}. Next: python scripts/plot_uncertainty.py")


if __name__ == "__main__":
    main()
