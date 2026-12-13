"""Score the table-reader ensembles on the test problems.

Reports the same numbers as scripts/analyze_ensemble.py (accuracy, total
uncertainty, disagreement and log loss at every attribute depth), plus the
size of the Armstrong relations the network reads.

Usage:
    python scripts/analyze_table.py
    python scripts/analyze_table.py --split val
    python scripts/analyze_table.py --aggregate sum     # the sum-aggregation variant

Writes results/tablemax_<split>.json (table_<split>.json for sum). Next: python scripts/plot_readers.py
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from fdclosure.dataset import load_jsonl  # noqa: E402
from fdclosure.ensemble import analyze, show  # noqa: E402
from fdclosure.table_model import collate_tables, load_table_reader, predict_tables  # noqa: E402
from fdclosure.train_table import SHALLOW_DEPTH  # noqa: E402

TITLES = {
    "mixed": "table reader, trained on every depth",
    "shallow": f"table reader, trained on depth <= {SHALLOW_DEPTH} only",
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--designs", nargs="+", choices=["mixed", "shallow"], default=["mixed", "shallow"])
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--aggregate", choices=["max", "sum"], default="max",
                   help="which table readers to score")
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
    data = collate_tables(instances)
    print(f"{len(instances):,} {args.split} problems")

    # How big are the tables, next to the 20 FDs they replace?
    rows = data.row_mask.sum(dim=1)
    problem_depth = data.depth.max(dim=1).values
    sizes = {}
    print(f"\nRows in the Armstrong relation (each problem has {len(instances[0].fds)} FDs)")
    print(f"{'problem depth':>14} {'mean':>6} {'smallest':>9} {'largest':>8}")
    for d in range(int(problem_depth.max()) + 1):
        r = rows[problem_depth == d]
        if len(r):
            sizes[str(d)] = {"mean": r.mean().item(), "min": int(r.min()), "max": int(r.max())}
            print(f"{d:>14} {r.mean():>6.1f} {int(r.min()):>9} {int(r.max()):>8}")

    deepest = int(data.depth.max())
    kind = "table" if args.aggregate == "sum" else "tablemax"
    results = {"split": args.split, "aggregate": args.aggregate, "problems": len(instances), "table_rows": sizes, "designs": {}}
    for design in args.designs:
        folders = sorted(args.runs.glob(f"{kind}_{design}_seed*/model.pt"))
        if len(folders) < 2:
            print(f"\n{TITLES[design]}: found {len(folders)} copies, need at least 2. Skipping.")
            continue
        members = torch.stack([predict_tables(load_table_reader(f.parent), data) for f in folders])
        # A table reader has no depth beyond its reach, so nothing counts as "beyond".
        result = analyze(members, data, rounds=deepest)
        result["seeds"] = [int(f.parent.name.rsplit("seed", 1)[1]) for f in folders]
        results["designs"][design] = result
        show(TITLES[design], SHALLOW_DEPTH if design == "shallow" else deepest, result,
             divider="--- deeper than it trained on ---")

    if not results["designs"]:
        sys.exit(f"No table readers found. Run: python scripts/train_table.py --aggregate {args.aggregate}")
    out = args.out or ROOT / "results" / f"{kind}_{args.split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {out}. Next: python scripts/plot_readers.py")


if __name__ == "__main__":
    main()
