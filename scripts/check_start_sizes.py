"""Ask the trained networks about starting sets of sizes they never trained on.

Every training problem starts from one or two attributes. This script keeps
the FDs of each test problem and asks about new starting sets of 1, 2, 3, ...
attributes, with exact answers recomputed. Nothing is retrained.

It scores every table-reader ensemble found in runs/ and, for reference, the
rule reader with the most rounds.

Usage:
    python scripts/check_start_sizes.py
    python scripts/check_start_sizes.py --sizes 1 2 4 8 12

Writes results/start_sizes_<split>.json.
"""

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from fdclosure.armstrong import agree_table  # noqa: E402
from fdclosure.dataset import load_jsonl  # noqa: E402
from fdclosure.ensemble import available_seeds, member_probabilities  # noqa: E402
from fdclosure.generate import with_start  # noqa: E402
from fdclosure.model import collate  # noqa: E402
from fdclosure.table_model import collate_tables, load_table_reader, predict_tables  # noqa: E402

TRAINED_SIZES = (1, 2)
KINDS = {"table": "table reader (sum)", "tablemax": "table reader (max)"}
DESIGNS = {"mixed": "every depth", "shallow": "shallow only"}


def score(members: torch.Tensor, data) -> dict:
    """Accuracy over the attributes outside the starting set."""
    scored = data.start == 0
    truth = data.label > 0.5
    per_copy = [((m > 0.5) == truth)[scored].float().mean().item() for m in members]
    ensemble = ((members.mean(dim=0) > 0.5) == truth)[scored].float().mean().item()
    return {"ensemble": ensemble, "copy_mean": sum(per_copy) / len(per_copy),
            "copy_min": min(per_copy), "copy_max": max(per_copy), "copies": len(per_copy)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--sizes", nargs="+", type=int, default=list(range(1, 9)))
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--seed", type=int, default=0, help="seed for drawing the new starting sets")
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--runs", type=Path, default=ROOT / "runs")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    source = args.data / f"{args.split}.jsonl"
    if not source.exists():
        sys.exit(f"{source} not found. Run: python scripts/make_dataset.py")
    problems = load_jsonl(source)
    n_attrs = problems[0].n_attrs
    if max(args.sizes) >= n_attrs or min(args.sizes) < 1:
        sys.exit(f"--sizes must lie between 1 and {n_attrs - 1}")

    # Which networks are there to test?
    readers = {}
    for kind, kind_name in KINDS.items():
        for design, design_name in DESIGNS.items():
            folders = sorted(args.runs.glob(f"{kind}_{design}_seed*/model.pt"))
            if folders:
                models = [load_table_reader(f.parent) for f in folders]
                readers[f"{kind}_{design}"] = (f"{kind_name}, {design_name}", models)
    rule_rounds = max((k for k in range(1, 33) if available_seeds(args.runs, "mixed", k)), default=0)
    if not readers and not rule_rounds:
        sys.exit("No trained networks found in runs/.")

    print(f"{len(problems):,} {args.split} problems, each asked once per starting-set size.")
    print("Building the Armstrong relation for every problem...", flush=True)
    tables = [agree_table(q.fds, n_attrs) for q in problems]

    names = {key: name for key, (name, _) in readers.items()}
    if rule_rounds:
        names["rules"] = f"rule reader, K = {rule_rounds}, every depth"
    rng = random.Random(args.seed)
    results = {"split": args.split, "problems": len(problems), "trained_sizes": list(TRAINED_SIZES),
               "names": names, "sizes": {}}
    for size in args.sizes:
        asked = [with_start(q, rng.sample(range(n_attrs), size)) for q in problems]
        table_data = collate_tables(asked, tables)
        scored = table_data.start == 0
        row = {"derivable_fraction": table_data.label[scored].mean().item(),
               "deepest": int(table_data.depth.max()), "scores": {}}
        for key, (_, models) in readers.items():
            members = torch.stack([predict_tables(m, table_data) for m in models])
            row["scores"][key] = score(members, table_data)
        if rule_rounds:
            rule_data = collate(asked)
            row["scores"]["rules"] = score(
                member_probabilities(args.runs, "mixed", rule_rounds, rule_data), rule_data)
        results["sizes"][str(size)] = row
        print(f"  size {size}: done", flush=True)

    print("\nAccuracy of the ensemble (and of its worst single copy), by starting-set size.")
    print(f"Sizes {TRAINED_SIZES[0]}-{TRAINED_SIZES[-1]} were seen in training; larger ones never were.\n")
    for key, name in names.items():
        print(name)
        print(f"{'size':>6} {'derivable':>10} {'ensemble':>9} {'worst copy':>11}")
        for size in args.sizes:
            row = results["sizes"][str(size)]
            s = row["scores"][key]
            mark = "" if size in TRAINED_SIZES else "  (new)"
            print(f"{size:>6} {100 * row['derivable_fraction']:>9.0f}% {100 * s['ensemble']:>8.1f}% "
                  f"{100 * s['copy_min']:>10.1f}%{mark}")
        print()

    out = args.out or ROOT / "results" / f"start_sizes_{args.split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
