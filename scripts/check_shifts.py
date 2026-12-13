"""Test the trained networks on dependency sets unlike their training data.

Each shift changes one thing about the problems (longer left sides, more or
fewer FDs, more or fewer attributes, or a hand-built shape such as one long
chain) and leaves the rest as in training. Nothing is retrained.

Usage:
    python scripts/check_shifts.py
    python scripts/check_shifts.py --count 1000
    python scripts/check_shifts.py --shifts chain cycle

Writes results/shifts.json.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from fdclosure.armstrong import agree_table  # noqa: E402
from fdclosure.evaluate import find_networks, predict_members, score  # noqa: E402
from fdclosure.shifts import SHIFTS, sample  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--shifts", nargs="+", choices=list(SHIFTS), default=list(SHIFTS))
    p.add_argument("--count", type=int, default=500, help="problems per shift")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--runs", type=Path, default=ROOT / "runs")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "shifts.json")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    networks = find_networks(args.runs)
    if not networks:
        sys.exit("No trained networks found in runs/.")

    results = {"count": args.count, "names": {k: n["name"] for k, n in networks.items()},
               "shifts": {}}
    for shift in args.shifts:
        problems = sample(shift, args.count, args.seed)
        tables = [agree_table(q.fds, q.n_attrs) for q in problems]
        row = {
            "what": SHIFTS[shift][0],
            "deepest": max(q.max_depth for q in problems),
            "mean_fds": sum(len(q.fds) for q in problems) / len(problems),
            "mean_table_rows": sum(len(t) for t in tables) / len(tables),
            "largest_table": max(len(t) for t in tables),
            "scores": {},
        }
        for key, network in networks.items():
            members, data = predict_members(network, args.runs, problems, tables)
            row["scores"][key] = score(members, data)
        results["shifts"][shift] = row
        print(f"  {shift}: done", flush=True)

    print(f"\nAccuracy of each ensemble on {args.count} problems per shift "
          "(worst single copy in brackets).\n")
    width = max(len(s) for s in args.shifts)
    for key, network in networks.items():
        print(network["name"])
        print(f"  {'shift':<{width}} {'deepest':>8} {'table rows':>11} {'all':>7} "
              f"{'derivable':>10} {'not deriv.':>11} {'[worst]':>9}")
        for shift in args.shifts:
            row = results["shifts"][shift]
            s = row["scores"][key]
            def pct(v):
                return "   -  " if v is None else f"{100 * v:5.1f}%"
            print(f"  {shift:<{width}} {row['deepest']:>8} {row['mean_table_rows']:>11.0f} "
                  f"{pct(s['ensemble']):>7} {pct(s['derivable']):>10} {pct(s['not_derivable']):>11} "
                  f"{'[' + pct(s['copy_min']).strip() + ']':>9}")
        print()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
