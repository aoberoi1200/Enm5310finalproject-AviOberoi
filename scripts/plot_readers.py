"""Figure 4: reading rules against reading a table.

One grid per design. The upper rows are the rule readers with K = 1 to 8
rounds; the bottom row is the table reader, which has one round. Each cell
is the accuracy of the five-copy ensemble at one attribute depth.

Reads results/ensemble_<split>.json (scripts/analyze_ensemble.py) and
results/tablemax_<split>.json (scripts/analyze_table.py).

Usage:
    python scripts/plot_readers.py
    python scripts/plot_readers.py --value total
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fdclosure.plots import MUTED, TEXT, depth_grid, quiet_colorbar  # noqa: E402

TITLES = {
    "mixed": "Trained on every depth",
    "shallow": "Trained on shallow problems only",
}
VALUES = {
    "accuracy": ("Accuracy (%)", 100, 0),
    "total": ("Mean total uncertainty (bits)", 1, 2),
    "disagreement": ("Mean disagreement between copies (bits)", 1, 2),
}
TABLE = 10_000  # row key for the table reader; sorts below every K


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--value", choices=list(VALUES), default="accuracy")
    p.add_argument("--aggregate", choices=["max", "sum"], default="max",
                   help="which table readers to draw")
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    rules_file = args.results / f"ensemble_{args.split}.json"
    kind = "table" if args.aggregate == "sum" else "tablemax"
    table_file = args.results / f"{kind}_{args.split}.json"
    if not rules_file.exists():
        sys.exit(f"{rules_file} not found. Run: python scripts/analyze_ensemble.py")
    if not table_file.exists():
        sys.exit(f"{table_file} not found. Run: python scripts/analyze_table.py --aggregate {args.aggregate}")
    rules = json.loads(rules_file.read_text())["designs"]
    table = json.loads(table_file.read_text())["designs"]
    designs = [d for d in TITLES if d in rules and d in table]
    if not designs:
        sys.exit("The two result files share no design. Train and analyze both readers first.")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    label, scale, digits = VALUES[args.value]
    fig, axes = plt.subplots(1, len(designs), figsize=(6.6 * len(designs), 5.0),
                             squeeze=False, constrained_layout=True)
    for ax, design in zip(axes[0], designs):
        rows = {int(k): r["by_depth"] for k, r in rules[design].items()}
        rows[TABLE] = table[design]["by_depth"]
        names = {k: f"Rules, K = {k}" for k in rows}
        names[TABLE] = "Table, 1 round"
        image = depth_grid(ax, rows, args.value, scale=scale, top=scale, digits=digits,
                           title=TITLES[design], row_names=names, no_reach=[TABLE])
        ax.set_ylabel("")
        # Set the table reader apart from the rule readers above it.
        ax.axhline(len(rows) - 1.5, color="white", linewidth=5)
    quiet_colorbar(fig, image, axes[0].tolist(), label)

    out = args.out or ROOT / "figures" / f"readers_{args.value}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor="white")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
