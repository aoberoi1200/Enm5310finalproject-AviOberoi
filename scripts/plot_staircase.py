"""Figure 1: accuracy at every attribute depth, for every number of rounds.

Reads the runs written by scripts/sweep.py and draws one grid per design.
Each row is a network, each column an attribute depth, and the heavy line
marks where depth exceeds the network's number of rounds.

Usage:
    python scripts/plot_staircase.py
    python scripts/plot_staircase.py --seed 1 --value mean_probability
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fdclosure.plots import depth_grid, quiet_colorbar  # noqa: E402

TITLES = {
    "mixed": "Trained on every depth",
    "shallow": "Trained on depth ≤ rounds only",
}
LABELS = {
    "accuracy": "Accuracy (%)",
    "mean_probability": "Mean predicted probability of being derivable",
}


def load_runs(runs_dir: Path, design: str, seed: int) -> dict[int, dict]:
    """{rounds: scores by depth} for the fixed-round runs of one design."""
    found = {}
    for path in sorted(runs_dir.glob(f"{design}_K*_seed{seed}/metrics.json")):
        record = json.loads(path.read_text())
        if not record["config"]["tied"]:
            found[record["config"]["rounds"]] = record["val_by_depth"]
    return found


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--value", choices=list(LABELS), default="accuracy")
    p.add_argument("--runs", type=Path, default=ROOT / "runs")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    designs = {d: load_runs(args.runs, d, args.seed) for d in ("mixed", "shallow")}
    designs = {d: runs for d, runs in designs.items() if runs}
    if not designs:
        sys.exit(f"No runs found in {args.runs}. Run: python scripts/sweep.py")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scale = 100 if args.value == "accuracy" else 1
    fig, axes = plt.subplots(
        1, len(designs), figsize=(6.4 * len(designs), 4.6), squeeze=False, constrained_layout=True
    )
    for ax, (design, runs) in zip(axes[0], designs.items()):
        image = depth_grid(
            ax, runs, args.value, scale=scale, top=scale,
            digits=0 if args.value == "accuracy" else 2, title=TITLES[design],
        )
    quiet_colorbar(fig, image, axes[0].tolist(), LABELS[args.value])

    out = args.out or ROOT / "figures" / f"staircase_{args.value}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor="white")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
