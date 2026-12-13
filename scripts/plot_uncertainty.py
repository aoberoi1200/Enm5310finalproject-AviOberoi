"""Figures 2 and 3: where the ensembles are uncertain, and whether they are calibrated.

Reads results/ensemble_<split>.json, written by scripts/analyze_ensemble.py.

  figures/uncertainty_by_depth.png   total uncertainty and disagreement at
                                     every attribute depth, for both designs
  figures/reliability.png            predicted probability against how often
                                     the attribute really is derivable

Usage:
    python scripts/plot_uncertainty.py
    python scripts/plot_uncertainty.py --split val
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fdclosure.plots import BLUES, MUTED, TEXT, depth_grid, quiet_colorbar  # noqa: E402

DESIGNS = {
    "mixed": "Trained on every depth",
    "shallow": "Trained on depth ≤ rounds only",
}
MIN_BIN = 30  # fewest predictions a bin needs to be drawn
MEASURES = {
    "total": "Total uncertainty",
    "disagreement": "Disagreement between copies",
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--results", type=Path, default=None)
    p.add_argument("--out", type=Path, default=ROOT / "figures")
    args = p.parse_args()

    source = args.results or ROOT / "results" / f"ensemble_{args.split}.json"
    if not source.exists():
        sys.exit(f"{source} not found. Run: python scripts/analyze_ensemble.py")
    results = json.loads(source.read_text())["designs"]
    designs = [d for d in DESIGNS if d in results]

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    args.out.mkdir(parents=True, exist_ok=True)

    # Figure 2. Every panel shares one colour scale, 0 to 1 bit, so a pale
    # panel means the measure really is near zero there.
    fig, axes = plt.subplots(
        len(MEASURES), len(designs), figsize=(6.4 * len(designs), 4.4 * len(MEASURES)),
        squeeze=False, constrained_layout=True,
    )
    for row, (measure, measure_name) in enumerate(MEASURES.items()):
        for col, design in enumerate(designs):
            runs = {int(k): r["by_depth"] for k, r in results[design].items()}
            image = depth_grid(axes[row][col], runs, measure,
                               title=f"{measure_name}: {DESIGNS[design].lower()}")
    quiet_colorbar(fig, image, axes.ravel().tolist(), "Mean uncertainty (bits)")
    out = args.out / "uncertainty_by_depth.png"
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"Wrote {out}")

    # Figure 3. One colour per number of rounds, light to dark. Marker area
    # follows how many predictions fall in the bin.
    shade = LinearSegmentedColormap.from_list("rounds", ["#9cc4f2", BLUES[1], BLUES[2]])
    fig, axes = plt.subplots(1, len(designs), figsize=(5.2 * len(designs), 4.8),
                             squeeze=False, constrained_layout=True)
    for ax, design in zip(axes[0], designs):
        ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
        ax.text(0.60, 0.66, "calibrated", color=MUTED, fontsize=8, rotation=45,
                ha="center", va="center", rotation_mode="anchor")
        ensembles = sorted(results[design].items(), key=lambda kv: int(kv[0]))
        for i, (k, r) in enumerate(ensembles):
            # Bins holding only a handful of predictions are too noisy to draw.
            bins = [b for b in r["reliability"]["bins"] if b["count"] >= MIN_BIN]
            colour = shade(i / max(1, len(ensembles) - 1))
            # Join only neighbouring bins, so a line never crosses a stretch
            # of probabilities the ensemble did not use.
            for left, right in zip(bins, bins[1:]):
                if abs(left["high"] - right["low"]) < 1e-9:
                    ax.plot([left["predicted"], right["predicted"]],
                            [left["observed"], right["observed"]], color=colour, linewidth=1.4)
            sizes = [18 + 60 * (b["count"] / r["reliability"]["count"]) ** 0.5 for b in bins]
            ax.scatter([b["predicted"] for b in bins], [b["observed"] for b in bins], s=sizes,
                       color=colour, edgecolor="white", linewidth=0.8, zorder=3, label=f"K = {k}")
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.03, 1.03)
        ax.set_aspect("equal")
        ax.set_xlabel("Predicted probability of being derivable", color=MUTED)
        ax.set_ylabel("Fraction that are derivable", color=MUTED)
        ax.set_title(DESIGNS[design], loc="left", fontsize=11, color=TEXT)
        ax.tick_params(colors=MUTED, length=0)
        ax.grid(color="#e6e6e6", linewidth=0.6)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0][-1].legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="lower right",
                       title="Rounds", title_fontsize=8, markerscale=0.7)
    out = args.out / "reliability.png"
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
