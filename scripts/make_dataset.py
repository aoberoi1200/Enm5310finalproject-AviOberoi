"""Build the depth-balanced dataset, plot its depth histogram, and run the
shortcut check.

Usage:
    python scripts/make_dataset.py
    python scripts/make_dataset.py --per-depth 500 --max-depth 6 --seed 1
    python scripts/make_dataset.py --min-fds 8 --max-fds 24     # varying size

Every instance has exactly 20 FDs by default, so depth is the only thing
that separates shallow instances from deep ones.

Writes data/train.jsonl, data/val.jsonl, data/test.jsonl and
figures/depth_histogram.png. Every file holds every depth; the training
cut-off K is applied when loading (fdclosure.dataset.load_jsonl).
"""

import argparse
import random
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fdclosure.dataset import balanced_pool, save_jsonl, split_pool  # noqa: E402
from fdclosure.shortcuts import count_baselines  # noqa: E402

BLUE = "#257de0"
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"


def plot_depths(raw: Counter, pool_depths: Counter, max_depth: int, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [str(d) for d in range(max_depth + 1)] + [f"{max_depth + 1}+"]
    raw_total = sum(raw.values())
    raw_share = [100 * raw[d] / raw_total for d in range(max_depth + 1)]
    raw_share.append(100 * sum(c for d, c in raw.items() if d > max_depth) / raw_total)
    pool_total = sum(pool_depths.values())
    pool_share = [100 * pool_depths[d] / pool_total for d in range(max_depth + 1)] + [0.0]

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    panels = [
        (axes[0], raw_share, "Plain random sampling"),
        (axes[1], pool_share, "After balancing"),
    ]
    for ax, share, title in panels:
        ax.bar(labels, share, color=BLUE, width=0.7)
        ax.set_title(title, loc="left", fontsize=11, color=TEXT)
        ax.set_xlabel("Instance depth (rounds of rule application)", color=MUTED)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    axes[0].set_ylabel("Share of instances (%)", color=MUTED)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--per-depth", type=int, default=2000, help="instances per depth")
    p.add_argument("--max-depth", type=int, default=8, help="deepest depth kept")
    p.add_argument("--n-attrs", type=int, default=16)
    p.add_argument("--min-fds", type=int, default=20, help="fewest FDs per instance")
    p.add_argument("--max-fds", type=int, default=20, help="most FDs per instance")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=ROOT / "data")
    p.add_argument("--figures", type=Path, default=ROOT / "figures")
    args = p.parse_args()

    rng = random.Random(args.seed)
    started = time.time()
    pool, raw = balanced_pool(
        rng,
        per_depth=args.per_depth,
        max_depth=args.max_depth,
        n_attrs=args.n_attrs,
        fds_range=(args.min_fds, args.max_fds),
    )
    print(
        f"Kept {len(pool):,} instances out of {sum(raw.values()):,} sampled "
        f"({time.time() - started:.0f} s)."
    )

    splits = split_pool(rng, pool)
    for name, part in splits.items():
        save_jsonl(args.out / f"{name}.jsonl", part)

    print("\nInstances per depth:")
    print(f"{'depth':>5} {'train':>7} {'val':>6} {'test':>6} {'mean FDs':>9} {'random sampling':>16}")
    raw_total = sum(raw.values())
    for d in range(args.max_depth + 1):
        counts = [sum(i.max_depth == d for i in splits[s]) for s in ("train", "val", "test")]
        at_depth = [i for i in pool if i.max_depth == d]
        mean_fds = sum(len(i.fds) for i in at_depth) / len(at_depth)
        print(
            f"{d:>5} {counts[0]:>7,} {counts[1]:>6,} {counts[2]:>6,} "
            f"{mean_fds:>9.1f} {100 * raw[d] / raw_total:>15.2f}%"
        )

    figure_path = args.figures / "depth_histogram.png"
    plot_depths(raw, Counter(i.max_depth for i in pool), args.max_depth, figure_path)

    print("\nShortcut check (accuracy on test attributes outside the start set):")
    for name, accuracy in count_baselines(splits["train"], splits["test"]).items():
        print(f"  {name:<34} {100 * accuracy:5.1f}%")

    print(f"\nWrote {args.out}/train.jsonl, val.jsonl, test.jsonl and {figure_path}")


if __name__ == "__main__":
    main()
