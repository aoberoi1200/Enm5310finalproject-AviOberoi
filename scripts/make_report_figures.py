"""Rebuild every figure and table in the report from the files in results/.

    python scripts/make_report_figures.py

Reads results/ensemble_test.json, tablemax_test.json, start_sizes_test.json
and shifts.json, which the analysis scripts write, and draws the depth
distribution of random instances afresh from the generator (seeded). Writes
PNG figures to report/figures/ and LaTeX tables to report/tables/. Needs
matplotlib, not torch.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fdclosure.generate import random_instance  # noqa: E402

TEXT_WIDTH = 6.5  # inches: the report's text width (11 pt article, 1 in margins)
DEPTHS = [str(d) for d in range(1, 9)]
GREY = "#6b6b6b"
DESIGN_COLORS = {"mixed": "#1f5fa8", "shallow": "#d17a00"}  # blue / orange, colour-blind safe
DESIGN_NAMES = {"mixed": "trained on every depth", "shallow": "trained shallow"}


# --------------------------------------------------------------------------- style

def style() -> None:
    """Three text sizes (9 / 8 / 7 pt), open frame, outward ticks, 400 dpi."""
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
        "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.titlelocation": "left", "axes.titleweight": "regular",
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight",
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def load(results: Path) -> dict:
    names = ["ensemble_test", "tablemax_test", "start_sizes_test", "shifts"]
    return {n: json.loads((results / f"{n}.json").read_text()) for n in names}


# --------------------------------------------------------------------------- data

def depth_distribution(samples: int = 20000, seed: int = 0) -> tuple[Counter, int]:
    """Depths of plain random instances, drawn as the dataset generator draws them.

    16 attributes, 20 distinct FDs (a sample with a duplicate FD is dropped,
    as in fdclosure.dataset.balanced_pool), left sides of 1 or 2 attributes,
    starting sets of 1 or 2 attributes.
    """
    rng = random.Random(seed)
    depths: Counter = Counter()
    kept = 0
    while kept < samples:
        inst = random_instance(rng, 16, 20, max_lhs=2, max_start=2)
        if len(inst.fds) != 20:
            continue
        depths[inst.max_depth] += 1
        kept += 1
    return depths, kept


def accuracy_grid(res: dict, design: str) -> np.ndarray:
    """Accuracy (%) of rule readers K = 1..8 and the max table reader, by depth."""
    rows = []
    for k in range(1, 9):
        bd = res["ensemble_test"]["designs"][design][str(k)]["by_depth"]
        rows.append([100 * bd[d]["accuracy"] for d in DEPTHS] + [100 * bd["not derivable"]["accuracy"]])
    bd = res["tablemax_test"]["designs"][design]["by_depth"]
    rows.append([100 * bd[d]["accuracy"] for d in DEPTHS] + [100 * bd["not derivable"]["accuracy"]])
    return np.array(rows)


# --------------------------------------------------------------------------- figures

def fig_depths(res: dict, samples: int = 20000) -> tuple[plt.Figure, dict]:
    counts, n = depth_distribution(samples)
    labels = [str(d) for d in range(9)] + ["9+"]
    share = [100 * counts[d] / n for d in range(9)] + [100 * sum(v for d, v in counts.items() if d >= 9) / n]
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    ax.bar(range(10), share, width=0.7, color=DESIGN_COLORS["mixed"])
    level = 100 / 9
    ax.axhline(level, color=GREY, lw=1, ls=(0, (4, 2)))
    ax.text(9.4, level + 1.2, "after balancing:\n2,000 per depth", ha="right", va="bottom",
            fontsize=8, color=GREY)
    ax.set_xticks(range(10), labels)
    ax.set_xlabel("Depth of instance")
    ax.set_ylabel("Share of random instances (%)")
    ax.set_title("Random instances are mostly shallow")
    ax.set_ylim(0, max(share) * 1.08)
    return fig, {"samples": n, "share": dict(zip(labels, share))}


def fig_accuracy(res: dict) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 3.0), sharey=True,
                             gridspec_kw={"wspace": 0.06})
    xe = np.r_[np.arange(9), 8.3, 9.3]          # depth 1..8, gap, "not derivable"
    ye = np.r_[np.arange(9), 8.3, 9.3]          # K = 1..8, gap, table reader
    xc = np.r_[np.arange(8) + 0.5, 8.8]
    yc = np.r_[np.arange(8) + 0.5, 8.8]
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("white")
    titles = {"mixed": "Trained on every depth:\nrules exact only up to depth $K$",
              "shallow": "Trained shallow (rules: depth $\\leq K$; table: 1):\nrules say ‘no’ past $K$, table still exact"}
    for ax, design in zip(axes, ["mixed", "shallow"]):
        grid = accuracy_grid(res, design)
        full = np.full((10, 10), np.nan)
        full[:8, :8] = grid[:8, :8]
        full[:8, 9] = grid[:8, 8]
        full[9, :8] = grid[8, :8]
        full[9, 9] = grid[8, 8]
        ax.pcolormesh(xe, ye, np.ma.masked_invalid(full), cmap=cmap, vmin=0, vmax=130,
                      edgecolor="white", linewidth=0.6)
        for i, y in enumerate(yc):
            for j, x in enumerate(xc):
                v = grid[i, j]
                text = "100" if v >= 99.995 else f"{v:.1f}" if v >= 99.5 else "0" if v < 0.05 else f"{v:.0f}"
                ax.text(x, y, text, ha="center", va="center", fontsize=7,
                        color="white" if v >= 60 else "black")
        stair = [(1, 0)]
        for k in range(1, 9):
            stair += [(k, k)] + ([(k + 1, k)] if k < 8 else [])
        sx, sy = zip(*stair)
        ax.plot(sx, sy, color="black", lw=1.4, solid_joinstyle="miter")
        ax.set_xticks(xc, DEPTHS + ["not\nderivable"])
        ax.set_xlim(0, 9.3)
        ax.set_ylim(9.3, 0)
        ax.set_xlabel("Depth of attribute")
        ax.set_title(titles[design])
        ax.tick_params(length=0)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
    axes[0].set_yticks(yc, [f"$K = {k}$" for k in range(1, 9)] + ["Table"])
    axes[0].set_ylabel("Network (rounds)")
    fig.legend([Line2D([], [], color="black", lw=1.4)],
               ["edge of reach: depth $\\leq K$ to the left"],
               loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=1, fontsize=8)
    return fig


def fig_uncertainty(res: dict) -> plt.Figure:
    E = res["ensemble_test"]["designs"]
    ks = range(1, 8)
    colors = plt.get_cmap("Blues")(np.linspace(0.35, 0.95, len(ks)))
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 2.4), sharey=True,
                             gridspec_kw={"wspace": 0.08})
    x = np.arange(1, 9)
    panels = [("mixed", "total", "Trained on every depth:\ntotal rises past reach"),
              ("mixed", "disagreement", "Trained on every depth:\ncopies barely disagree"),
              ("shallow", "total", "Trained shallow:\ncertain, even when wrong")]
    for ax, (design, key, title) in zip(axes, panels):
        for k, c in zip(ks, colors):
            bd = E[design][str(k)]["by_depth"]
            ax.plot(x, [bd[d][key] for d in DEPTHS], color=c, lw=1.2, marker="o", ms=3)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xlabel("Depth of attribute")
        ax.margins(x=0.04)
    axes[0].set_ylabel("Mean uncertainty (bits)")
    axes[0].set_ylim(-0.03, 1.03)
    handles = [Line2D([], [], color=c, lw=1.2, marker="o", ms=3) for c in colors]
    axes[2].legend(handles, [f"$K = {k}$" for k in ks], ncol=2, loc="upper left",
                   handlelength=1.4, columnspacing=1.0)
    return fig


def fig_calibration(res: dict, k: int = 3) -> plt.Figure:
    E = res["ensemble_test"]["designs"]
    fig, axes = plt.subplots(1, 2, figsize=(5.9, 2.5), gridspec_kw={"wspace": 0.35})
    ax = axes[0]
    ax.plot([0, 1], [0, 1], color=GREY, lw=0.8, ls=(0, (4, 2)))
    for design, color in DESIGN_COLORS.items():
        bins = E[design][str(k)]["reliability"]["bins"]
        ax.plot([b["predicted"] for b in bins], [b["observed"] for b in bins],
                color=color, ls="none", marker="o", ms=4)
    ax.set_xlabel("Predicted probability (bin mean)")
    ax.set_ylabel("Share derivable")
    ax.set_title(f"$K = {k}$: shallow training is overconfident")
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.04, 1.04)
    ax.text(-0.02, E["shallow"][str(k)]["reliability"]["bins"][0]["observed"] + 0.06, "shallow",
            color=DESIGN_COLORS["shallow"], fontsize=8, va="bottom")
    ax.text(0.42, 0.62, "every depth", color=DESIGN_COLORS["mixed"], fontsize=8, ha="right", va="center")
    ax = axes[1]
    ks = np.arange(1, 8)
    for design, color in DESIGN_COLORS.items():
        ece = [E[design][str(kk)]["reliability"]["calibration_error"] for kk in ks]
        ax.plot(ks, ece, color=color, lw=1.2, marker="o", ms=3.5)
        ax.text(ks[-1] + 0.25, ece[-1], {"mixed": "every depth", "shallow": "shallow"}[design],
                color=color, fontsize=8, va="center")
    ax.set_yscale("log")
    ax.set_yticks([0.001, 0.01, 0.1], ["0.001", "0.01", "0.1"])
    ax.set_xticks(ks)
    ax.set_xlim(0.7, 7.3)
    ax.set_ylim(6e-4, 0.6)
    ax.set_xlabel("Rounds $K$")
    ax.set_ylabel("Calibration error")
    ax.set_title("Calibration error by number of rounds")
    return fig


# --------------------------------------------------------------------------- tables

def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def two_figures(x: float) -> str:
    """x to two significant figures, written out (0.00017, 0.070)."""
    if x <= 0:
        return "0"
    return f"{x:.{max(0, 1 - math.floor(math.log10(x)))}f}"


def table_ensemble(res: dict) -> str:
    E = res["ensemble_test"]["designs"]["mixed"]
    lines = [r"\begin{tabular}{rcccccccc}", r"\toprule",
             r" & \multicolumn{2}{c}{Accuracy (\%)} & \multicolumn{2}{c}{One step past reach (bits)}"
             r" & \multicolumn{2}{c}{AUROC, errors} & \multicolumn{2}{c}{AUROC, beyond reach} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
             r"$K$ & not deriv. & depth $K{+}1$ & total & disagr. & total & disagr. & total & disagr. \\",
             r"\midrule"]
    for k in range(1, 8):
        d = E[str(k)]
        bd = d["by_depth"]
        nxt = bd[str(k + 1)]
        t, g = d["detect"]["total"], d["detect"]["disagreement"]
        lines.append(f"{k} & {pct(bd['not derivable']['accuracy'])} & {pct(nxt['accuracy'])} & "
                     f"{nxt['total']:.2f} & {two_figures(nxt['disagreement'])} & "
                     f"{t['errors']:.2f} & {g['errors']:.2f} & {t['beyond_reach']:.2f} & {g['beyond_reach']:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def table_start_sizes(res: dict) -> str:
    st = res["start_sizes_test"]
    cols = [("rules", r"Rules, $K{=}8$"), ("table_mixed", "Sum, all"), ("table_shallow", "Sum, d1"),
            ("tablemax_mixed", "Max, all"), ("tablemax_shallow", "Max, d1")]
    lines = [r"\begin{tabular}{rr" + "r" * len(cols) + "}", r"\toprule",
             r"Size & Derivable & " + " & ".join(c for _, c in cols) + r" \\", r"\midrule"]
    for s in sorted(st["sizes"], key=int):
        v = st["sizes"][s]
        cells = []
        for key, _ in cols:
            sc = v["scores"][key]
            c = pct(sc["ensemble"])
            if sc["copy_min"] < sc["ensemble"] - 0.0005:
                c += r" {\scriptsize(" + pct(sc["copy_min"]) + ")}"
            cells.append(c)
        lines.append(f"{s} & {v['derivable_fraction']:.2f} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


SHIFT_LABELS = {"as trained": "As trained", "left sides 3-4": "Left sides of 3--4",
                "left sides 1-4": "Left sides of 1--4", "10 FDs": "10 FDs", "40 FDs": "40 FDs",
                "12 attributes": "12 attributes, 15 FDs", "20 attributes": "20 attributes, 25 FDs",
                "chain": "One chain", "cycle": "One ring", "key": "One key",
                "merge": "Two chains merged"}


def table_shifts(res: dict) -> str:
    S = res["shifts"]["shifts"]
    models = [("rules", "Rules, $K{=}8$"), ("looped_shallow_K3", "Looped"),
              ("table_mixed", "Sum, all"), ("table_shallow", "Sum, d1"),
              ("tablemax_mixed", "Max, all"), ("tablemax_shallow", "Max, d1")]
    lines = [r"\begin{tabular}{lrrr" + "r" * len(models) + "}", r"\toprule",
             r"Test set & Deepest & FDs & Rows & " + " & ".join(m for _, m in models) + r" \\", r"\midrule"]
    for name, v in S.items():
        cells = [pct(v["scores"][key]["ensemble"]) for key, _ in models]
        lines.append(f"{SHIFT_LABELS.get(name, name)} & {v['deepest']} & {v['mean_fds']:.0f} & "
                     f"{v['mean_table_rows']:.0f} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- main

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--figures", type=Path, default=ROOT / "report" / "figures")
    p.add_argument("--tables", type=Path, default=ROOT / "report" / "tables")
    args = p.parse_args()
    style()
    res = load(args.results)
    args.figures.mkdir(parents=True, exist_ok=True)
    args.tables.mkdir(parents=True, exist_ok=True)
    fig, info = fig_depths(res)
    figures = {"depth_histogram": fig, "accuracy_by_depth": fig_accuracy(res),
               "uncertainty_by_depth": fig_uncertainty(res), "calibration": fig_calibration(res)}
    for name, fig in figures.items():
        fig.savefig(args.figures / f"{name}.png")
        plt.close(fig)
    for name, make in [("ensemble_mixed", table_ensemble), ("start_sizes", table_start_sizes),
                       ("shifts", table_shifts)]:
        (args.tables / f"{name}.tex").write_text(make(res))
    print(f"wrote {len(figures)} figures to {args.figures} and 3 tables to {args.tables}")
    print(f"depth distribution from {info['samples']} random instances")


if __name__ == "__main__":
    main()
