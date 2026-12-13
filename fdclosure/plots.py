"""Shared drawing code for the figures."""

from __future__ import annotations

TEXT = "#191919"
MUTED = "#666666"
BLUES = ["#f2f7fd", "#257de0", "#0b3a75"]


def depth_columns(runs: dict[int, dict]) -> list[str]:
    """Column keys in order: "not derivable", then depths 1, 2, ..."""
    depths = {k for scores in runs.values() for k in scores if k != "not derivable"}
    return ["not derivable"] + sorted(depths, key=int)


def depth_grid(ax, runs: dict[int, dict], value: str, scale: float = 1.0,
               top: float = 1.0, digits: int = 2, title: str = "",
               row_names: dict[int, str] | None = None, no_reach: tuple | list = ()):
    """Draw one grid: a row per number of rounds, a column per attribute depth.

    `runs` maps rounds -> {depth key -> {value name -> number}}. The heavy
    line marks where depth exceeds the number of rounds. `row_names` replaces
    the row labels, and rows listed in `no_reach` get no heavy line. Returns
    the image so the caller can attach a colour bar.
    """
    from matplotlib.colors import LinearSegmentedColormap

    blues = LinearSegmentedColormap.from_list("blues", BLUES)
    rounds = sorted(runs)
    columns = depth_columns(runs)
    grid = [[runs[k].get(c, {}).get(value) for c in columns] for k in rounds]
    shown = [[float("nan") if v is None else v * scale for v in row] for row in grid]
    image = ax.imshow(shown, cmap=blues, vmin=0, vmax=top, aspect="auto")

    for r, row in enumerate(shown):
        for c, v in enumerate(row):
            if v == v:  # not NaN
                ax.text(c, r, f"{v:.{digits}f}", ha="center", va="center", fontsize=8,
                        color="white" if v > 0.55 * top else TEXT)

    for r, k in enumerate(rounds):
        if k in no_reach:
            continue
        if str(k) in columns:
            edge = columns.index(str(k)) + 0.5
            ax.plot([edge, edge], [r - 0.5, r + 0.5], color=TEXT, linewidth=2)
            if r + 1 < len(rounds) and str(rounds[r + 1]) in columns:
                next_edge = columns.index(str(rounds[r + 1])) + 0.5
                ax.plot([edge, next_edge], [r + 0.5, r + 0.5], color=TEXT, linewidth=2)

    ax.set_xticks(range(len(columns)), ["none" if c == "not derivable" else c for c in columns])
    ax.set_yticks(range(len(rounds)), [(row_names or {}).get(k, str(k)) for k in rounds])
    ax.set_xlabel("Attribute depth (none = not derivable)", color=MUTED)
    ax.set_ylabel("Rounds of message passing (K)", color=MUTED)
    if title:
        ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    ax.tick_params(colors=MUTED, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return image


def quiet_colorbar(fig, image, axes, label: str):
    bar = fig.colorbar(image, ax=axes, shrink=0.8, pad=0.02)
    bar.set_label(label, color=MUTED)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=MUTED, length=0)
    return bar
