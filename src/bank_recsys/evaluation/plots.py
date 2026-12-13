"""The two result figures. Static images, one series each, values labelled directly."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = "#257de0"
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"


def _axes(n_rows: int, title: str, xlabel: str):
    fig, ax = plt.subplots(figsize=(8.5, 1.3 + 0.62 * n_rows), dpi=160)
    ax.set_title(title, loc="left", fontsize=11, color=TEXT, pad=12)
    ax.set_xlabel(xlabel, fontsize=9, color=MUTED)
    ax.tick_params(axis="x", colors=MUTED, labelsize=8, length=0)
    ax.tick_params(axis="y", colors=TEXT, labelsize=9, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.axvline(0, color=MUTED, linewidth=1)
    return fig, ax


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def interval_text(mean: float, low: float, high: float) -> str:
    return f"{mean:+.4f}  [{low:+.4f}, {high:+.4f}]"


def forest_plot(rows: list[dict], path: Path, title: str, xlabel: str) -> None:
    """One point and 95% interval per comparison. rows: label, mean, low, high."""
    fig, ax = _axes(len(rows), title, xlabel)
    positions = list(range(len(rows)))[::-1]
    for y, row in zip(positions, rows, strict=True):
        ax.plot([row["low"], row["high"]], [y, y], color=SERIES, linewidth=2)
        ax.plot(row["mean"], y, "o", color=SERIES, markersize=8, mec="white", mew=2)
        ax.annotate(
            interval_text(row["mean"], row["low"], row["high"]),
            (row["mean"], y),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color=TEXT,
        )
    ax.set_yticks(positions, [row["label"] for row in rows])
    ax.set_ylim(-0.6, len(rows) - 0.3)
    ax.margins(x=0.18)
    _save(fig, path)


def interval_bar_chart(rows: list[dict], path: Path, title: str, xlabel: str) -> None:
    """One bar per row with its 95% interval as a whisker. rows: label, mean, low, high."""
    fig, ax = _axes(len(rows), title, xlabel)
    positions = list(range(len(rows)))[::-1]
    for y, row in zip(positions, rows, strict=True):
        ax.barh(y, row["mean"], height=0.5, color=SERIES)
        ax.plot([row["low"], row["high"]], [y, y], color=TEXT, linewidth=1.5)
        ax.annotate(
            interval_text(row["mean"], row["low"], row["high"]),
            (max(row["high"], 0), y),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=TEXT,
        )
    ax.set_yticks(positions, [row["label"] for row in rows])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(right=max(row["high"] for row in rows) * 1.6)  # room for the value labels
    _save(fig, path)
