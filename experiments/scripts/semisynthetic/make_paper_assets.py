"""Make the figure and the table of the semi-synthetic swap-cost study from the results of ``study.py``.

    synthetic_swap_cost_main.pdf   swap cost of the multi-direction methods in each regime (figure)
    accuracy_table.csv             reversed-test probe accuracy (%) of every method in each regime (table)
    swap_cost_table.csv            the swap costs shown in the figure

Every statistic is first averaged over activation dimensions within a seed. The tables report the
mean over seeds with a 95% confidence interval (the mean plus or minus 1.96 standard errors).

    python experiments/scripts/semisynthetic/make_paper_assets.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")  # write files only; interactive backends can change the page size of the figure
import matplotlib.pyplot as plt
import pandas as pd

REGIME_LABELS = {
    "shared_only": "Shared-only",
    "mixed": "Mixed",
    "hard_mixed": "Hard mixed",
    "environment_specific": "Environment-specific",
}
TABLE_METHODS = ("DIM", "LR", "IRM", "V-REx", "GroupDRO", "Post-hoc LR", "CARE-V-REx", "CARE-IRM", "CARE-GroupDRO")

# Figure: method, legend label, color, marker, line style, line width.
FIGURE_METHODS = (
    ("CARE-V-REx", "CARE-V-REx", "#4F86BF", "D", "-", 1.8),
    ("CARE-IRM", "CARE-IRM", "#3F7A2E", "v", "-", 1.8),
    ("CARE-GroupDRO", "CARE-GroupDRO", "#E8A80C", "P", "-", 1.8),
    ("Post-hoc LR", "Post-hoc LR(C)", "#B0A6E2", "o", (0, (3.2, 1.6)), 1.5),
)
FIGURE_TICK_LABELS = ("Shared", "Mixed", "Hard\nmixed", "Env-spec.")


def summarize(results: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Mean and 95% confidence interval of ``metric`` over seeds, for every (method, regime)."""
    per_seed = results.groupby(["method", "regime", "seed"])[metric].mean()  # average over dimensions
    stats = per_seed.groupby(["method", "regime"]).agg(["mean", "sem"])
    margin = 1.96 * stats["sem"]
    return pd.DataFrame({"mean": stats["mean"], "low": stats["mean"] - margin, "high": stats["mean"] + margin})


def format_table(summary: pd.DataFrame, methods: Sequence[str], *, scale: float, decimals: int) -> pd.DataFrame:
    """Table of "mean [low, high]" cells with one row per method and one column per regime."""
    cells = (scale * summary).apply(
        lambda row: f"{row['mean']:.{decimals}f} [{row['low']:.{decimals}f}, {row['high']:.{decimals}f}]", axis=1
    )
    table = cells.unstack("regime").loc[list(methods), list(REGIME_LABELS)]
    return table.rename(columns=REGIME_LABELS).rename_axis(index="Method", columns=None)


def plot_swap_cost(swap_cost: pd.DataFrame, path: Path) -> None:
    """Line plot of the mean swap cost of each multi-direction method across the four regimes."""
    ink, axis_gray, light_gray = "#1A1A1A", "#444444", "#C9C6BB"
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "text.color": ink,
            "axes.labelcolor": ink,
            "axes.linewidth": 0.5,
            "xtick.color": axis_gray,
            "ytick.color": axis_gray,
        }
    )
    fig, ax = plt.subplots(figsize=(183.6 / 72, 134.0 / 72))
    fig.subplots_adjust(left=0.19, right=0.96, bottom=0.38, top=0.974)

    x = range(len(REGIME_LABELS))
    lines = {}
    for method, label, color, marker, linestyle, linewidth in reversed(FIGURE_METHODS):
        y = [swap_cost.loc[(method, regime), "mean"] for regime in REGIME_LABELS]
        (lines[label],) = ax.plot(
            x, y, color=color, lw=linewidth, ls=linestyle, marker=marker, ms=4.2, mec="white", mew=0.45, zorder=5
        )
    ax.axhline(0, color="#666666", lw=0.5, ls=(0, (1, 1.6)), zorder=1)

    ax.set_xticks(x)
    ax.set_xticklabels(FIGURE_TICK_LABELS, fontsize=8.6, linespacing=0.9)
    ax.set_xlim(-0.35, len(REGIME_LABELS) - 0.65)
    ax.set_ylim(-0.1, 1.02)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_yticklabels(["0", "0.5", "1"], fontsize=8.6)
    ax.set_ylabel("Swap cost", fontsize=9.4, labelpad=3)
    ax.grid(axis="y", color="#ECEAE7", lw=0.45, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=2, width=0.5, pad=1.5, color=light_gray)
    ax.tick_params(axis="y", length=2, width=0.5, pad=1.5, color=axis_gray)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(axis_gray)

    labels = [label for _, label, *_ in FIGURE_METHODS]
    fig.legend(
        [lines[label] for label in labels],
        labels,
        loc="lower center",
        bbox_to_anchor=(0.555, 0.015),
        ncol=2,
        frameon=False,
        fontsize=8.6,
        handlelength=1.3,
        handletextpad=0.3,
        columnspacing=1.2,
        labelspacing=0.55,
        borderaxespad=0.0,
    )
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Make the figure and table of the semi-synthetic study.")
    parser.add_argument("--results", default="experiment_outputs/semisynthetic/results.csv")
    parser.add_argument("--output-dir", default="experiment_outputs/semisynthetic")
    args = parser.parse_args()
    results = pd.read_csv(args.results)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    multi_direction = [method for method, *_ in FIGURE_METHODS]
    accuracy = format_table(summarize(results, "accuracy"), TABLE_METHODS, scale=100, decimals=1)
    accuracy = accuracy.rename(index={method: f"{method}(C)" for method in multi_direction})
    accuracy.to_csv(output_dir / "accuracy_table.csv")

    swap_cost = summarize(results, "swap_cost")
    format_table(swap_cost, multi_direction, scale=1, decimals=3).to_csv(output_dir / "swap_cost_table.csv")
    plot_swap_cost(swap_cost, output_dir / "synthetic_swap_cost_main.pdf")

    print(accuracy.to_string())
    print(f"Figure and tables saved to: {output_dir}")


if __name__ == "__main__":
    main()
