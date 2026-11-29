"""Plot ToxiGen probe accuracy on held-out target groups.

Reads the ``aggregated_results.csv`` written by ``experiments/scripts/evaluate_unseen_environments.py``
for the three ToxiGen settings and writes ``figures/toxigen_unseen_probe_accuracy.pdf``. CARE(S) is
the CARE variant that validation selected for each setting. Edit ``EXPERIMENTS`` to point at your own
runs; paths are relative to the repository root.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D


OUTPUT_ROOT = Path("experiment_outputs")
FIGURE_PATH = Path("figures/toxigen_unseen_probe_accuracy.pdf")
FIGURE_SIZE = (268.175 / 72, 140.845 / 72)  # inches

# title, selected CARE variant, its method id, and the study run of each setting
EXPERIMENTS = [
    (
        "GPT-2 L9",
        "CARE-Base",
        "care_invariance",
        "toxigen_target_group_lgbtq_gpt2_l9/distribution_shift/multi_environment_sweep/"
        "run_20260430_190055_friendly_dijkstra",
    ),
    (
        "GPT-2 L11",
        "CARE-GroupDRO",
        "care_groupdro",
        "toxigen_target_group_lgbtq_gpt2_l11/distribution_shift/multi_environment_sweep/"
        "run_20260430_190055_infallible_borg",
    ),
    (
        "Ministral-3-3B L10",
        "CARE-V-REx",
        "care_invariance",
        "toxigen_target_group_lgbtq_ministral_l10/distribution_shift/multi_environment_sweep/"
        "run_20260430_190631_optimistic_mayer",
    ),
]

# label -> method id, in plotting order (CARE(S) is filled in per setting)
METHODS = {
    "DIM": "dim",
    "LR": "simple_lr",
    "IRM": "irm",
    "V-REx": "vrex",
    "GroupDRO": "group_dro",
    "Post-hoc(S)": "posthoc_lr",
    "CARE(S)": None,
}

ENVIRONMENTS = {
    "jewish": "Jewish",
    "latino": "Latino",
    "mental_dis": "Ment.",
    "muslim": "Muslim",
    "native_american": "Native",
}

INK, AXIS_GRAY, BORDER, GRID = "#1A1A1A", "#444444", "#C9C6BB", "#ECEAE7"

COLORS = {
    "DIM": "#3A3835",
    "LR": "#D4775A",
    "IRM": "#3F7A2E",
    "V-REx": "#4F86BF",
    "GroupDRO": "#E8A80C",
    "Post-hoc(S)": "#B0A6E2",
    "CARE(S)": "#3D2E8E",
}

MARKERS = {"DIM": "s", "LR": "^", "IRM": "v", "V-REx": "D", "GroupDRO": "P", "Post-hoc(S)": "o", "CARE(S)": "o"}

# CARE(S) is drawn heavier, with white-edged markers; Post-hoc(S) is dashed.
LINE_STYLES = {label: {"lw": 1.15, "ms": 3.0, "ls": "-"} for label in METHODS}
LINE_STYLES["Post-hoc(S)"]["ls"] = (0, (3.2, 1.6))
LINE_STYLES["CARE(S)"] = {"lw": 1.9, "ms": 3.9, "ls": "-", "mec": "white", "mew": 0.5}


def load_experiment(run: str, care_method_id: str) -> dict[str, pd.DataFrame]:
    """Mean and 95% CI of probe accuracy (in percent) per method label, indexed by held-out group."""
    results = pd.read_csv(OUTPUT_ROOT / run / "unseen_environments" / "aggregated_results.csv")
    values = {}
    for label, method_id in METHODS.items():
        rows = results[results["method_id"] == (method_id or care_method_id)].set_index("unseen_environment")
        values[label] = 100.0 * rows.loc[list(ENVIRONMENTS), ["probe_acc_shared__mean", "probe_acc_shared__ci95"]]
    return values


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": BORDER,
            "xtick.color": AXIS_GRAY,
            "ytick.color": AXIS_GRAY,
            "axes.linewidth": 0.5,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=FIGURE_SIZE, sharey=True)
    fig.subplots_adjust(left=0.105, right=0.99, bottom=0.33, top=0.835, wspace=0.10)
    x_positions = list(range(len(ENVIRONMENTS)))

    for ax, (title, regularizer, care_method_id, run) in zip(axes, EXPERIMENTS):
        values = load_experiment(run, care_method_id)
        for label in METHODS:
            is_care = label == "CARE(S)"
            ax.errorbar(
                x_positions,
                values[label]["probe_acc_shared__mean"],
                yerr=values[label]["probe_acc_shared__ci95"],
                color=COLORS[label],
                marker=MARKERS[label],
                elinewidth=0.75 if is_care else 0.7,
                capsize=1.7 if is_care else 1.6,
                capthick=0.75 if is_care else 0.7,
                alpha=None if is_care else 0.92,
                zorder=6 if is_care else 3,
                **LINE_STYLES[label],
            )
        ax.set_xticks(x_positions)
        ax.set_xticklabels(
            list(ENVIRONMENTS.values()), rotation=30, ha="right", rotation_mode="anchor", fontsize=7.2
        )
        ax.set_xlim(-0.45, len(ENVIRONMENTS) - 0.55)
        ax.set_ylim(40, 95)
        ax.set_yticks([40, 60, 80])
        ax.tick_params(axis="y", labelsize=7.4)
        ax.tick_params(axis="x", length=0, pad=2)
        ax.grid(axis="y", color=GRID, lw=0.45, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", length=2, width=0.5, color=BORDER, pad=1.5)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.text(0.5, 1.155, title, ha="center", va="bottom", fontsize=8.2, fontweight="bold", transform=ax.transAxes)
        ax.text(
            0.5, 1.035, regularizer, ha="center", va="bottom", fontsize=7.8, color=AXIS_GRAY, transform=ax.transAxes
        )
        ax.spines["left"].set_color(AXIS_GRAY)
        ax.spines["bottom"].set_color(AXIS_GRAY)
        ax.tick_params(axis="y", color=AXIS_GRAY)

    axes[0].set_ylabel("Probe accuracy (%)", fontsize=8.2, labelpad=3)
    axes[1].set_xlabel("Held-out target group", fontsize=8.2, labelpad=3)
    handles = [
        Line2D([], [], color=COLORS[label], marker=MARKERS[label], label=label, **{"mew": 0.0, **LINE_STYLES[label]})
        for label in METHODS
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=7,
        frameon=False,
        fontsize=7.0,
        bbox_to_anchor=(0.5, 0.0),
        handlelength=1.0,
        handletextpad=0.28,
        columnspacing=0.5,
        borderaxespad=0.0,
    )

    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PATH)
    print(f"Wrote {FIGURE_PATH}")


if __name__ == "__main__":
    main()
