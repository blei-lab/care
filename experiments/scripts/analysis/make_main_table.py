"""Print the rows of the main results table (method comparison under distribution shift).

Reads the ``raw_results.csv`` of the latest distribution-shift run of each setting (one row per
method, seed, and test distribution) and prints one LaTeX row per setting and test distribution.
Each cell is the mean probe accuracy (%) and the mean GMLR over the seeds. The GMLR of a seed is
the geometric mean, over test examples, of the likelihood ratio after intervention.

The best mean of each metric (highest accuracy, lowest GMLR) is set in ``\\textbf``. It is also
wrapped in ``\\best`` when it is significantly better than every column of the other methods:
one-sided paired t-tests over matched seeds, Holm-corrected, p < 0.05. The two inference modes of
CARE, and of post-hoc LR, belong to the same method and are not tested against each other.

    python experiments/scripts/analysis/make_main_table.py --root experiment_outputs
"""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import fmean
from typing import Dict, List

import pandas as pd
from scipy import stats

# Model and layer, output folder, and the reported CARE variant: the method id whose results are
# shown and its regularizer. The variant is selected on validation
# (experiments/scripts/tuning/select_best_care_variant.py). Where the selected regularizer weight
# is 0 (CARE-Base), the table shows `care_invariance`, which is tuned to that same configuration.
SETTINGS = [
    ("GPT-2 L10", "subject_verb_prompt_type_unbalanced_gpt2_l10", "care_groupdro", "GroupDRO"),
    ("GPT-2 L11", "subject_verb_prompt_type_unbalanced_gpt2_l11", "care_groupdro", "GroupDRO"),
    ("Gemma-2B L10", "subject_verb_prompt_type_unbalanced_gemma2bit_l10", "care_invariance", "Base"),
    ("Ministral-3B L10", "subject_verb_prompt_type_unbalanced_ministral_l10", "care_groupdro", "GroupDRO"),
    ("Gemma-2B L10", "refusal_prompt_type_gemma2bit_l10", "care_invariance", "Base"),
    ("Qwen2.5-7B L10", "refusal_prompt_type_qwen7b_l10", "care_invariance", "V-REx"),
    ("Qwen2.5-7B L15", "refusal_prompt_type_qwen7b_l15", "care_groupdro", "GroupDRO"),
    ("GPT-2 L9", "toxigen_target_group_lgbtq_gpt2_l9", "care_invariance", "Base"),
    ("GPT-2 L11", "toxigen_target_group_lgbtq_gpt2_l11", "care_groupdro", "GroupDRO"),
    ("Ministral-3B L10", "toxigen_target_group_lgbtq_ministral_l10", "care_invariance", "V-REx"),
]

# Displayed column -> (method id, inference mode). "care" stands for the reported CARE variant.
COLUMNS = {
    "DIM": ("dim", "shared"),
    "LR": ("simple_lr", "shared"),
    "IRM": ("irm", "shared"),
    "V-REx": ("vrex", "shared"),
    "GroupDRO": ("group_dro", "shared"),
    "Post-hoc(S)": ("posthoc_lr", "shared"),
    "Post-hoc(C)": ("posthoc_lr", "combined"),
    "CARE(S)": ("care", "shared"),
    "CARE(C)": ("care", "combined"),
}
# Test distributions in table order. ToxiGen mixtures other than the first two are averaged into the last row.
TOXIGEN_TESTS = {"lgbtq@0.65": "LGBTQ@0.65", "base_distribution": "Uniform"}
TESTS = ["$\\rho=0.05$", "$\\rho=0.50$", "$\\rho=0.95$", "LGBTQ@0.65", "Uniform", "Other@0.65 avg."]


def load_test_results(run_dir: Path, care_method_id: str) -> Dict[str, Dict[str, pd.DataFrame]]:
    """Per test distribution and metric, a table with one row per seed and one column per displayed column."""
    raw = pd.read_csv(run_dir / "raw_results.csv")
    raw["method_id"] = raw["method_id"].replace({care_method_id: "care"})
    if "test_correlation" in raw:
        raw["test"] = raw["test_correlation"].map(lambda rho: f"$\\rho={rho:.2f}$")
    else:
        raw["test"] = raw["setting_name"].map(lambda name: TOXIGEN_TESTS.get(name, "Other@0.65 avg."))

    modes = ("shared", "combined")
    accuracy = {mode: f"probe_acc_{mode}" for mode in modes}
    gmlr = {mode: next(c for c in raw.columns if c.endswith(f"_{mode}_overall_ratio")) for mode in modes}

    results: Dict[str, Dict[str, pd.DataFrame]] = {}
    for test, rows in raw.groupby("test"):
        # One value per seed and method; this averages the seven rotated ToxiGen mixtures within a seed.
        per_seed = rows.groupby(["replicate_idx", "method_id"]).mean(numeric_only=True).unstack("method_id")
        results[test] = {
            metric: pd.DataFrame({name: per_seed[column[mode]][method] for name, (method, mode) in COLUMNS.items()})
            for metric, column in (("accuracy", accuracy), ("gmlr", gmlr))
        }
    return results


def significantly_best(per_seed: pd.DataFrame, best: str, *, higher_is_better: bool) -> bool:
    """Whether column ``best`` beats every column of the other methods after Holm correction."""
    others = [name for name in per_seed.columns if COLUMNS[name][0] != COLUMNS[best][0]]
    side = "greater" if higher_is_better else "less"
    p_values = sorted(stats.ttest_rel(per_seed[best], per_seed[name], alternative=side).pvalue for name in others)
    # Holm rejects every hypothesis when the k-th smallest of the m p-values is below 0.05 / (m - k + 1).
    return all(p * (len(p_values) - rank) < 0.05 for rank, p in enumerate(p_values))


def format_gmlr(value: float) -> str:
    return f"{value:.1f}" if value >= 10 else f"{value:.2f}" if value >= 0.1 else f"{value:.3f}"


def table_row(test_results: Dict[str, pd.DataFrame], counts: Dict[str, Dict[str, List[int]]]) -> List[str]:
    """The nine ``accuracy / GMLR`` cells of one row. Adds the row's winners to ``counts``."""
    cells: Dict[str, List[str]] = {name: [] for name in COLUMNS}
    for metric, higher_is_better in (("accuracy", True), ("gmlr", False)):
        per_seed = test_results[metric]
        # fmean sums exactly. The last bit matters for accuracies that fall on a rounding boundary (xx.x5).
        means = per_seed.apply(fmean)
        best = means.idxmax() if higher_is_better else means.idxmin()
        significant = significantly_best(per_seed, best, higher_is_better=higher_is_better)
        winner = counts[metric].setdefault(best, [0, 0])
        winner[0] += 1
        winner[1] += significant
        for name, mean in means.items():
            text = f"{100 * mean:.1f}" if metric == "accuracy" else format_gmlr(mean)
            if name == best:
                text = f"\\best{{\\textbf{{{text}}}}}" if significant else f"\\textbf{{{text}}}"
            cells[name].append(text)
    return [" / ".join(parts) for parts in cells.values()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Print the rows of the main results table.")
    parser.add_argument("--root", type=Path, default=Path("experiment_outputs"), help="Folder of the settings' outputs")
    args = parser.parse_args()

    counts: Dict[str, Dict[str, List[int]]] = {"accuracy": {}, "gmlr": {}}
    print("Model/layer & $R$ & Test & " + " & ".join(COLUMNS) + " \\\\")
    for model_layer, setting, care_method_id, regularizer in SETTINGS:
        run_dir = sorted((args.root / setting / "distribution_shift").glob("*/run_*"))[-1]
        print(f"% {run_dir}")
        results = load_test_results(run_dir, care_method_id)
        for index, test in enumerate(test for test in TESTS if test in results):
            label = f"{model_layer} & {regularizer}" if index == 0 else " & "
            print(f"{label} & {test} & " + " & ".join(table_row(results[test], counts)) + " \\\\")

    # How often each column has the best mean, and how often significantly so.
    for metric, winners in counts.items():
        summary = [f"{name} {best} ({significant} significant)" for name, (best, significant) in winners.items()]
        print(f"% best {metric}: " + ", ".join(summary))


if __name__ == "__main__":
    main()
