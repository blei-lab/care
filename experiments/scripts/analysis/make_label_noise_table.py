"""Print the rows of the label-noise table (appendix "Sensitivity to Environment-Label Noise").

Reads the ``aggregated_results.csv`` of each run of the label-noise study (``experiments/scripts/run_study.py``)
(one run per setting) and prints one LaTeX row per noise level kappa. The cells are the mean and 95%
confidence interval over seeds of the probe accuracy of CARE(S) and CARE(C) in percent, of the absolute
cosine similarity of the shared direction and of the residuals to the clean fit of the same seed, and
of the GMLR of CARE(S) and CARE(C).

    python experiments/scripts/analysis/make_label_noise_table.py \\
        experiment_outputs/subject_verb_prompt_type_unbalanced_ministral_l10/distribution_shift/label_noise/run_* \\
        experiment_outputs/subject_verb_prompt_type_unbalanced_gpt2_l10/distribution_shift/label_noise/run_*
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ACCURACY = ["probe_acc_shared", "probe_acc_combined"]
COSINE = ["direction_cosine_shared_abs", "direction_cosine_attribute_mean_abs"]
GMLR = ["llr_strength_0_shared_overall_ratio", "llr_strength_0_combined_overall_ratio"]


def table_rows(run_dir: Path) -> list[str]:
    results = pd.read_csv(run_dir / "aggregated_results.csv")
    results = results[results["method_id"].str.startswith("care")].sort_values("kappa")
    # The paper prints GMLR with three decimals where it is below 1 (Ministral) and two otherwise (GPT-2).
    gmlr_decimals = 3 if results[[f"{column}__mean" for column in GMLR]].max().max() < 1 else 2
    formats = [(column, 100, 1) for column in ACCURACY]
    formats += [(column, 1, 3) for column in COSINE]
    formats += [(column, 1, gmlr_decimals) for column in GMLR]

    rows = []
    for _, row in results.iterrows():
        kappa = "0" if row["kappa"] == 0 else f"{row['kappa']:.2f}".lstrip("0")
        cells = [
            f"${scale * row[f'{column}__mean']:.{decimals}f}\\pm{scale * row[f'{column}__ci95']:.{decimals}f}$"
            for column, scale, decimals in formats
        ]
        rows.append(" & ".join([kappa, *cells]) + " \\\\")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Print the LaTeX rows of the label-noise table.")
    parser.add_argument("run_dirs", nargs="+", type=Path, help="Output directories of label-noise runs")
    args = parser.parse_args()
    for run_dir in args.run_dirs:
        print(f"% {run_dir}")
        print("\n".join(table_rows(run_dir)))


if __name__ == "__main__":
    main()
