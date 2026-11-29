"""Select the CARE variant reported for each setting.

Every setting tunes three CARE sweeps, one per regularizer. Each sweep also covers regularizer
weight 0, which is CARE-Base. This script compares the three finalized winners of a setting with
the same Pareto-rank rule that selected them and prints the winner; ties go to the first sweep in
the order below.

    python experiments/scripts/tuning/select_best_care_variant.py experiment_outputs/<setting> ...
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import yaml

from experiments.studies.tuning_selection import resolve_selection_spec, select_best_trial_rows

# Method id of each CARE sweep and the regularizer it tunes.
CARE_REGULARIZERS = {"care_invariance": "V-REx", "care_irm": "IRM", "care_groupdro": "GroupDRO"}
HYPERPARAMETERS = ["regularizer_weight", "joint_weight", "env_signal_weight", "lr"]


def select_best_care_variant(setting_dir: Path) -> Dict[str, Any]:
    """Pareto-rank winner among the finalized best trials of the three CARE sweeps of one setting."""
    winners = []
    for method_id in CARE_REGULARIZERS:
        finalized = (setting_dir / "tuning_finalized" / method_id).glob("*/best_trial.yaml")
        with open(max(finalized, key=lambda path: path.stat().st_mtime), "r", encoding="utf-8") as handle:
            winners.append(yaml.safe_load(handle))

    selection_spec = resolve_selection_spec("care")
    best = select_best_trial_rows(pd.DataFrame(winners), selection_spec=selection_spec).best_trial
    regularized = best["patch"]["regularizer_weight"] > 0
    return {
        "setting": setting_dir.name,
        "method_id": best["method_id"],
        "regularizer": CARE_REGULARIZERS[best["method_id"]] if regularized else "none (CARE-Base)",
        **{key: best["patch"][key] for key in HYPERPARAMETERS},
        **{objective.key: best[objective.key] for objective in selection_spec.objectives},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Select the validation-best CARE variant of each setting.")
    parser.add_argument("settings", nargs="+", type=Path, help="Output folders, e.g. experiment_outputs/<setting>")
    args = parser.parse_args()

    table = pd.DataFrame([select_best_care_variant(setting_dir) for setting_dir in args.settings])
    print(table.to_string(index=False, float_format=lambda value: f"{value:.6g}"))


if __name__ == "__main__":
    main()
