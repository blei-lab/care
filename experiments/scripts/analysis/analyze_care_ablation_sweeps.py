"""Ablations of the CARE loss terms and regularizers on the validation split (appendix).

Each setting has three CARE sweeps, one per regularizer. A sweep is a full grid over the joint loss
weight, the environment signal loss weight, the regularizer weight, and the learning rate, and each
trial reports the four validation objectives averaged over its seeds. This script reads the W&B
table export of every sweep (``<sweep_dir>/<id>.csv``, ids below) and prints and saves:

- ``selected_configurations``: the configuration validation selects in each setting, i.e. the
  Pareto-rank winner of each sweep and then of the three winners;
- ``base_loss_ablation`` and ``base_loss_contrasts``: both base losses, the joint loss alone, and
  the environment signal loss alone, each tuned over the same six unregularized candidates;
- ``regularizer_ablation`` and ``regularizer_contrasts``: each regularizer at each fixed weight,
  tuned over the remaining hyperparameters, against weight 0 (CARE-Base) of the same sweep;
- ``env_signal_drop``: the selected configurations that use the environment signal loss, against
  the same run without it.

Tables average over settings: accuracy by its arithmetic mean, GMLR by its geometric mean.

    python experiments/scripts/analysis/analyze_care_ablation_sweeps.py <sweep_dir>
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from experiments.studies.tuning_selection import resolve_selection_spec, select_best_trial_rows

# Id of the first export of each setting. Its three sweeps have consecutive ids, in the order of REGULARIZERS.
FIRST_SWEEP_ID = {
    "refusal|gemma-2b-it|L10": 1,
    "refusal|qwen2.5-7b-instruct|L10": 4,
    "refusal|qwen2.5-7b-instruct|L15": 7,
    "subject--verb|gemma-2b-it|L10": 10,
    "subject--verb|gpt-2|L10": 13,
    "subject--verb|gpt-2|L11": 16,
    "subject--verb|ministral-3b|L10": 22,
    "toxigen|gpt-2|L11": 25,
    "toxigen|gpt-2|L9": 28,
    "toxigen|ministral-3b|L10": 31,
}
REGULARIZERS = ["vrex", "irm", "groupdro"]

# The paper's exports name the hyperparameters after an earlier config layout, with one regularizer
# weight column per regularizer.
_OLD_LOSSES = "care.objective_loss_functions."
OLD_COLUMN_NAMES = {
    _OLD_LOSSES + "attribute_specific_class_discrimination.weight": "joint_weight",
    _OLD_LOSSES + "attribute_distinctiveness.weight": "env_signal_weight",
    _OLD_LOSSES + "invariance_penalty.weight": "regularizer_weight",
    _OLD_LOSSES + "irmv1_penalty.weight": "regularizer_weight",
    _OLD_LOSSES + "worst_env_gap_penalty.weight": "regularizer_weight",
    "optimizer.lr": "lr",
}

HYPERPARAMETERS = ["regularizer_weight", "joint_weight", "env_signal_weight", "lr"]
ACCURACY = ["probe_shared_avg_env", "probe_combined_avg_env"]
GMLR = ["log_likelihood_shared_avg_env", "log_likelihood_combined_avg_env"]
METRICS = ACCURACY + GMLR
SELECTION_SPEC = resolve_selection_spec("care")

BASE_LOSS_OBJECTIVES = ["Both losses", "Joint loss only", "Environment signal loss only"]


def load_sweeps(sweep_dir: Path) -> pd.DataFrame:
    """One row per sweep trial: setting, regularizer, hyperparameters, and validation objectives."""
    frames = []
    for setting, first_id in FIRST_SWEEP_ID.items():
        for offset, regularizer in enumerate(REGULARIZERS):
            frame = pd.read_csv(sweep_dir / f"{first_id + offset}.csv", low_memory=False)
            # An export has a column for every hyperparameter logged in the W&B project. Those the
            # sweep does not use are empty, including the weight columns of the other regularizers.
            frame = frame.dropna(axis=1, how="all").rename(columns=OLD_COLUMN_NAMES)
            frame = frame.rename(columns={f"summary/{metric}__mean": metric for metric in METRICS})
            frame = frame[["Name", *HYPERPARAMETERS, *METRICS]]
            frames.append(frame.assign(setting=setting, regularizer=regularizer))
    return pd.concat(frames, ignore_index=True)


def select(trials: pd.DataFrame) -> Dict[str, Any]:
    """The trial chosen by the Pareto-rank rule of the hyperparameter selection."""
    best = select_best_trial_rows(trials, selection_spec=SELECTION_SPEC).best_trial
    return {key: best[key] for key in ["setting", "regularizer", *HYPERPARAMETERS, *METRICS, "Name"]}


def selected_configurations(data: pd.DataFrame) -> pd.DataFrame:
    """Per setting, the winner of each sweep and then the winner among the three."""
    sweep_winners = pd.DataFrame([select(trials) for _, trials in data.groupby(["setting", "regularizer"])])
    return pd.DataFrame([select(winners) for _, winners in sweep_winners.groupby("setting")])


def base_loss_ablation(data: pd.DataFrame) -> pd.DataFrame:
    """Per setting, the best run of three objectives, each tuned over the same six candidates.

    The candidates are the weights {0.3, 0.8} crossed with the three learning rates, with equal
    weights when both losses are active. They come from the unregularized runs of the V-REx sweep.
    """
    base = data[(data["regularizer"] == "vrex") & (data["regularizer_weight"] == 0)]
    joint_on, env_signal_on = base["joint_weight"].isin([0.3, 0.8]), base["env_signal_weight"].isin([0.3, 0.8])
    candidates = {
        "Both losses": joint_on & env_signal_on & (base["joint_weight"] == base["env_signal_weight"]),
        "Joint loss only": joint_on & (base["env_signal_weight"] == 0),
        "Environment signal loss only": (base["joint_weight"] == 0) & env_signal_on,
    }
    rows = []
    for objective in BASE_LOSS_OBJECTIVES:
        for _, trials in base[candidates[objective]].groupby("setting"):
            rows.append({"objective": objective, **select(trials)})
    return pd.DataFrame(rows)


def regularizer_ablation(data: pd.DataFrame) -> pd.DataFrame:
    """Per setting, regularizer, and regularizer weight, the best run among the 27 with a positive joint weight."""
    with_joint_loss = data[data["joint_weight"] > 0]
    groups = with_joint_loss.groupby(["regularizer", "regularizer_weight", "setting"])
    return pd.DataFrame([select(trials) for _, trials in groups])


def env_signal_drop(data: pd.DataFrame, selected: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The selected configurations that use the environment signal loss, and the same runs without it.

    The second table holds, per setting, the run of the same sweep that differs only in having
    environment signal weight 0. Both tables are indexed by setting.
    """
    same = ["setting", "regularizer", "regularizer_weight", "joint_weight", "lr"]
    with_loss = selected[selected["env_signal_weight"] > 0]
    without_loss = data[data["env_signal_weight"] == 0].dropna(subset=METRICS).merge(with_loss[same], on=same)
    without_loss = without_loss.set_index("setting")
    return with_loss.set_index("setting").loc[without_loss.index], without_loss


def summarize(rows: pd.DataFrame, by: List[str]) -> pd.DataFrame:
    """Average runs over settings: arithmetic mean of accuracy, geometric mean of GMLR."""
    logs = rows.assign(**{metric: np.log(rows[metric]) for metric in GMLR})
    summary = logs.groupby(by, sort=False)[METRICS].mean()
    summary[GMLR] = np.exp(summary[GMLR])
    summary.insert(0, "settings", rows.groupby(by, sort=False).size())
    return summary.reset_index()


def contrast(left: pd.DataFrame, right: pd.DataFrame) -> Dict[str, float]:
    """Paired comparison of two tables of runs indexed by setting.

    Accuracy: mean of left minus right, in percentage points. GMLR: geometric mean of left / right.
    ``*_wins`` counts the settings in which left is better (higher accuracy, lower GMLR).
    """
    record: Dict[str, float] = {"settings": len(left)}
    for metric in ACCURACY:
        difference = left[metric] - right[metric]
        record[f"{metric}_difference_pp"] = 100 * difference.mean()
        record[f"{metric}_wins"] = int((difference > 0).sum())
    for metric in GMLR:
        ratio = left[metric] / right[metric]
        record[f"{metric}_ratio"] = float(np.exp(np.log(ratio).mean()))
        record[f"{metric}_wins"] = int((ratio < 1).sum())
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Ablations of the CARE loss terms and regularizers.")
    parser.add_argument("sweep_dir", type=Path, help="Folder with the W&B sweep exports <id>.csv")
    parser.add_argument("--output-dir", type=Path, default=Path("experiment_outputs/ablation_analysis"))
    args = parser.parse_args()

    data = load_sweeps(args.sweep_dir)
    selected = selected_configurations(data)
    base_loss = base_loss_ablation(data)
    regularized = regularizer_ablation(data)

    by_objective = {objective: rows.set_index("setting") for objective, rows in base_loss.groupby("objective")}
    base_loss_contrasts = [
        {"left": left, "right": right, **contrast(by_objective[left], by_objective[right])}
        for left, right in combinations(BASE_LOSS_OBJECTIVES, 2)
    ]
    groups = regularized.groupby(["regularizer", "regularizer_weight"])
    by_weight = {key: rows.set_index("setting") for key, rows in groups}
    regularizer_contrasts = [
        {"regularizer": regularizer, "regularizer_weight": weight, **contrast(rows, by_weight[(regularizer, 0.0)])}
        for (regularizer, weight), rows in by_weight.items()
        if weight > 0
    ]
    with_env_signal, without_env_signal = env_signal_drop(data, selected)
    env_signal_contrast = {"left": "Without", "right": "Selected", **contrast(without_env_signal, with_env_signal)}

    tables = {
        "selected_configurations": selected,
        "base_loss_ablation": summarize(base_loss, ["objective"]),
        "base_loss_contrasts": pd.DataFrame(base_loss_contrasts),
        "regularizer_ablation": summarize(regularized, ["regularizer", "regularizer_weight"]),
        "regularizer_contrasts": pd.DataFrame(regularizer_contrasts),
        "env_signal_drop": pd.DataFrame([env_signal_contrast]),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(args.output_dir / f"{name}.csv", index=False)
        print(f"\n{name}\n{table.to_string(index=False)}")


if __name__ == "__main__":
    main()
