"""Pareto-rank selection of one hyperparameter configuration from a table of tuning trials.

Every method is tuned on validation probe accuracy (maximized) and validation GMLR (minimized),
each averaged over environments. Methods with a shared direction and environment-specific residuals
(CARE, post-hoc LR) are selected on both metrics for both inference modes, shared and combined.

The rule: drop trials with a missing objective, keep the trials no other trial dominates, rank
them on each objective (rank 1 is best, ties share the smaller rank), and take the trial with the
smallest sum of ranks. Ties are broken by the worst single rank, then by the objective values.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ObjectiveSpec:
    """One objective: a column of the trial table and whether to ``maximize`` or ``minimize`` it."""

    key: str
    goal: str


@dataclass(frozen=True)
class SelectionSpec:
    """The objectives a method is selected on, and the name of this set of objectives."""

    preset: str
    objectives: List[ObjectiveSpec]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @property
    def resolved_wandb_proxy_key(self) -> str:
        """The objective reported to W&B as the metric of a sweep (the first one)."""
        return self.objectives[0].key

    @property
    def resolved_wandb_proxy_goal(self) -> str:
        return self.objectives[0].goal


PRESET_TO_OBJECTIVES: Dict[str, List[ObjectiveSpec]] = {
    "single_direction_avg_env_pareto": [
        ObjectiveSpec(key="probe_avg_env", goal="maximize"),
        ObjectiveSpec(key="log_likelihood_avg_env", goal="minimize"),
    ],
    "shared_combined_avg_env_pareto": [
        ObjectiveSpec(key="probe_shared_avg_env", goal="maximize"),
        ObjectiveSpec(key="probe_combined_avg_env", goal="maximize"),
        ObjectiveSpec(key="log_likelihood_shared_avg_env", goal="minimize"),
        ObjectiveSpec(key="log_likelihood_combined_avg_env", goal="minimize"),
    ],
}

PRESET_BY_METHOD_KIND = {
    "care": "shared_combined_avg_env_pareto",
    "posthoc_lr": "shared_combined_avg_env_pareto",
    "simple_lr": "single_direction_avg_env_pareto",
    "irm": "single_direction_avg_env_pareto",
    "vrex": "single_direction_avg_env_pareto",
    "group_dro": "single_direction_avg_env_pareto",
}


@dataclass(frozen=True)
class TrialSelectionResult:
    """Outcome of a selection.

    ``all_trials`` is the input table with the columns ``is_eligible``, ``is_pareto_front`` and, for
    trials on the Pareto front, their ranks. ``pareto_front`` holds the nondominated trials, best
    first. ``best_trial`` is its first row.
    """

    all_trials: pd.DataFrame
    pareto_front: pd.DataFrame
    best_trial: Dict[str, Any]


def resolve_selection_spec(method_kind: str) -> SelectionSpec:
    """Objectives a method of this kind is selected on."""
    preset = PRESET_BY_METHOD_KIND[method_kind]
    return SelectionSpec(preset=preset, objectives=PRESET_TO_OBJECTIVES[preset])


def select_best_trial_rows(
    trials_df: pd.DataFrame,
    *,
    selection_spec: SelectionSpec,
) -> TrialSelectionResult:
    """Select the best trial (one row per trial, one column per objective) by the Pareto-rank rule."""
    objectives = selection_spec.objectives
    keys = [objective.key for objective in objectives]
    trials = trials_df.reset_index(drop=True)
    if trials.empty:
        raise ValueError("No tuning trials were provided for selection")
    eligible = trials.dropna(subset=keys)
    if eligible.empty:
        raise ValueError("No eligible tuning trials found with all selection objectives present")

    front = _rank_and_sort(eligible.loc[_pareto_front_mask(eligible, objectives)], objectives)

    all_trials = trials.copy()
    all_trials["is_eligible"] = all_trials.index.isin(eligible.index)
    all_trials["is_pareto_front"] = all_trials.index.isin(front.index)
    for column in ["pareto_rank_order", "rank_sum", "worst_rank", *[f"rank_{key}" for key in keys]]:
        all_trials[column] = front[column]  # aligned on the row index; missing off the front

    return TrialSelectionResult(
        all_trials=all_trials,
        pareto_front=front.reset_index(drop=True),
        best_trial=front.iloc[0].to_dict(),
    )


def _pareto_front_mask(df: pd.DataFrame, objectives: List[ObjectiveSpec]) -> np.ndarray:
    """Mark the trials that no other trial dominates (no worse on every objective, better on one)."""
    values = df[[objective.key for objective in objectives]].to_numpy(dtype=float, copy=True)
    for idx, objective in enumerate(objectives):
        if objective.goal == "minimize":
            values[:, idx] *= -1.0

    no_worse = (values[:, None, :] >= values[None, :, :]).all(axis=2)
    strictly_better = (values[:, None, :] > values[None, :, :]).any(axis=2)
    is_dominated = (no_worse & strictly_better).any(axis=0)
    return ~is_dominated


def _rank_and_sort(pareto_df: pd.DataFrame, objectives: List[ObjectiveSpec]) -> pd.DataFrame:
    """Rank the Pareto front on each objective and sort it best first, keeping the row index."""
    ranked = pareto_df.copy()
    rank_columns = []
    for objective in objectives:
        rank_column = f"rank_{objective.key}"
        ranked[rank_column] = ranked[objective.key].rank(ascending=(objective.goal == "minimize"), method="min")
        rank_columns.append(rank_column)
    ranked["rank_sum"] = ranked[rank_columns].sum(axis=1)
    ranked["worst_rank"] = ranked[rank_columns].max(axis=1)

    ranked = ranked.sort_values(
        by=["rank_sum", "worst_rank", *[objective.key for objective in objectives]],
        ascending=[True, True, *[objective.goal == "minimize" for objective in objectives]],
        kind="mergesort",
    )
    ranked["pareto_rank_order"] = np.arange(1, len(ranked) + 1)
    return ranked
