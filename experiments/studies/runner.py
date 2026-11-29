"""Distribution-shift studies and hyperparameter tuning trials.

A study fits every method of a methods config on the training split of one experiment, once per
initialization seed, and evaluates the learned directions on test sets drawn from shifted
distributions. Two metrics are computed for every set of directions: probe accuracy, and the
log-likelihood ratio of the original over the counterfactual response under intervention (its
geometric mean over examples is the GMLR of the paper).
"""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
import torch
import yaml

from care import CAREModel, train_care
from experiments.evaluation.log_likelihood import evaluate_log_likelihood_ratio
from experiments.evaluation.probe import evaluate_probe
from experiments.schema.experiment import ExperimentContextConfig
from experiments.schema.io import (
    build_timestamped_name,
    deep_update,
    load_experiment_context_config,
    load_methods_config,
    save_experiment_context_config,
    save_methods_config,
    save_study_config,
)
from experiments.schema.methods import MethodSpec
from experiments.schema.study import StudyConfig
from experiments.studies.context import BASELINE_BATCH_SIZE, EvaluationContext, StudyContext
from experiments.studies.correlation import build_correlation_eval_context, build_correlation_train_context
from experiments.studies.environment_sweep import (
    environment_attribute,
    get_environment_distribution,
    load_test_distributions,
    set_environment_distribution,
)
from experiments.studies.methods import care_config_from_spec, instantiate_baseline_method
from experiments.studies.seeding import seed_everything
from experiments.studies.tuning_selection import resolve_selection_spec


@dataclass(frozen=True)
class Replicate:
    """One fit of every method: an initialization seed on the data sampled with ``data_seed``."""

    replicate_idx: int
    init_seed: int
    data_seed: int

    @property
    def key(self) -> str:
        return f"replicate_{self.replicate_idx:03d}"


@dataclass
class TuningTrialResult:
    """Outcome of one hyperparameter tuning trial."""

    method_id: str
    patch: Dict[str, Any]
    summary: Dict[str, Any]  # every validation metric, aggregated over seeds
    selection_summary: Dict[str, float]  # the objectives the method is selected on
    score: float  # the first objective


class StudyRunner:
    """Runs one study config and writes its results to a new run directory.

    The run directory holds the configs of the run, ``raw_results.csv`` (one row per method, seed,
    and test condition), ``aggregated_results.csv`` (mean and 95% confidence interval over seeds),
    and ``artifacts/<method_id>/<replicate>/directions.pt`` (the learned directions).
    """

    def __init__(self, study_config: StudyConfig):
        study_config.validate()
        self.study_config = study_config
        self.experiment_context = load_experiment_context_config(study_config.experiment_config)
        self.methods_config = load_methods_config(study_config.methods_config)

        run_name = build_timestamped_name(study_config.output.name or study_config.kind)
        self.output_dir = Path(study_config.output.output_dir) / run_name
        self.output_dir.mkdir(parents=True, exist_ok=True)
        save_experiment_context_config(self.experiment_context, self.output_dir / "experiment_config.yaml")
        save_methods_config(self.methods_config, self.output_dir / "methods_config.yaml")
        save_study_config(study_config, self.output_dir / "study_config.yaml")

    # ------------------------------------------------------------------------------------------
    # Studies
    # ------------------------------------------------------------------------------------------

    def run_correlation_sweep(self) -> pd.DataFrame:
        """Train at one label-environment correlation and test at several (subject-verb, refusal)."""
        params = self.study_config.params
        train_correlation = float(params["train_correlation"])
        test_conditions = [
            (
                {"train_correlation": train_correlation, "test_correlation": float(test_correlation)},
                build_correlation_eval_context(
                    self.experiment_context,
                    train_correlation=train_correlation,
                    test_correlation=float(test_correlation),
                ),
            )
            for test_correlation in params["test_correlations"]
        ]
        train_experiment = build_correlation_train_context(self.experiment_context, train_correlation)
        return self._run_shift_study(train_experiment, test_conditions, group_column="test_correlation")

    def run_multi_environment_sweep(self) -> pd.DataFrame:
        """Train on the configured mix of environments and test on other mixes (ToxiGen)."""
        attribute = environment_attribute(self.experiment_context)
        support = list(
            get_environment_distribution(self.experiment_context, split="train", attribute_name=attribute)
        )
        test_conditions = []
        for name, distribution in load_test_distributions(self.study_config.params["sweep_spec_path"], support):
            shifted_experiment = deepcopy(self.experiment_context)
            set_environment_distribution(
                shifted_experiment, split="test", attribute_name=attribute, distribution=distribution
            )
            test_conditions.append(({"setting_name": name}, shifted_experiment))
        return self._run_shift_study(self.experiment_context, test_conditions, group_column="setting_name")

    def _run_shift_study(
        self,
        train_experiment: ExperimentContextConfig,
        test_conditions: List[Tuple[Dict[str, Any], ExperimentContextConfig]],
        *,
        group_column: str,
    ) -> pd.DataFrame:
        """Fit every method for every seed and evaluate it under every test condition.

        A test condition is a pair: the columns that identify it in the results, and a copy of the
        experiment whose test distribution is the shifted one.
        """
        context = StudyContext(train_experiment, data_seed=self.study_config.replication.data_seed)
        eval_contexts: Dict[int, EvaluationContext] = {}
        rows: List[Dict[str, Any]] = []
        for replicate in self.replicates():
            for method_spec in self.methods_config.enabled_methods():
                payload = self.train_method(context, method_spec, replicate)
                self.save_artifacts(
                    self.output_dir / "artifacts" / method_spec.id / replicate.key, method_spec, payload
                )
                for index, (condition_columns, shifted_experiment) in enumerate(test_conditions):
                    if index not in eval_contexts:
                        eval_contexts[index] = context.shifted_test_context(shifted_experiment)
                    metrics = self.evaluate_directions(eval_contexts[index], payload["directions"])
                    row = self.result_row(method_spec, replicate, metrics, payload["training_summary"])
                    rows.append({**row, **condition_columns})

        raw_df = pd.DataFrame(rows)
        raw_df.to_csv(self.output_dir / "raw_results.csv", index=False)
        aggregated_df = aggregate_results(raw_df, group_cols=["method_id", group_column])
        aggregated_df.to_csv(self.output_dir / "aggregated_results.csv", index=False)
        return raw_df

    def run_tuning_trial(self, *, method_id: str, trial_patch: Dict[str, Any]) -> TuningTrialResult:
        """Fit one method with ``trial_patch`` applied to its config and score it on the validation split."""
        tuned_method = deepcopy(next(method for method in self.methods_config.methods if method.id == method_id))
        deep_update(tuned_method.config, trial_patch)
        selection_spec = resolve_selection_spec(tuned_method.kind)

        context = StudyContext(self.experiment_context, data_seed=self.study_config.replication.data_seed)
        rows = []
        for replicate in self.replicates():
            payload = self.train_method(context, tuned_method, replicate, track_validation=True)
            if tuned_method.kind == "care":
                metrics = payload["validation_metrics"]
            else:
                metrics = self.evaluate_directions(context.validation_context(), payload["directions"])
            objectives = summarize_validation_metrics(
                metrics,
                strengths=self.experiment_context.evaluation.intervention_strengths,
                has_residuals=tuned_method.kind in ("care", "posthoc_lr"),
            )
            rows.append({**_identifier_columns(tuned_method, replicate), **objectives})

        raw_df = pd.DataFrame(rows)
        raw_df.to_csv(self.output_dir / "raw_results.csv", index=False)
        aggregated_df = aggregate_results(raw_df, group_cols=["method_id"])
        aggregated_df.to_csv(self.output_dir / "aggregated_results.csv", index=False)

        summary = aggregated_df.iloc[0].to_dict()
        selection_summary = {
            objective.key: float(summary[f"{objective.key}__mean"]) for objective in selection_spec.objectives
        }
        result = TuningTrialResult(
            method_id=tuned_method.id,
            patch=trial_patch,
            summary=summary,
            selection_summary=selection_summary,
            score=selection_summary[selection_spec.resolved_wandb_proxy_key],
        )
        with open(self.output_dir / "trial_result.yaml", "w", encoding="utf-8") as handle:
            yaml.safe_dump(asdict(result), handle, sort_keys=False)
        return result

    # ------------------------------------------------------------------------------------------
    # Building blocks, also used by the label-noise study
    # ------------------------------------------------------------------------------------------

    def replicates(self) -> List[Replicate]:
        replication = self.study_config.replication
        return [
            Replicate(replicate_idx=seed, init_seed=seed, data_seed=int(replication.data_seed))
            for seed in range(int(replication.num_seeds))
        ]

    def train_method(
        self,
        context: StudyContext,
        method_spec: MethodSpec,
        replicate: Replicate,
        *,
        train_data: Optional[Dict[str, Any]] = None,
        track_validation: bool = False,
    ) -> Dict[str, Any]:
        """Fit one method on the training split of ``context`` and return its directions.

        ``train_data`` replaces the training tensors (the label-noise study passes corrupted
        environment labels). ``track_validation`` records the validation metrics of CARE at its
        scheduled evaluation epochs, which is what hyperparameter tuning selects on.
        """
        if method_spec.kind != "care":
            train_loader, val_loader = context.fit_loaders(
                batch_size=BASELINE_BATCH_SIZE, shuffle_seed=replicate.init_seed, train_data=train_data
            )
            model = instantiate_baseline_method(method_spec, seed=replicate.init_seed)
            model.fit(train_loader, val_loader)
            return {"directions": model.get_directions(), "training_summary": dict(model.training_summary)}

        schedule = self.experiment_context.evaluation.schedule
        config = care_config_from_spec(method_spec, eval_every=schedule.get("probe", 10))
        data = context.train_data if train_data is None else train_data

        def split(indices):
            return data["activations"][indices], data["y_labels"][indices], data["z_labels"][indices]

        seed_everything(replicate.init_seed)
        model = CAREModel(context.d_model, context.num_envs, dtype=context.dtype).to(context.model_device)
        monitor = _ValidationMonitor(self, context, config.num_epochs, schedule) if track_validation else None
        history = train_care(
            model,
            split(context.train_indices),
            config,
            val=split(context.val_indices),
            seed=replicate.init_seed,
            callback=monitor,
        )
        payload = {
            "directions": format_care_directions(model, context.env_names),
            "training_summary": {
                "termination_reason": "max_epochs" if len(history) == config.num_epochs else "early_stopping",
                "trained_epochs": len(history),
                "configured_max_epochs": int(config.num_epochs),
            },
        }
        if monitor is not None:
            payload["validation_metrics"] = monitor.metrics
        return payload

    def evaluate_directions(self, context, directions: Dict[str, Any]) -> Dict[str, Any]:
        """Probe accuracy and log-likelihood ratio of one set of directions on ``context``'s test set."""
        return {
            "probe": self.probe_metrics(context, directions),
            "log_likelihood": self.log_likelihood_metrics(context, directions),
        }

    def probe_metrics(self, context, directions: Dict[str, Any]) -> Dict[str, float]:
        """Probe accuracy with the shared direction alone and with shared + routed residual."""
        direction_list, shared_bias, combined_bias = directions_for_evaluation(directions)
        metrics = evaluate_probe(
            dataloader=context.test_probe_loader,
            directions=direction_list,
            device=context.model_device,
            shared_bias=shared_bias,
            combined_bias=combined_bias,
        )
        shared_only = evaluate_probe(
            dataloader=context.test_probe_loader,
            directions=direction_list[:1],
            device=context.model_device,
            shared_bias=shared_bias,
        )
        metrics.update({key: value for key, value in shared_only.items() if key.startswith("acc_shared")})
        return metrics

    def log_likelihood_metrics(self, context, directions: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        """Log-likelihood ratio when intervening with all directions ("combined": every example
        uses the shared direction and the residual of its environment) and with the shared
        direction alone ("shared"), for every configured intervention strength."""
        direction_list, _, _ = directions_for_evaluation(directions)
        evaluation = self.experiment_context.evaluation

        def ratio(intervention_directions, strength):
            return evaluate_log_likelihood_ratio(
                llm_model=context.llm_model,
                dataloader=context.test_ll_loader,
                directions=intervention_directions,
                intervention_type=evaluation.intervention_type,
                layers=context.intervention_layers,
                max_response_tokens=evaluation.num_response_tokens,
                device=context.model_device,
                strength=strength,
            )

        results: Dict[str, Dict[str, Any]] = {}
        for strength in evaluation.intervention_strengths:
            combined = ratio(direction_list, strength)
            shared = deepcopy(combined) if len(direction_list) == 1 else ratio(directions["shared"], strength)
            results[str(strength)] = {"combined": combined, "shared": shared}
        return results

    def result_row(
        self,
        method_spec: MethodSpec,
        replicate: Replicate,
        metrics: Dict[str, Any],
        training_summary: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """One row of ``raw_results.csv``: identifiers, ``probe_*`` and ``llr_*`` metrics, training summary."""
        row = _identifier_columns(method_spec, replicate)
        row.update({f"probe_{key}": float(value) for key, value in metrics["probe"].items()})
        for strength, by_mode in metrics["log_likelihood"].items():
            for mode, mode_metrics in by_mode.items():
                row.update({f"llr_strength_{strength}_{mode}_{key}": float(value) for key, value in mode_metrics.items()})
        row.update({f"training_{key}": value for key, value in (training_summary or {}).items()})
        return row

    @staticmethod
    def save_artifacts(run_dir: Path, method_spec: MethodSpec, payload: Dict[str, Any]) -> None:
        """Save the method's config, its learned directions, and its training summary."""
        run_dir.mkdir(parents=True, exist_ok=True)
        with open(run_dir / "method_spec.yaml", "w", encoding="utf-8") as handle:
            yaml.safe_dump(asdict(method_spec), handle, sort_keys=False)
        torch.save(payload["directions"], run_dir / "directions.pt")
        with open(run_dir / "training_summary.yaml", "w", encoding="utf-8") as handle:
            yaml.safe_dump(payload["training_summary"], handle, sort_keys=False)


def _identifier_columns(method_spec: MethodSpec, replicate: Replicate) -> Dict[str, Any]:
    return {
        "method_id": method_spec.id,
        "replicate_idx": replicate.replicate_idx,
        "init_seed": replicate.init_seed,
        "data_seed": replicate.data_seed,
    }


def format_care_directions(model: CAREModel, env_names: Dict[int, str]) -> Dict[str, Any]:
    """Directions and biases of a trained CARE model, in the format shared by all methods."""
    return {
        "shared": model.shared_direction().unsqueeze(1),
        "shared_bias": model.shared_bias.detach().clone(),
        "combined_bias": model.combined_bias.detach().clone(),
        "attribute": {
            env_names.get(idx, f"attr_{idx}"): direction.unsqueeze(1)
            for idx, direction in enumerate(model.residual_directions())
        },
    }


def directions_for_evaluation(directions: Dict[str, Any]) -> Tuple[List[torch.Tensor], Any, Any]:
    """Unpack a directions dict into ``[shared, residual of environment 0, ...]`` and the two biases.

    Residuals stored by environment name are ordered by name, which is the order of the
    environment indices.
    """
    direction_list = [directions["shared"]]
    for key in ("attributes_orthogonal", "attributes", "attribute"):
        residuals = directions.get(key)
        if residuals:
            if isinstance(residuals, dict):
                residuals = [residuals[name] for name in sorted(residuals)]
            direction_list.extend(residuals)
            break
    return direction_list, directions["shared_bias"], directions["combined_bias"]


def summarize_validation_metrics(
    metrics: Dict[str, Any], *, strengths: Sequence[float], has_residuals: bool
) -> Dict[str, float]:
    """The tuning objectives: validation probe accuracy and log-likelihood ratio, averaged over environments.

    Methods with environment-specific residuals (CARE, post-hoc LR) report the shared and the
    combined inference modes separately; single-direction methods report one value of each.
    """
    if len(strengths) != 1:
        raise ValueError("Hyperparameter tuning expects exactly one intervention strength.")

    def probe_avg(prefix: str) -> float:
        values = [float(value) for key, value in metrics["probe"].items() if key.startswith(prefix)]
        return sum(values) / len(values)

    def ratio_avg(mode: str) -> float:
        mode_metrics = metrics["log_likelihood"][str(strengths[0])][mode]
        values = [float(v) for key, v in mode_metrics.items() if key.startswith("env_") and key.endswith("_ratio")]
        return sum(values) / len(values)

    if has_residuals:
        return {
            "probe_shared_avg_env": probe_avg("acc_shared_z"),
            "probe_combined_avg_env": probe_avg("acc_combined_z"),
            "log_likelihood_shared_avg_env": ratio_avg("shared"),
            "log_likelihood_combined_avg_env": ratio_avg("combined"),
        }
    return {"probe_avg_env": probe_avg("acc_combined_z"), "log_likelihood_avg_env": ratio_avg("combined")}


class _ValidationMonitor:
    """Records the validation metrics of a CARE model while it trains.

    The paper's sweeps evaluated CARE on the validation split on a fixed schedule (probe accuracy
    every ``schedule["probe"]`` epochs, log-likelihood ratio every ``schedule["log_likelihood"]``
    epochs) and selected hyperparameters on the last scheduled evaluation of each kind. Only those
    two evaluations matter, so they are the only ones this monitor runs.
    """

    def __init__(self, runner: StudyRunner, context: StudyContext, num_epochs: int, schedule: Dict[str, int]):
        self.runner = runner
        self.context = context
        self.eval_context = context.validation_context()
        probe_every = schedule.get("probe")
        ll_every = schedule.get("log_likelihood")
        self.probe_epoch = (num_epochs - 1) // probe_every * probe_every if probe_every else None
        self.ll_epoch = (num_epochs - 1) // ll_every * ll_every if ll_every else None
        if self.ll_epoch == 0:  # the log-likelihood ratio is never evaluated at epoch 0
            self.ll_epoch = None
        self.metrics: Dict[str, Any] = {}

    def __call__(self, epoch: int, model: CAREModel) -> None:
        if epoch not in (self.probe_epoch, self.ll_epoch):
            return
        directions = format_care_directions(model, self.context.env_names)
        if epoch == self.probe_epoch:
            self.metrics["probe"] = self.runner.probe_metrics(self.eval_context, directions)
        if epoch == self.ll_epoch:
            self.metrics["log_likelihood"] = self.runner.log_likelihood_metrics(self.eval_context, directions)


# Columns of the raw results that identify a row and are not averaged over seeds.
_IDENTIFIER_COLUMNS = {"replicate_idx", "init_seed", "data_seed", "train_correlation"}


def aggregate_results(df: pd.DataFrame, *, group_cols: Sequence[str]) -> pd.DataFrame:
    """Mean, standard deviation, standard error, and 95% confidence half-width of every metric over seeds."""
    metric_cols = [
        col for col in df.select_dtypes(include=["number"]).columns if col not in set(group_cols) | _IDENTIFIER_COLUMNS
    ]
    rows: List[Dict[str, Any]] = []
    for group_key, group_df in df.groupby(list(group_cols), dropna=False):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        row = dict(zip(group_cols, group_key))
        row["num_replicates"] = int(len(group_df))
        for column in metric_cols:
            series = group_df[column].dropna()
            if series.empty:
                continue
            n = len(series)
            std = float(series.std(ddof=1)) if n > 1 else math.nan
            sem = std / n**0.5 if n > 1 else math.nan
            row[f"{column}__mean"] = float(series.mean())
            row[f"{column}__std"] = std
            row[f"{column}__sem"] = sem
            row[f"{column}__ci95"] = t_critical_95(n) * sem if n > 1 else math.nan
        rows.append(row)
    return pd.DataFrame(rows)


def t_critical_95(num_samples: int) -> float:
    """Two-sided 95% critical value of Student's t with ``num_samples - 1`` degrees of freedom."""
    if num_samples <= 1:
        return math.nan
    critical_by_df = {
        1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093,
        20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048,
        29: 2.045, 30: 2.042,
    }
    return critical_by_df.get(num_samples - 1, 1.96)
