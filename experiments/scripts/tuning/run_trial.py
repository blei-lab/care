"""Run one hyperparameter tuning trial without W&B.

A trial trains one method with one hyperparameter patch, over the seeds of the setting's tuning
study, and evaluates it on the validation split. ``sweep_agent.py`` runs the same trial under W&B.

    python experiments/scripts/tuning/run_trial.py \
        --study-config experiments/configs/<setting>/studies/tuning.yaml --method care_irm \
        --sweep-id manual --run-id 0 --patch-json '{"regularizer_weight": 0.3, "lr": 0.0005}'
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import yaml

from experiments.schema.io import load_study_config
from experiments.studies.runner import StudyRunner, TuningTrialResult


def run_trial(
    study_config_path: str,
    method_id: str,
    trial_patch: Dict[str, Any],
    *,
    sweep_id: str,
    run_id: str,
) -> tuple[TuningTrialResult, Path]:
    """Run one trial and return its result and output directory.

    ``trial_patch`` overrides entries of the method's config. The trial is written to a new
    ``<method_id>/<name>_<run_id>_<timestamp>`` folder under the study's output directory, together
    with the id of the sweep it belongs to, which ``finalize.py`` uses to collect the trials of a sweep.
    """
    study_config = load_study_config(study_config_path)
    study_config.output.output_dir = str(Path(study_config.output.output_dir) / method_id)
    study_config.output.name = f"{study_config.output.name or 'trial'}_{run_id}"

    runner = StudyRunner(study_config)
    result = runner.run_tuning_trial(method_id=method_id, trial_patch=trial_patch)
    with open(runner.output_dir / "sweep_trial_metadata.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump({"sweep_id": sweep_id, "run_id": run_id}, handle, sort_keys=False)
    return result, runner.output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one hyperparameter tuning trial.")
    parser.add_argument("--study-config", required=True, help="Tuning study YAML of the setting")
    parser.add_argument("--method", required=True, help="Id of the method to tune, e.g. care_irm")
    parser.add_argument("--sweep-id", required=True, help="Name of the sweep this trial belongs to")
    parser.add_argument("--patch-json", required=True, help="JSON object of method hyperparameters to override")
    parser.add_argument("--run-id", required=True, help="Unique id of the trial, used in its folder name")
    args = parser.parse_args()

    _, output_dir = run_trial(
        args.study_config,
        args.method,
        json.loads(args.patch_json),
        sweep_id=args.sweep_id,
        run_id=args.run_id,
    )
    print(f"Trial saved to: {output_dir}")


if __name__ == "__main__":
    main()
