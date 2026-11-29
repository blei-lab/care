"""Select the best configuration of a finished hyperparameter sweep.

Collects the completed trials of one method in a tuning study, applies the Pareto-rank rule of
``experiments.studies.tuning_selection``, and writes to
``experiment_outputs/<setting>/tuning_finalized/<method_id>/best_<sweep>_<timestamp>/``:

- ``all_trials_with_selection.csv``: every trial with its validation objectives and ranks,
- ``pareto_front.csv``: the nondominated trials, best first,
- ``best_trial.yaml``: the selected trial,
- ``best_method_spec.yaml``: the method with the selected hyperparameters.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import pandas as pd
import yaml

from experiments.schema.io import build_timestamped_name, deep_update, load_methods_config, load_study_config
from experiments.studies.tuning_selection import resolve_selection_spec, select_best_trial_rows


def _load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _short_sweep_id(sweep_id: str) -> str:
    """W&B names a sweep ``<entity>/<project>/<id>`` or just ``<id>``."""
    return str(sweep_id).rsplit("/", 1)[-1]


def collect_trials(output_root: Path, *, sweep_id: Optional[str] = None) -> pd.DataFrame:
    """One row per completed trial under ``output_root``: its patch, validation objectives, and summary."""
    rows = []
    for metadata_path in sorted(output_root.rglob("sweep_trial_metadata.yaml")):
        trial_sweep_id = _load_yaml(metadata_path)["sweep_id"]
        if sweep_id is not None and _short_sweep_id(trial_sweep_id) != _short_sweep_id(sweep_id):
            continue
        trial = _load_yaml(metadata_path.with_name("trial_result.yaml"))
        rows.append(
            {
                "trial_idx": len(rows),
                "method_id": trial["method_id"],
                "patch": trial["patch"],
                "trial_output_dir": str(metadata_path.parent),
                "sweep_id": trial_sweep_id,
                **{f"summary/{key}": value for key, value in trial["summary"].items()},
                **trial["selection_summary"],
            }
        )
    return pd.DataFrame(rows)


def finalize(study_config_path: str, method_id: str, *, sweep_id: Optional[str] = None) -> Path:
    """Select the best trial of a method and write the selection; returns the output directory."""
    study_config = load_study_config(study_config_path)
    method = next(m for m in load_methods_config(study_config.methods_config).methods if m.id == method_id)
    selection_spec = resolve_selection_spec(method.kind)

    trials_root = Path(study_config.output.output_dir) / method_id
    selection = select_best_trial_rows(collect_trials(trials_root, sweep_id=sweep_id), selection_spec=selection_spec)

    best_method = deepcopy(method)
    deep_update(best_method.config, selection.best_trial["patch"])

    sweep_name = (sweep_id or "all_trials").replace("/", "_")
    output_dir = Path(str(trials_root).replace("tuning_trials", "tuning_finalized"))
    output_dir = output_dir / build_timestamped_name(f"best_{sweep_name}")
    output_dir.mkdir(parents=True)
    selection.all_trials.to_csv(output_dir / "all_trials_with_selection.csv", index=False)
    selection.pareto_front.to_csv(output_dir / "pareto_front.csv", index=False)
    with open(output_dir / "best_trial.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump(selection.best_trial, handle, sort_keys=False)
    with open(output_dir / "best_method_spec.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump(asdict(best_method), handle, sort_keys=False)
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Select the best configuration of a finished tuning sweep.")
    parser.add_argument("study_config", help="Tuning study YAML of the setting")
    parser.add_argument("method", help="Id of the tuned method, e.g. care_irm")
    parser.add_argument("--sweep-id", default=None, help="Only use the trials of this sweep (default: all trials)")
    args = parser.parse_args()

    output_dir = finalize(args.study_config, args.method, sweep_id=args.sweep_id)
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
