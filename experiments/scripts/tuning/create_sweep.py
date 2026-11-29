"""Create the W&B sweep that tunes one method on one setting.

The hyperparameter grid of a method (``experiments/configs/sweeps/<method>.yaml``) is the same for
every setting. This script adds the setting's tuning study and the method to the grid as fixed
parameters, creates the sweep, and prints its id for ``wandb agent``.

    python experiments/scripts/tuning/create_sweep.py \
        experiments/configs/<setting>/studies/tuning.yaml care_irm --project <project>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import wandb
import yaml

SWEEPS_DIR = Path("experiments/configs/sweeps")


def build_sweep_config(study_config_path: str, method_id: str) -> dict:
    """The grid of ``method_id`` with the tuning study and the method as fixed parameters."""
    with open(SWEEPS_DIR / f"{method_id}.yaml", "r", encoding="utf-8") as handle:
        sweep_config = yaml.safe_load(handle)
    sweep_config["parameters"]["study_config_path"] = {"value": study_config_path}
    sweep_config["parameters"]["method_id"] = {"value": method_id}
    return sweep_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Create the W&B sweep of one method on one setting.")
    parser.add_argument("study_config", help="Tuning study YAML of the setting")
    parser.add_argument("method", help="Id of the method to tune, e.g. care_irm")
    parser.add_argument("--project", required=True, help="W&B project")
    parser.add_argument("--entity", default=None, help="W&B entity (default: your default entity)")
    args = parser.parse_args()

    sweep_id = wandb.sweep(build_sweep_config(args.study_config, args.method), project=args.project, entity=args.entity)
    print(f"Sweep id: {sweep_id}")


if __name__ == "__main__":
    main()
