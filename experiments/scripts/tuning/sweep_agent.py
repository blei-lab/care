"""Run one trial of a W&B hyperparameter sweep.

This is the ``program`` of the sweep grids in ``experiments/configs/sweeps/``. W&B passes the
sampled hyperparameters as the run config, along with the tuning study and the method that
``create_sweep.py`` recorded in the sweep.
"""

from __future__ import annotations

from numbers import Number

import wandb

from experiments.scripts.tuning.run_trial import run_trial


def main() -> None:
    run = wandb.init()
    config = dict(run.config)
    study_config_path = config.pop("study_config_path")
    method_id = config.pop("method_id")
    trial_patch = {key: value for key, value in config.items() if not key.startswith("_")}

    result, _ = run_trial(study_config_path, method_id, trial_patch, sweep_id=run.sweep_id, run_id=run.id)

    # `selection_metric` is the metric named in the sweep grids. It only serves monitoring: the
    # sweeps are grids, and the configuration is selected afterwards by `finalize.py`.
    wandb.log(
        {
            "selection_metric": result.score,
            **{f"summary/{key}": float(value) for key, value in result.summary.items() if isinstance(value, Number)},
        }
    )
    wandb.finish()


if __name__ == "__main__":
    main()
