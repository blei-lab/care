"""Run a study config.

    python experiments/scripts/run_study.py experiments/configs/<setting>/studies/<study>.yaml

The kind of the study decides what is run:

    correlation_sweep         train at one label-environment correlation, test at several
    multi_environment_sweep   train on one mix of environments, test on other mixes
    label_noise               refit CARE with a fraction of the environment labels flipped

Results are written to a new run directory under the study's ``output.output_dir``.
"""

from __future__ import annotations

import argparse

from experiments.schema.io import load_study_config
from experiments.studies.label_noise import run_label_noise
from experiments.studies.runner import StudyRunner


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a study config.")
    parser.add_argument("study_config", help="Path to a study YAML file")
    args = parser.parse_args()

    runner = StudyRunner(load_study_config(args.study_config))
    kind = runner.study_config.kind
    if kind == "correlation_sweep":
        runner.run_correlation_sweep()
    elif kind == "multi_environment_sweep":
        runner.run_multi_environment_sweep()
    elif kind == "label_noise":
        run_label_noise(runner)
    else:
        raise ValueError(f"Run a {kind} study with experiments/scripts/tuning/ (see its README).")
    print(f"Results saved to: {runner.output_dir}")


if __name__ == "__main__":
    main()
