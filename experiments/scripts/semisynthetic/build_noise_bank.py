"""Build the noise bank of the semi-synthetic study.

``study.py`` plants known concept directions on top of real activations. The noise bank holds those
activations: the GPT-2 layer-10 activations of the 600 training and 200 test sentences of the
subject-verb experiment.

    python experiments/scripts/semisynthetic/build_noise_bank.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from experiments.schema.io import load_experiment_context_config
from experiments.studies.context import StudyContext

EXPERIMENT_CONFIG = "experiments/configs/subject_verb_prompt_type_unbalanced_gpt2_l10/experiment.yaml"
DATA_SEED = 64  # data seed of the subject-verb experiments


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the noise bank of the semi-synthetic study.")
    parser.add_argument("--output", default="cache/activations/subject_verb_gpt2_l10_noise_bank.pt")
    args = parser.parse_args()

    context = StudyContext(load_experiment_context_config(EXPERIMENT_CONFIG), data_seed=DATA_SEED)
    noise_bank = torch.cat([context.train_data["activations"], context.test_data["activations"]]).float().cpu()

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"raw_activations": noise_bank}, args.output)
    print(f"Saved {len(noise_bank)} activations to: {args.output}")


if __name__ == "__main__":
    main()
