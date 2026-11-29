"""Evaluate saved shared directions on environments never seen in training.

Takes a finished ToxiGen multi-environment study run and, for every target group that occurs in the
dataset but not in the study's training distribution, samples a test set from that group alone. No
residual exists for such a group, so each method is scored by the probe accuracy of its shared
direction:

    python experiments/scripts/evaluate_unseen_environments.py <run_dir>

Results are written to ``<run_dir>/unseen_environments/``.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
from typing import Dict, List

import pandas as pd
import torch
from torch.utils.data import DataLoader

from experiments.evaluation.probe import evaluate_probe
from experiments.schema.io import load_experiment_context_config
from experiments.studies.context import StudyContext
from experiments.studies.environment_sweep import set_environment_distribution


def unseen_environments(context: StudyContext, attribute: str) -> List[str]:
    """Values of the environment attribute that are in the dataset but not in the training distribution."""
    dataset = context.experiment_context.dataset
    seen = {str(value) for value in dataset.train_distribution.nuance_config.attributes[attribute]}
    values = context.adapter.load_and_format(dataset.path)[attribute].dropna().unique()
    return sorted(str(value) for value in values if str(value) not in seen)


def unseen_probe_loaders(context: StudyContext, attribute: str) -> Dict[str, DataLoader]:
    """One probe loader per unseen environment, over a test set sampled from that environment alone."""
    loaders = {}
    for environment in unseen_environments(context, attribute):
        experiment_context = deepcopy(context.experiment_context)
        set_environment_distribution(
            experiment_context,
            split="test",
            attribute_name=attribute,
            distribution={environment: 1.0},
            expand_support=True,
        )
        loaders[environment] = context.shifted_test_context(experiment_context).test_probe_loader
    return loaders


def aggregate(raw: pd.DataFrame) -> pd.DataFrame:
    """Mean probe accuracy over replicates, with a normal-approximation 95% confidence interval."""
    stats = raw.groupby(["method_id", "unseen_environment"])["probe_acc_shared"].agg(["count", "mean", "std", "sem"])
    return pd.DataFrame(
        {
            "num_replicates": stats["count"],
            "probe_acc_shared__mean": stats["mean"],
            "probe_acc_shared__std": stats["std"],
            "probe_acc_shared__sem": stats["sem"],
            "probe_acc_shared__ci95": 1.96 * stats["sem"],
        }
    ).reset_index()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="Finished multi-environment study run.")
    run_dir = parser.parse_args().run_dir

    experiment_context = load_experiment_context_config(run_dir / "experiment_config.yaml")
    (attribute,) = experiment_context.dataset.z_attributes
    replicates = pd.read_csv(run_dir / "raw_results.csv")
    replicates = replicates[["method_id", "replicate_idx", "init_seed", "data_seed"]].drop_duplicates()

    rows = []
    for data_seed, seed_replicates in replicates.groupby("data_seed", sort=False):
        # The test sets exclude the examples this data seed used for training.
        context = StudyContext(experiment_context, data_seed=int(data_seed))
        probe_loaders = unseen_probe_loaders(context, attribute)
        for replicate in seed_replicates.itertuples(index=False):
            artifacts = run_dir / "artifacts" / replicate.method_id / f"replicate_{replicate.replicate_idx:03d}"
            directions = torch.load(artifacts / "directions.pt", map_location="cpu", weights_only=False)
            for environment, probe_loader in probe_loaders.items():
                probe = evaluate_probe(
                    dataloader=probe_loader,
                    directions=[directions["shared"]],
                    device=context.model_device,
                    shared_bias=directions["shared_bias"],
                )
                rows.append(
                    {**replicate._asdict(), "unseen_environment": environment, "probe_acc_shared": probe["acc_shared"]}
                )

    output_dir = run_dir / "unseen_environments"
    output_dir.mkdir(exist_ok=True)
    raw = pd.DataFrame(rows)
    raw.to_csv(output_dir / "raw_results.csv", index=False)
    aggregate(raw).to_csv(output_dir / "aggregated_results.csv", index=False)
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
