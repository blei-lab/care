"""Sensitivity of CARE to environment-label noise (appendix "Sensitivity to Environment-Label Noise").

A fraction kappa of the environment labels is flipped within each (y, z) cell of the training and
validation splits. CARE is refit on the corrupted labels and compared with the fit on clean labels
that starts from the same initialization seed. Concept labels and the test set are unchanged.
"""

from __future__ import annotations

import math
from typing import Any, Dict

import pandas as pd
import torch

from experiments.studies.context import StudyContext
from experiments.studies.runner import StudyRunner, aggregate_results


def flip_environment_labels(y_labels: torch.Tensor, z_labels: torch.Tensor, kappa: float, seed: int) -> torch.Tensor:
    """Flip the environment label of round(kappa * n) random examples in each (y, z) cell of size n.

    The study has two environments, so a flipped label becomes the other environment.
    """
    flipped = z_labels.clone()
    generator = torch.Generator().manual_seed(seed)
    for y_value in (0, 1):
        for z_value in (0, 1):
            cell = torch.nonzero((y_labels == y_value) & (z_labels == z_value)).flatten()
            num_flips = math.floor(kappa * len(cell) + 0.5)
            if num_flips == 0:
                continue
            chosen = cell[torch.randperm(len(cell), generator=generator)[:num_flips]]
            flipped[chosen] = 1 - z_value
    return flipped


def corrupt_training_data(context: StudyContext, kappa: float, seed: int) -> Dict[str, torch.Tensor]:
    """Training data of ``context`` with noisy environment labels in the training and validation splits.

    Each split is corrupted on its own, the validation split with seed ``seed + 10_000``.
    """
    y_labels, z_labels = context.train_data["y_labels"], context.train_data["z_labels"]
    noisy_z_labels = z_labels.clone()
    for indices, split_seed in ((context.train_indices, seed), (context.val_indices, seed + 10_000)):
        noisy_z_labels[indices] = flip_environment_labels(y_labels[indices], z_labels[indices], kappa, split_seed)
    return {**context.train_data, "z_labels": noisy_z_labels}


def abs_cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    """Absolute cosine similarity of two directions."""
    a, b = a.flatten().float().cpu(), b.flatten().float().cpu()
    return (torch.dot(a, b) / (a.norm() * b.norm())).abs().clamp(max=1.0).item()


def direction_cosines(clean: Dict[str, Any], noisy: Dict[str, Any]) -> Dict[str, float]:
    """Absolute cosine similarity to the clean fit: of the shared direction, and averaged over the residuals."""
    residual_cosines = [abs_cosine(clean["attribute"][env], noisy["attribute"][env]) for env in clean["attribute"]]
    return {
        "direction_cosine_shared_abs": abs_cosine(clean["shared"], noisy["shared"]),
        "direction_cosine_attribute_mean_abs": sum(residual_cosines) / len(residual_cosines),
    }


def run_label_noise(runner: StudyRunner) -> pd.DataFrame:
    """Fit CARE at every noise level and evaluate each fit on the clean test set.

    ``runner`` is the ``StudyRunner`` of a ``label_noise`` study config. Seeds are
    matched: the initialization seed of a replicate is also the seed of its label corruption, and
    its fit at kappa = 0 is the clean reference of its noisy fits.
    """
    params = runner.study_config.params
    method_spec = next(method for method in runner.methods_config.methods if method.id == params["method_id"])
    kappas = [0.0] + [float(kappa) for kappa in params["kappas"] if float(kappa) > 0]
    context = StudyContext(runner.experiment_context, data_seed=runner.study_config.replication.data_seed)

    rows = []
    for replicate in runner.replicates():
        for kappa in kappas:
            payload = runner.train_method(
                context,
                method_spec,
                replicate,
                train_data=corrupt_training_data(context, kappa, seed=replicate.init_seed),
            )
            metrics = runner.evaluate_directions(context, payload["directions"])
            if kappa == 0:
                clean_directions = payload["directions"]

            row = runner.result_row(method_spec, replicate, metrics, payload["training_summary"])
            row["kappa"] = kappa
            row.update(direction_cosines(clean_directions, payload["directions"]))
            rows.append(row)
            runner.save_artifacts(
                runner.output_dir / "artifacts" / method_spec.id / f"kappa_{kappa:.2f}" / replicate.key,
                method_spec,
                payload,
            )

    raw_df = pd.DataFrame(rows)
    raw_df.to_csv(runner.output_dir / "raw_results.csv", index=False)
    aggregated_df = aggregate_results(raw_df, group_cols=["method_id", "kappa"])
    aggregated_df.to_csv(runner.output_dir / "aggregated_results.csv", index=False)
    return raw_df
