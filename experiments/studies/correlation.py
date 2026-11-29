"""Label-environment correlation, for studies with two environments (subject-verb and refusal).

The correlation rho is the probability that an example of class 1 comes from the first environment
listed in the experiment config, and that an example of class 0 comes from the second.
"""

from __future__ import annotations

from copy import deepcopy

from experiments.schema.experiment import ExperimentContextConfig


def set_binary_spurious_correlation(
    experiment_context: ExperimentContextConfig, correlation: float, *, split: str
) -> ExperimentContextConfig:
    """Set the label-environment correlation of the train or test split, in place."""
    if split not in {"train", "test"}:
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")
    dataset = experiment_context.dataset
    distribution = dataset.train_distribution if split == "train" else dataset.test_distribution
    nuisance_config = distribution.nuisance_config
    if nuisance_config is None or len(nuisance_config.attributes) != 1:
        raise ValueError("A correlation study needs exactly one environment attribute in nuisance_config")
    attr_name, values = next(iter(nuisance_config.attributes.items()))
    if len(values) != 2 or sorted(distribution.y_marginal.keys()) != [0, 1]:
        raise ValueError("A correlation study needs two environments and binary labels")

    val0, val1 = values[0], values[1]
    y_corr = nuisance_config.y_correlation
    y_corr[0][attr_name][val0] = 1.0 - float(correlation)
    y_corr[0][attr_name][val1] = float(correlation)
    y_corr[1][attr_name][val0] = float(correlation)
    y_corr[1][attr_name][val1] = 1.0 - float(correlation)
    return experiment_context


def build_correlation_train_context(
    experiment_context: ExperimentContextConfig, train_correlation: float
) -> ExperimentContextConfig:
    """Copy of the experiment with the train and test splits both at the training correlation."""
    updated = deepcopy(experiment_context)
    set_binary_spurious_correlation(updated, train_correlation, split="train")
    set_binary_spurious_correlation(updated, train_correlation, split="test")
    return updated


def build_correlation_eval_context(
    experiment_context: ExperimentContextConfig, *, train_correlation: float, test_correlation: float
) -> ExperimentContextConfig:
    """Copy of the experiment trained at one correlation and tested at another."""
    updated = build_correlation_train_context(experiment_context, train_correlation)
    set_binary_spurious_correlation(updated, test_correlation, split="test")
    return updated
