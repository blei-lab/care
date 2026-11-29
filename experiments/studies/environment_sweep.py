"""Distributions over environments, for studies whose test sets shift the mix of environments."""

from __future__ import annotations

from typing import Dict, List, Mapping, Sequence, Tuple

import yaml

from experiments.schema.experiment import ExperimentContextConfig


def normalize_distribution(distribution: Mapping[str, float], support: Sequence[str]) -> Dict[str, float]:
    """Probabilities over ``support`` (in that order), rescaled to sum to one."""
    extra = set(distribution) - set(support)
    if extra:
        raise ValueError(f"Distribution contains unsupported values: {sorted(extra)}")
    normalized = {key: float(distribution.get(key, 0.0)) for key in support}
    if any(value < 0 for value in normalized.values()):
        raise ValueError(f"Distribution values must be non-negative: {normalized}")
    total = sum(normalized.values())
    if total <= 0:
        raise ValueError("Distribution mass must be positive")
    return {key: value / total for key, value in normalized.items()}


def load_test_distributions(spec_path: str, support: Sequence[str]) -> List[Tuple[str, Dict[str, float]]]:
    """Read the named test distributions of a sweep spec: a YAML with a ``test_distributions`` list
    whose entries have a ``name`` and a ``distribution`` over the environments."""
    with open(spec_path, "r", encoding="utf-8") as handle:
        entries = yaml.safe_load(handle)["test_distributions"]
    return [(str(entry["name"]), normalize_distribution(entry["distribution"], support)) for entry in entries]


def environment_attribute(experiment_context: ExperimentContextConfig) -> str:
    """Name of the dataset attribute that defines the environments."""
    z_attributes = experiment_context.dataset.z_attributes
    if not z_attributes or len(z_attributes) != 1:
        raise ValueError(f"Expected exactly one environment attribute, got {z_attributes}")
    return z_attributes[0]


def _nuance_config(experiment_context: ExperimentContextConfig, split: str):
    if split not in {"train", "test"}:
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")
    dataset = experiment_context.dataset
    distribution = dataset.train_distribution if split == "train" else dataset.test_distribution
    return distribution.nuance_config


def get_environment_distribution(
    experiment_context: ExperimentContextConfig, *, split: str, attribute_name: str
) -> Dict[str, float]:
    """The distribution over environments of the train or test split."""
    nuance_config = _nuance_config(experiment_context, split)
    return normalize_distribution(nuance_config.marginals[attribute_name], nuance_config.attributes[attribute_name])


def set_environment_distribution(
    experiment_context: ExperimentContextConfig,
    *,
    split: str,
    attribute_name: str,
    distribution: Mapping[str, float],
    expand_support: bool = False,
) -> None:
    """Set the distribution over environments of the train or test split, in place.

    With ``expand_support``, environments that the split did not list are added to it (used to
    test on environments never seen in training).
    """
    nuance_config = _nuance_config(experiment_context, split)
    support = list(nuance_config.attributes[attribute_name])
    if expand_support:
        support += [key for key in distribution if key not in support]
        nuance_config.attributes[attribute_name] = support
    nuance_config.marginals[attribute_name] = normalize_distribution(distribution, support)
