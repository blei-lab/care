"""Maps the method kinds used in the YAML configs to their implementations."""

from __future__ import annotations

from typing import Dict, Type

from dacite import Config, from_dict

from experiments.baselines.configs import (
    DIMConfig,
    ExternalConfig,
    GroupDROConfig,
    IRMConfig,
    PosthocLRConfig,
    SimpleLRConfig,
    VREXConfig,
)
from experiments.baselines.dim import DifferenceInMeans
from experiments.baselines.external import ExternalDirections
from experiments.baselines.group_dro import GroupDRO
from experiments.baselines.irm import InvariantRiskMinimization
from experiments.baselines.posthoc_lr import PosthocOrthogonalizedLR
from experiments.baselines.simple_lr import SimpleLogisticRegression
from experiments.baselines.vrex import VarianceRiskExtrapolation
from care import CAREConfig
from experiments.schema.methods import MethodSpec


BASELINE_CONFIG_TYPES: Dict[str, Type] = {
    "dim": DIMConfig,
    "simple_lr": SimpleLRConfig,
    "posthoc_lr": PosthocLRConfig,
    "irm": IRMConfig,
    "vrex": VREXConfig,
    "group_dro": GroupDROConfig,
    "external": ExternalConfig,
}

BASELINE_CLASSES: Dict[str, Type] = {
    "dim": DifferenceInMeans,
    "simple_lr": SimpleLogisticRegression,
    "posthoc_lr": PosthocOrthogonalizedLR,
    "irm": InvariantRiskMinimization,
    "vrex": VarianceRiskExtrapolation,
    "group_dro": GroupDRO,
    "external": ExternalDirections,
}


def care_config_from_spec(method_spec: MethodSpec, *, eval_every: int) -> CAREConfig:
    """Build the CARE hyperparameters from a method spec.

    ``eval_every`` is the number of epochs between validation checks.
    """
    if method_spec.kind != "care":
        raise ValueError(f"Expected a CARE method, got {method_spec.kind!r}")
    return CAREConfig(**dict(method_spec.config or {}), eval_every=int(eval_every))


def instantiate_baseline_method(method_spec: MethodSpec, *, seed: int):
    """Build a baseline from a method spec."""
    if method_spec.kind not in BASELINE_CLASSES:
        raise ValueError(f"Unsupported baseline kind: {method_spec.kind}")
    config = from_dict(BASELINE_CONFIG_TYPES[method_spec.kind], method_spec.config or {}, config=Config(check_types=False))
    return BASELINE_CLASSES[method_spec.kind](config, seed=seed)
