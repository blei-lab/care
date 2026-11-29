"""Hyperparameters of the baselines. The method YAML files override these defaults."""

from dataclasses import dataclass


@dataclass
class DIMConfig:
    """Difference in means has no hyperparameters."""


@dataclass
class SimpleLRConfig:
    """Logistic regression."""

    lr: float = 1e-3
    weight_decay: float = 0.01
    l2_reg: float = 0.0  # weight of ||w||^2 in the loss
    max_epochs: int = 1000
    early_stopping_patience: int = 100


@dataclass
class PosthocLRConfig:
    """Post-hoc orthogonalized logistic regression: one probe on the pooled data, one per environment."""

    shared_lr: float = 1e-3
    shared_weight_decay: float = 0.01
    shared_max_epochs: int = 1000
    env_lr: float = 1e-3
    env_weight_decay: float = 0.01
    env_max_epochs: int = 1000
    early_stopping_patience: int = 100


@dataclass
class IRMConfig:
    """Invariant risk minimization. The penalty weight is 1 before epoch ``penalty_anneal_epochs``."""

    lr: float = 1e-3
    weight_decay: float = 0.01
    max_epochs: int = 1000
    early_stopping_patience: int = 100
    penalty_weight: float = 100.0
    penalty_anneal_epochs: int = 100


@dataclass
class VREXConfig:
    """Variance risk extrapolation. The penalty weight is 1 before epoch ``penalty_anneal_epochs``."""

    lr: float = 1e-3
    weight_decay: float = 0.01
    max_epochs: int = 1000
    early_stopping_patience: int = 100
    penalty_weight: float = 10.0
    penalty_anneal_epochs: int = 100


@dataclass
class GroupDROConfig:
    """Group distributionally robust optimization, with the environments as groups."""

    lr: float = 1e-3
    weight_decay: float = 0.01
    max_epochs: int = 1000
    early_stopping_patience: int = 100
    group_dro_step_size: float = 0.1  # step size of the update of the group weights


@dataclass
class ExternalConfig:
    """A precomputed direction."""

    direction_path: str  # .pt file that holds one direction tensor
