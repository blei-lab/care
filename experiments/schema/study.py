"""Study configuration: which experiment and methods to run, with how many seeds, and where to write."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

# The parameters each kind of study requires under ``params``.
REQUIRED_PARAMS = {
    "correlation_sweep": ("train_correlation", "test_correlations"),
    "multi_environment_sweep": ("sweep_spec_path",),
    "label_noise": ("method_id", "kappas"),
    "method_tuning": (),
}


@dataclass
class ReplicationConfig:
    """Seeds of a study.

    The data (sampling of the train and test sets, and the train/validation split) uses
    ``data_seed``. Every method is fit ``num_seeds`` times, with initialization seeds
    0, ..., ``num_seeds - 1``.
    """

    data_seed: int = 42
    num_seeds: int = 1


@dataclass
class StudyOutputConfig:
    """A run is written to ``<output_dir>/<name>_<timestamp>``."""

    output_dir: str = "experiment_outputs"
    name: Optional[str] = None


@dataclass
class StudyConfig:
    """One study: a kind, the experiment and methods configs it runs, and kind-specific ``params``."""

    kind: str
    experiment_config: str
    methods_config: str
    replication: ReplicationConfig = field(default_factory=ReplicationConfig)
    output: StudyOutputConfig = field(default_factory=StudyOutputConfig)
    params: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.kind not in REQUIRED_PARAMS:
            raise ValueError(f"Unknown study kind {self.kind!r}; expected one of {sorted(REQUIRED_PARAMS)}.")
        missing = [name for name in REQUIRED_PARAMS[self.kind] if name not in self.params]
        if missing:
            raise ValueError(f"A {self.kind} study requires params: {missing}")
        if self.replication.num_seeds <= 0:
            raise ValueError("replication.num_seeds must be positive")
        if self.kind == "label_noise":
            kappas = [float(kappa) for kappa in self.params["kappas"]]
            if not kappas or any(kappa < 0.0 or kappa > 1.0 for kappa in kappas):
                raise ValueError(f"label_noise params.kappas must be fractions in [0, 1], got {kappas}")
