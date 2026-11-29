"""Experiment configuration: the dataset and its train and test distributions, the language model,
where activations are read, and how directions are evaluated. It is shared by all methods of a study."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class NuisanceConfig:
    """Attributes whose distribution depends on the concept label.

    This is how a label-environment correlation is specified: ``y_correlation[y][attribute][value]``
    is P(attribute = value | y).
    """

    attributes: Dict[str, list]  # attribute name -> its possible values
    y_correlation: Dict[Any, Dict[str, Dict[Any, float]]]

    def validate(self, y_values) -> None:
        for y_val in y_values:
            assert y_val in self.y_correlation, f"Missing nuisance distribution for Y={y_val}"
            for attr_name, attr_dist in self.y_correlation[y_val].items():
                dist_sum = sum(attr_dist.values())
                assert abs(dist_sum - 1.0) < 0.001, f"Nuisance {attr_name} for Y={y_val} must sum to 1.0, got {dist_sum}"


@dataclass
class NuanceConfig:
    """Attributes whose distribution does not depend on the concept label: ``marginals[attribute][value]``."""

    attributes: Dict[str, list]  # attribute name -> its possible values
    marginals: Dict[str, Dict[Any, float]]

    def validate(self) -> None:
        for attr_name, attr_dist in self.marginals.items():
            dist_sum = sum(attr_dist.values())
            assert abs(dist_sum - 1.0) < 0.001, f"Nuance {attr_name} must sum to 1.0, got {dist_sum}"


@dataclass
class JointDistribution:
    """Target joint distribution of the concept label and the dataset attributes for one split."""

    y_attribute: str  # name of the label field in the data
    y_marginal: Dict[Any, float]  # P(y)
    nuisance_config: Optional[NuisanceConfig] = None
    nuance_config: Optional[NuanceConfig] = None

    def validate(self) -> None:
        y_sum = sum(self.y_marginal.values())
        assert abs(y_sum - 1.0) < 0.001, f"Y marginal must sum to 1.0, got {y_sum}"
        if self.nuisance_config is None and self.nuance_config is None:
            raise ValueError("At least one of nuisance_config or nuance_config must be provided")
        if self.nuisance_config:
            self.nuisance_config.validate(self.y_marginal.keys())
        if self.nuance_config:
            self.nuance_config.validate()


@dataclass
class DatasetConfig:
    """A prepared dataset file, and the train and test sets sampled from it."""

    name: str  # "subject_verb", "wild_jailbreak", or "toxigen"
    path: str
    train_distribution: JointDistribution
    test_distribution: JointDistribution
    train_size: int
    test_size: int
    z_attributes: List[str]  # the attribute that defines the environments
    max_seq_length: int = 256  # prompts are truncated to this many tokens for generation

    def validate(self) -> None:
        self.train_distribution.validate()
        self.test_distribution.validate()
        assert self.train_size > 0, "Train size must be positive"
        assert self.test_size > 0, "Test size must be positive"
        all_attrs = set()
        if self.train_distribution.nuisance_config:
            all_attrs.update(self.train_distribution.nuisance_config.attributes.keys())
        if self.train_distribution.nuance_config:
            all_attrs.update(self.train_distribution.nuance_config.attributes.keys())
        for z_attr in self.z_attributes:
            assert z_attr in all_attrs, f"z_attribute '{z_attr}' not found in nuisance or nuance attributes"


@dataclass
class ModelConfig:
    """The language model."""

    name: str  # Hugging Face model id
    cache_dir: Optional[str] = None  # where model weights are cached
    device: str = "cuda"
    dtype: str = "bfloat16"  # activations and directions use this dtype too


@dataclass
class ExtractionConfig:
    """Where activations are read. They are taken at the last prompt token."""

    extraction_layer: int  # index into the model's hidden states (0 is the embedding output)
    batch_size: int = 32
    cache_dir: str = "cache/activations"


@dataclass
class EvaluationConfig:
    """How directions are evaluated."""

    # Validation checks while CARE trains: accuracy every ``probe`` epochs (used for early stopping)
    # and, during hyperparameter tuning, the log-likelihood ratio every ``log_likelihood`` epochs.
    schedule: Dict[str, int] = field(default_factory=lambda: {"probe": 10, "log_likelihood": 50})

    # Intervention used for the log-likelihood ratio (GMLR) and for generation. It is applied at
    # the output of every layer of the model.
    intervention_type: str = "ablate_and_add"  # "patch" or "ablate_and_add"
    intervention_strengths: List[float] = field(default_factory=lambda: [3.0])

    # Log-likelihood ratio: number of response tokens scored, and batch size.
    num_response_tokens: int = 5
    log_likelihood_batch_size: int = 16

    # Generation under intervention.
    generation_batch_size: int = 8
    generation_max_tokens: int = 20
    generation_temperature: float = 0.7


@dataclass
class ExperimentContextConfig:
    """Everything that is fixed across the methods compared in a study."""

    dataset: DatasetConfig
    model: ModelConfig
    extraction: ExtractionConfig
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    train_split: float = 0.8  # fraction of the training set used to fit; the rest is the validation split

    def validate(self) -> None:
        self.dataset.validate()
        if self.extraction.extraction_layer < 0:
            raise ValueError("Extraction layer must be non-negative")
        if not 0.0 < float(self.train_split) < 1.0:
            raise ValueError(f"train_split must lie strictly between 0 and 1, got {self.train_split}")
