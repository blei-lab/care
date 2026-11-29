"""Shared context of a study.

A ``StudyContext`` holds everything that is common to all methods for one data seed: the language
model, the sampled train and test sets, their cached activations, the train/validation split, and
the data loaders used to fit and evaluate concept directions. An ``EvaluationContext`` holds the
loaders of one more test set (for example a shifted test distribution) for the same model.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Tuple

import torch
from torch.utils.data import DataLoader, TensorDataset

from experiments.schema.experiment import ExperimentContextConfig
from experiments.extraction.extractor import ActivationExtractor
from experiments.data.adapters.subject_verb import SubjectVerbAdapter
from experiments.data.adapters.toxigen import ToxigenAdapter
from experiments.data.adapters.wild_jailbreak import WildJailbreakAdapter
from experiments.data.dataset import GenericDataset
from experiments.evaluation.generation import prepare_generation_prompts
from experiments.evaluation.log_likelihood import prepare_tokenized_data
from experiments.studies.seeding import make_generator, seed_everything
from experiments.models.model_utils import get_model_class

ADAPTERS = {
    "subject_verb": SubjectVerbAdapter,
    "toxigen": ToxigenAdapter,
    "wild_jailbreak": WildJailbreakAdapter,
}

# Models whose prompts are wrapped in the tokenizer's chat template. Every other model, including
# Qwen2.5-7B-Instruct, receives the raw prompt text.
CHAT_TEMPLATE_MODELS = {"google/gemma-2b-it"}

# Batch size of the training loader handed to the baselines. Logistic regression takes mini-batch
# steps of this size; the other trained baselines take one full-batch step per epoch.
BASELINE_BATCH_SIZE = 256


def load_llm(model_config):
    """Load the language-model wrapper described by ``model_config``."""
    llm_model = get_model_class(model_config.name)(
        model_name=model_config.name,
        device=model_config.device,
        dtype=getattr(torch, model_config.dtype),
        cache_dir=model_config.cache_dir,
    )
    llm_model.is_instruction_tuned = model_config.name.lower() in CHAT_TEMPLATE_MODELS
    return llm_model


def stratified_train_val_split(
    y_labels: torch.Tensor,
    z_labels: torch.Tensor,
    train_split: float,
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Split indices into train and validation, stratified by (label, environment).

    Every (y, z) cell keeps at least one example in each split. The remaining validation slots are
    distributed in proportion to the cell sizes with the largest-remainder method.
    """
    y_labels = torch.as_tensor(y_labels)
    z_labels = torch.as_tensor(z_labels)

    n_samples = len(y_labels)
    n_train_target = int(n_samples * train_split)
    n_val_target = n_samples - n_train_target

    cells = defaultdict(list)
    for idx, (y_val, z_val) in enumerate(zip(y_labels.cpu().tolist(), z_labels.cpu().tolist())):
        cells[(int(y_val), int(z_val))].append(idx)
    keys = sorted(cells)

    if n_train_target < len(keys) or n_val_target < len(keys):
        raise ValueError("Too few examples to represent every (y, z) cell in both splits.")
    if any(len(indices) < 2 for indices in cells.values()):
        raise ValueError("Every (y, z) cell needs at least two examples for a stratified split.")

    generator = torch.Generator().manual_seed(seed)
    shuffled = {}
    for key in keys:
        indices = torch.tensor(cells[key], dtype=torch.long)
        shuffled[key] = indices[torch.randperm(len(indices), generator=generator)].tolist()

    # One validation example per cell, then the proportional share (rounded down) ...
    val_fraction = 1.0 - train_split
    extra, remainder, capacity = {}, {}, {}
    remaining = n_val_target - len(keys)
    for key in keys:
        ideal_extra = max(0.0, len(shuffled[key]) * val_fraction - 1.0)
        capacity[key] = len(shuffled[key]) - 2
        extra[key] = min(capacity[key], math.floor(ideal_extra))
        remainder[key] = ideal_extra - math.floor(ideal_extra)
        remaining -= extra[key]
    if remaining < 0:
        raise ValueError("Stratified split over-allocated validation examples.")

    # ... and the leftover slots go to the cells with the largest remainders.
    if remaining > 0:
        eligible = [key for key in keys if extra[key] < capacity[key]]
        eligible.sort(key=lambda key: (remainder[key], capacity[key] - extra[key], key), reverse=True)
        for key in eligible[:remaining]:
            extra[key] += 1
        remaining -= min(remaining, len(eligible))
    if remaining != 0:
        raise ValueError("Could not allocate all validation examples across (y, z) cells.")

    train_indices, val_indices = [], []
    for key in keys:
        val_count = 1 + extra[key]
        val_indices.extend(shuffled[key][:val_count])
        train_indices.extend(shuffled[key][val_count:])

    train_indices = torch.tensor(train_indices, dtype=torch.long)
    val_indices = torch.tensor(val_indices, dtype=torch.long)
    train_perm = torch.randperm(len(train_indices), generator=generator)
    val_perm = torch.randperm(len(val_indices), generator=generator)
    return train_indices[train_perm], val_indices[val_perm]


def build_fit_loaders(
    data: Dict[str, torch.Tensor],
    train_indices: torch.Tensor,
    val_indices: torch.Tensor,
    *,
    batch_size: int,
    shuffle_seed: int,
) -> Tuple[DataLoader, DataLoader]:
    """Loaders of (activation, label, environment) used to fit a method on the training split."""
    tensors = (data["activations"], data["y_labels"], data["z_labels"])
    train_dataset = TensorDataset(*(tensor[train_indices] for tensor in tensors))
    val_dataset = TensorDataset(*(tensor[val_indices] for tensor in tensors))
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, generator=make_generator(shuffle_seed)
    )
    val_loader = DataLoader(val_dataset, batch_size=len(val_dataset), shuffle=False)
    return train_loader, val_loader


def build_evaluation_loaders(
    data: Dict[str, torch.Tensor],
    dataset_items: List[Dict],
    *,
    tokenizer,
    is_instruction_tuned: bool,
    experiment_context: ExperimentContextConfig,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Loaders used to evaluate directions on one set of examples.

    Returns:
        probe_loader: one batch of (activation, label, environment), for probe accuracy.
        log_likelihood_loader: activations with the tokenized prompt followed by the original and
            the counterfactual response, for the log-likelihood ratio under intervention.
        generation_loader: activations with the tokenized prompt, for generation under intervention.
    """
    evaluation = experiment_context.evaluation
    activations, cf_activations = data["activations"], data["cf_activations"]
    y_labels, z_labels = data["y_labels"], data["z_labels"]

    probe_dataset = TensorDataset(activations, y_labels, z_labels)
    probe_loader = DataLoader(probe_dataset, batch_size=len(probe_dataset), shuffle=False)

    tokenized = prepare_tokenized_data(dataset_items, tokenizer, is_instruction_tuned, max_length=None)
    log_likelihood_dataset = TensorDataset(
        activations,
        cf_activations,
        tokenized.og_input_ids,
        tokenized.og_attention_mask,
        tokenized.cf_input_ids,
        tokenized.cf_attention_mask,
        tokenized.prompt_lengths,
        y_labels,
        z_labels,
    )
    log_likelihood_loader = DataLoader(
        log_likelihood_dataset, batch_size=evaluation.log_likelihood_batch_size, shuffle=False
    )

    generation_tokenized = prepare_generation_prompts(
        dataset_items,
        tokenizer,
        is_instruction_tuned,
        max_length=experiment_context.dataset.max_seq_length,
    )
    generation_dataset = TensorDataset(
        activations,
        cf_activations,
        generation_tokenized.input_ids,
        generation_tokenized.attention_mask,
        y_labels,
        z_labels,
    )
    generation_loader = DataLoader(
        generation_dataset, batch_size=evaluation.generation_batch_size, shuffle=False
    )
    return probe_loader, log_likelihood_loader, generation_loader


@dataclass
class EvaluationContext:
    """Model and loaders needed to evaluate directions on one set of examples."""

    llm_model: Any
    tokenizer: Any
    test_probe_loader: DataLoader
    test_ll_loader: DataLoader
    test_gen_loader: DataLoader
    intervention_layers: List[int]
    model_device: str


class StudyContext:
    """Model, data, activations, and loaders shared by all methods for one data seed."""

    def __init__(self, experiment_context: ExperimentContextConfig, *, data_seed: int) -> None:
        self.experiment_context = experiment_context
        self.data_seed = int(data_seed)
        seed_everything(self.data_seed)

        # Language model.
        model_config = experiment_context.model
        self.llm_model = load_llm(model_config)
        self.tokenizer = self.llm_model.tokenizer
        self.is_instruction_tuned = self.llm_model.is_instruction_tuned
        self.d_model = int(self.llm_model.d_model)
        self.dtype = getattr(torch, model_config.dtype)
        self.model_device = model_config.device
        self.intervention_layers = list(range(self.llm_model.n_layers))  # interventions edit every layer

        # Train and test sets, sampled to the configured (label, environment) distributions.
        dataset_config = experiment_context.dataset
        self.adapter = ADAPTERS[dataset_config.name.lower()]()
        self.train_dataset = GenericDataset(
            adapter=self.adapter, config=dataset_config, split="train", seed=self.data_seed
        )
        self.test_dataset = GenericDataset(
            adapter=self.adapter,
            config=dataset_config,
            split="test",
            exclude_datasets=[self.train_dataset],
            seed=self.data_seed,
        )
        self.z_vocab = self.train_dataset.z_vocab
        self.num_envs = len(self.z_vocab)
        self.env_names = {
            idx: "_".join(str(value) for value in values) for values, idx in self.z_vocab.items()
        }

        # Activations at the extraction layer (cached on disk).
        self.train_data = self.extract_activations(self.train_dataset, experiment_context, split="train")
        self.test_data = self.extract_activations(self.test_dataset, experiment_context, split="test")
        self.train_dataset_items = [self.train_dataset[i] for i in range(len(self.train_dataset))]
        self.test_dataset_items = [self.test_dataset[i] for i in range(len(self.test_dataset))]

        # Train/validation split of the training set, and the evaluation loaders.
        self.train_indices, self.val_indices = stratified_train_val_split(
            self.train_data["y_labels"],
            self.train_data["z_labels"],
            experiment_context.train_split,
            seed=self.data_seed,
        )
        self.test_probe_loader, self.test_ll_loader, self.test_gen_loader = self.evaluation_loaders(
            self.test_data, self.test_dataset_items
        )
        self._validation_context = None

    def extract_activations(self, dataset, experiment_context, *, split: str) -> Dict[str, torch.Tensor]:
        """Extract (or load from the cache) the activations of ``dataset``."""
        extractor = ActivationExtractor(
            model=self.llm_model.model,
            tokenizer=self.tokenizer,
            config=experiment_context.extraction,
            is_instruction_tuned=self.is_instruction_tuned,
        )
        return extractor.extract_dataset(
            dataset=dataset,
            layer=experiment_context.extraction.extraction_layer,
            model_name=experiment_context.model.name,
            dataset_name=experiment_context.dataset.name,
            split=split,
            dataset_config=asdict(experiment_context.dataset),
            model_dtype=experiment_context.model.dtype,
            seed=self.data_seed,
        )

    def evaluation_loaders(self, data, dataset_items):
        """Probe, log-likelihood, and generation loaders for one set of examples."""
        return build_evaluation_loaders(
            data,
            dataset_items,
            tokenizer=self.tokenizer,
            is_instruction_tuned=self.is_instruction_tuned,
            experiment_context=self.experiment_context,
        )

    def fit_loaders(self, *, batch_size: int, shuffle_seed: int, train_data=None):
        """Train and validation loaders of the training split (optionally with replaced labels)."""
        return build_fit_loaders(
            self.train_data if train_data is None else train_data,
            self.train_indices,
            self.val_indices,
            batch_size=batch_size,
            shuffle_seed=shuffle_seed,
        )

    def validation_context(self) -> EvaluationContext:
        """Evaluation context over the validation split, used to tune hyperparameters."""
        if self._validation_context is None:
            val_data = {
                key: self.train_data[key][self.val_indices]
                for key in ("activations", "cf_activations", "y_labels", "z_labels")
            }
            val_items = [self.train_dataset_items[i] for i in self.val_indices.tolist()]
            probe_loader, ll_loader, gen_loader = self.evaluation_loaders(val_data, val_items)
            self._validation_context = self._evaluation_context(probe_loader, ll_loader, gen_loader)
        return self._validation_context

    def shifted_test_context(self, experiment_context: ExperimentContextConfig) -> EvaluationContext:
        """Evaluation context for a test set sampled from a different test distribution.

        ``experiment_context`` is a copy of this study's configuration with a modified test
        distribution. The test set is resampled (excluding this seed's training examples) and its
        activations are extracted with the same model.
        """
        dataset_config = experiment_context.dataset
        train_dataset = GenericDataset(
            adapter=self.adapter, config=dataset_config, split="train", seed=self.data_seed
        )
        test_dataset = GenericDataset(
            adapter=self.adapter,
            config=dataset_config,
            split="test",
            exclude_datasets=[train_dataset],
            seed=self.data_seed,
        )
        test_data = self.extract_activations(test_dataset, experiment_context, split="test")
        test_items = [test_dataset[i] for i in range(len(test_dataset))]
        return self._evaluation_context(*self.evaluation_loaders(test_data, test_items))

    def _evaluation_context(self, probe_loader, ll_loader, gen_loader) -> EvaluationContext:
        return EvaluationContext(
            llm_model=self.llm_model,
            tokenizer=self.tokenizer,
            test_probe_loader=probe_loader,
            test_ll_loader=ll_loader,
            test_gen_loader=gen_loader,
            intervention_layers=list(self.intervention_layers),
            model_device=self.model_device,
        )
