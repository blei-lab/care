"""On-disk cache of extracted activations."""

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict

import torch

# Dataset settings that are part of the cache key. They determine which examples a split contains.
DATASET_KEY_FIELDS = (
    "train_size",
    "test_size",
    "train_distribution",
    "test_distribution",
    "path",
    "z_attributes",
    "max_seq_length",
)

# Constant entries of the cache key. They keep the keys equal to those of the caches written for the paper.
FIXED_KEY_ENTRIES = {"position": "last", "window_size": None, "extraction_max_length": 512}


def cache_path(
    cache_dir: str,
    *,
    model_name: str,
    layer: int,
    dataset_name: str,
    split: str,
    dataset_config: Dict[str, Any],
    model_dtype: str,
    seed: int,
) -> Path:
    """File that holds the activations of one dataset split for one model, layer, and data seed."""
    key = {
        "model": model_name,
        "layer": layer,
        "dataset": dataset_name,
        "split": split,
        "model_dtype": model_dtype,
        "seed": seed,
        "dataset_config": {field: dataset_config[field] for field in DATASET_KEY_FIELDS if field in dataset_config},
        **FIXED_KEY_ENTRIES,
    }
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
    return Path(cache_dir) / f"{digest}.pt"


def save(path: Path, tensors: Dict[str, torch.Tensor]) -> None:
    """Write ``tensors`` to ``path``.

    The file is written under a temporary name and then renamed, so that an interrupted run cannot
    leave a partial cache file behind.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    torch.save(tensors, temporary)
    os.replace(temporary, path)
