"""Deterministic seeding helpers for study runs."""

from __future__ import annotations

import os
import random
from typing import Optional

import numpy as np
import torch


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and Torch.

    The repository mixes model init, dataset sampling, and dataloader shuffling
    across multiple modules. Centralizing the seed setup makes those paths
    materially easier to reason about.
    """

    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except TypeError:
            torch.use_deterministic_algorithms(True)


def make_generator(seed: Optional[int]) -> Optional[torch.Generator]:
    """Create a Torch generator seeded for deterministic loader shuffling."""

    if seed is None:
        return None
    return torch.Generator().manual_seed(int(seed))
