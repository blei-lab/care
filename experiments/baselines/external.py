"""A precomputed direction, used for the refusal direction of Arditi et al. (2024)."""

from pathlib import Path

import torch

from experiments.baselines.base import BaseMethod


class ExternalDirections(BaseMethod):
    """Loads a direction from ``config.direction_path``, a ``.pt`` file that holds one tensor with
    ``d_model`` entries, and scales it to unit norm. Its bias is zero."""

    def fit(self, train_loader, val_loader=None) -> None:
        path = Path(self.config.direction_path)
        if not path.exists():
            raise FileNotFoundError(f"Direction file not found: {path}")
        direction = torch.load(path, map_location="cpu").squeeze()

        acts = next(iter(train_loader))[0]
        if direction.shape != acts.shape[1:]:
            raise ValueError(f"Direction in {path} has shape {tuple(direction.shape)}, expected ({acts.shape[1]},)")
        direction = direction.to(acts.dtype)
        self.direction = direction / (direction.norm() + 1e-8)
        self.bias = torch.tensor(0.0)
