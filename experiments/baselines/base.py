"""Shared parts of the baselines: the method interface and the training loop of a linear probe."""

from abc import ABC, abstractmethod
from typing import Callable, Dict, Iterable, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Activations [B, d], concept labels y [B], environments z [B].
Batch = Tuple[torch.Tensor, torch.Tensor, torch.Tensor]


class BaseMethod(ABC):
    """A method that extracts a concept direction from activations.

    ``seed`` sets the initialization of the methods that train. After ``fit``, a single-direction
    method holds its unit-norm ``direction`` [d] and its ``bias`` [1].
    """

    def __init__(self, config, seed: Optional[int] = None):
        self.config = config
        self.seed = seed
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.training_summary: Dict[str, object] = {}

    @abstractmethod
    def fit(self, train_loader: Iterable[Batch], val_loader: Optional[Iterable[Batch]] = None) -> None:
        """Fit the method. The methods that train use ``val_loader`` for early stopping."""

    def get_directions(self) -> Dict[str, object]:
        """Directions and biases in the format read by the evaluation code.

        ``shared`` is [d, 1] and ``attributes`` lists one [d, 1] residual per environment. A
        single-direction method has no residuals, and its combined bias is its shared bias.
        """
        return {
            "shared": self.direction.unsqueeze(1),
            "shared_bias": self.bias.clone(),
            "combined_bias": self.bias.clone(),
            "attributes": [],
        }


def collect(loader: Iterable[Batch], device, dtype: Optional[torch.dtype] = None) -> Batch:
    """Concatenate the batches of ``loader`` on ``device``; activations are cast to ``dtype`` if given."""
    acts, y, z = (torch.cat(tensors) for tensors in zip(*loader))
    return (
        acts.to(device=device, dtype=dtype),
        y.to(device=device, dtype=torch.float32),
        z.to(device=device, dtype=torch.long),
    )


def pooled_loss(logits: torch.Tensor, y: torch.Tensor, z: torch.Tensor, epoch: int) -> torch.Tensor:
    """Binary cross-entropy over all examples, ignoring their environments."""
    return F.binary_cross_entropy_with_logits(logits, y)


def normalize_probe(w: torch.Tensor, b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Scale ``w`` to unit norm and ``b`` by the same factor, which keeps the decision boundary."""
    norm = w.norm() + 1e-8
    return w / norm, b / norm


def midpoint_bias(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Bias [1] that puts the decision boundary halfway between the mean logits of the two classes."""
    return (-(logits[y == 0].mean() + logits[y == 1].mean()) / 2).reshape(1)


def probe_accuracy(batches: Iterable[Batch], w: torch.Tensor, b: torch.Tensor) -> float:
    """Fraction of examples whose label matches the sign of the logit ``<w, x> + b``."""
    correct = total = 0
    with torch.no_grad():
        for acts, y, _ in batches:
            predictions = (acts.to(w.device) @ w + b > 0).float()
            correct += (predictions == y.to(w.device).float()).sum().item()
            total += len(y)
    return correct / total


def train_probe(
    train_batches: Iterable[Batch],
    val_batches: Optional[Iterable[Batch]],
    loss_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, int], torch.Tensor],
    *,
    device,
    lr: float,
    weight_decay: float,
    max_epochs: int,
    patience: int,
    l2_reg: float = 0.0,
    reset_optimizer_after: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, object]]:
    """Train a linear probe ``logit = <w, x> + b`` with Adam.

    ``train_batches`` and ``val_batches`` are iterated once per epoch. Each is a ``DataLoader`` or a
    list holding a whole split as one batch. ``loss_fn(logits, y, z, epoch)`` is the objective of
    the method on one batch, to which ``l2_reg * ||w||^2`` is added. Adam is created anew after
    epoch ``reset_optimizer_after``.

    With ``val_batches``, the validation accuracy is computed after every epoch. Training stops
    once it has not improved for ``patience`` epochs and the best parameters are restored. A run
    that reaches ``max_epochs`` keeps the parameters of its last epoch.

    Returns ``w`` [d] and ``b`` [1], not normalized, and a summary of how training ended.
    """
    # One batch gives the dimension and dtype of the activations. Drawing it from a shuffling
    # ``DataLoader`` also advances the loader's generator, as in the paper's runs.
    sample = next(iter(train_batches))[0]
    w = torch.empty(sample.shape[1], 1, device=device, dtype=sample.dtype)
    nn.init.xavier_normal_(w)
    w = nn.Parameter(w.squeeze(1))
    b = nn.Parameter(torch.zeros(1, device=device, dtype=sample.dtype))

    def new_optimizer():
        return torch.optim.Adam([w, b], lr=lr, weight_decay=weight_decay)

    optimizer = new_optimizer()
    best_accuracy, best_w, best_b, stale_epochs = 0.0, w.data.clone(), b.data.clone(), 0
    summary = {"termination_reason": "max_epochs", "trained_epochs": max_epochs, "configured_max_epochs": max_epochs}

    for epoch in range(max_epochs):
        for acts, y, z in train_batches:
            acts, y, z = acts.to(device), y.to(device).float(), z.to(device)
            loss = loss_fn(acts @ w + b, y, z, epoch)
            if l2_reg:
                loss = loss + l2_reg * w.norm() ** 2
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if epoch == reset_optimizer_after:
            optimizer = new_optimizer()
        if val_batches is None:
            continue

        accuracy = probe_accuracy(val_batches, w, b)
        if accuracy > best_accuracy:
            best_accuracy, best_w, best_b, stale_epochs = accuracy, w.data.clone(), b.data.clone(), 0
        else:
            stale_epochs += 1
        if stale_epochs >= patience:
            w.data, b.data = best_w, best_b
            summary.update(termination_reason="early_stopping", trained_epochs=epoch + 1)
            break

    return w.detach(), b.detach(), summary
