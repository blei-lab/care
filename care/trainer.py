"""Training loop for CARE."""

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader, TensorDataset

from care.losses import care_loss
from care.model import CAREModel

Data = Tuple[torch.Tensor, torch.Tensor, torch.Tensor]  # (activations [N, d], labels [N], envs [N])


@dataclass
class CAREConfig:
    """Hyperparameters of CARE. The loss weights are described in ``care/losses.py``."""

    # Objective
    joint_weight: float = 1.0
    env_signal_weight: float = 0.0
    regularizer: str = "none"  # "none" (CARE-Base), "vrex", "irm", or "groupdro"
    regularizer_weight: float = 0.0
    # Optimization (Adam)
    lr: float = 5e-4
    weight_decay: float = 0.01
    betas: Tuple[float, float] = (0.9, 0.999)
    num_epochs: int = 400
    batch_size: int = 64
    # Validation: accuracy is measured every ``eval_every`` epochs, and training stops early once
    # no validation accuracy has changed for ``patience`` epochs (None disables early stopping).
    eval_every: int = 5
    patience: Optional[int] = None


@torch.no_grad()
def accuracy(model: CAREModel, activations, labels, envs) -> Dict[str, float]:
    """Accuracy of CARE(S), of CARE(C), and of each residual alone, overall and per environment."""
    device = model.weight.device
    activations, labels, envs = activations.to(device), labels.to(device), envs.to(device)
    correct_shared = (model.logits(activations) > 0) == labels.bool()
    correct_combined = (model.logits(activations, envs) > 0) == labels.bool()
    residual_logits = (activations * model.residual_directions()[envs]).sum(dim=1)
    correct_residual = (residual_logits > 0) == labels.bool()

    metrics = {"shared": correct_shared.float().mean().item(), "combined": correct_combined.float().mean().item()}
    for e in torch.unique(envs).tolist():
        mask = envs == e
        metrics[f"shared_env{e}"] = correct_shared[mask].float().mean().item()
        metrics[f"combined_env{e}"] = correct_combined[mask].float().mean().item()
        metrics[f"residual_env{e}"] = correct_residual[mask].float().mean().item()
    return metrics


def train_care(
    model: CAREModel,
    train: Data,
    config: CAREConfig,
    *,
    val: Optional[Data] = None,
    seed: int = 0,
    callback: Optional[Callable[[int, CAREModel], None]] = None,
) -> List[Dict[str, float]]:
    """Train ``model`` on activations with concept labels and environment labels.

    Args:
        model: the CARE model to train (already on its device).
        train: activations [N, d], binary concept labels [N], environment indices [N].
        config: hyperparameters.
        val: optional validation data in the same format, used for monitoring and early stopping.
        seed: seed of the mini-batch order.
        callback: optional function called as ``callback(epoch, model)`` at the end of every epoch.

    Returns:
        One dict per epoch with the mean training losses and, on evaluation epochs, the
        validation accuracies (keys prefixed with ``val_``).
    """
    device = model.weight.device
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.lr, betas=tuple(config.betas), weight_decay=config.weight_decay
    )
    loader = DataLoader(
        TensorDataset(*train),
        batch_size=config.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(int(seed)),
    )

    history: List[Dict[str, float]] = []
    last_val: Optional[Dict[str, float]] = None
    epochs_unchanged = 0

    for epoch in range(config.num_epochs):
        model.train()
        sums: Dict[str, float] = {}
        num_batches = 0
        for activations, labels, envs in loader:
            activations, labels, envs = activations.to(device), labels.to(device), envs.to(device)
            optimizer.zero_grad()
            terms = care_loss(
                model(activations),
                labels,
                envs,
                joint_weight=config.joint_weight,
                env_signal_weight=config.env_signal_weight,
                regularizer=config.regularizer,
                regularizer_weight=config.regularizer_weight,
            )
            terms["total"].backward()
            optimizer.step()
            for name, value in terms.items():
                sums[name] = sums.get(name, 0.0) + value.item()
            num_batches += 1
        record = {name: value / num_batches for name, value in sums.items()}

        stop = False
        if val is not None and epoch % config.eval_every == 0:
            current = accuracy(model, *val)
            record.update({f"val_{name}": value for name, value in current.items()})
            if last_val is not None:
                unchanged = all(abs(current[name] - last_val[name]) < 1e-6 for name in current)
                epochs_unchanged = epochs_unchanged + config.eval_every if unchanged else 0
            last_val = current
            stop = config.patience is not None and epochs_unchanged >= config.patience

        history.append(record)
        if callback is not None:
            callback(epoch, model)
        if stop:
            break

    return history


def fit_care(
    activations: torch.Tensor,
    labels: torch.Tensor,
    envs: torch.Tensor,
    config: Optional[CAREConfig] = None,
    *,
    val: Optional[Data] = None,
    num_envs: Optional[int] = None,
    seed: int = 0,
    device: Optional[str] = None,
) -> CAREModel:
    """Initialize a CARE model and train it. Convenience wrapper around ``train_care``.

    Args:
        activations: [N, d] activations of the language model at one layer and token position.
        labels: [N] binary concept labels.
        envs: [N] environment index of each example, in ``range(num_envs)``.
        config: hyperparameters (defaults to CARE-Base).
        val: optional validation data ``(activations, labels, envs)``.
        num_envs: number of environments (defaults to ``envs.max() + 1``).
        seed: seeds the initialization and the mini-batch order.
        device: device to train on (defaults to the device of ``activations``).
    """
    config = config or CAREConfig()
    num_envs = int(envs.max()) + 1 if num_envs is None else num_envs
    torch.manual_seed(seed)
    model = CAREModel(activations.shape[1], num_envs, dtype=activations.dtype)
    model.to(device or activations.device)
    train_care(model, (activations, labels, envs), config, val=val, seed=seed)
    return model
