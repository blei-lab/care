"""Variance risk extrapolation (Krueger et al., 2021)."""

import torch
import torch.nn.functional as F

from experiments.baselines.base import BaseMethod, collect, normalize_probe, train_probe


class VarianceRiskExtrapolation(BaseMethod):
    """A linear probe trained on the mean of the environment losses plus their variance."""

    def fit(self, train_loader, val_loader=None) -> None:
        config = self.config
        torch.manual_seed(self.seed)
        train = collect(train_loader, self.device, torch.float32)
        val = None if val_loader is None else [collect(val_loader, self.device, torch.float32)]

        def loss_fn(logits, y, z, epoch):
            losses = torch.stack(
                [F.binary_cross_entropy_with_logits(logits[z == env], y[z == env]) for env in z.unique()]
            )
            weight = 1.0 if epoch < config.penalty_anneal_epochs else config.penalty_weight
            return losses.mean() + weight * losses.var(unbiased=False)

        w, b, self.training_summary = train_probe(
            [train],
            val,
            loss_fn,
            device=self.device,
            lr=config.lr,
            weight_decay=config.weight_decay,
            max_epochs=config.max_epochs,
            patience=config.early_stopping_patience,
            reset_optimizer_after=config.penalty_anneal_epochs,
        )
        self.direction, self.bias = normalize_probe(w.cpu(), b.cpu())
