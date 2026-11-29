"""Logistic regression."""

import torch

from experiments.baselines.base import BaseMethod, normalize_probe, pooled_loss, train_probe


class SimpleLogisticRegression(BaseMethod):
    """A linear probe trained on mini-batches of the pooled data; it ignores the environments."""

    def fit(self, train_loader, val_loader=None) -> None:
        config = self.config
        torch.manual_seed(self.seed)
        w, b, self.training_summary = train_probe(
            train_loader,
            val_loader,
            pooled_loss,
            device=self.device,
            lr=config.lr,
            weight_decay=config.weight_decay,
            max_epochs=config.max_epochs,
            patience=config.early_stopping_patience,
            l2_reg=config.l2_reg,
        )
        self.direction, self.bias = normalize_probe(w.cpu(), b.cpu())
