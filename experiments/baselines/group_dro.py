"""Group distributionally robust optimization (Sagawa et al., 2020), with the environments as groups."""

import torch
import torch.nn.functional as F

from experiments.baselines.base import BaseMethod, collect, normalize_probe, train_probe


class GroupDRO(BaseMethod):
    """A linear probe trained on environment losses that are reweighted towards the worst environment."""

    def fit(self, train_loader, val_loader=None) -> None:
        config = self.config
        torch.manual_seed(self.seed)
        train = collect(train_loader, self.device, torch.float32)
        val = None if val_loader is None else [collect(val_loader, self.device, torch.float32)]

        groups = train[2].unique()
        weights = torch.full((len(groups),), 1.0 / len(groups), device=self.device, dtype=torch.float32)

        def loss_fn(logits, y, z, epoch):
            nonlocal weights
            losses = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
            group_losses = torch.stack([losses[z == group].mean() for group in groups])
            # Exponentiated-gradient step on the group weights, then the loss under the new weights.
            weights = torch.softmax(
                torch.log(weights + 1e-12) + config.group_dro_step_size * group_losses.detach(), dim=0
            )
            return torch.dot(group_losses, weights)

        w, b, self.training_summary = train_probe(
            [train],
            val,
            loss_fn,
            device=self.device,
            lr=config.lr,
            weight_decay=config.weight_decay,
            max_epochs=config.max_epochs,
            patience=config.early_stopping_patience,
        )
        self.direction, self.bias = normalize_probe(w.cpu(), b.cpu())
