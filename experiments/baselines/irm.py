"""Invariant risk minimization (Arjovsky et al., 2019)."""

import torch
import torch.nn.functional as F

from experiments.baselines.base import BaseMethod, collect, normalize_probe, train_probe


def irm_penalty(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """IRMv1 penalty of one environment.

    The penalty is the squared gradient of the loss with respect to a scale that multiplies the
    logits. It is estimated by the product of the gradients on two halves of the examples (even
    and odd positions), or by the square of the gradient if there is a single example.
    """
    scale = torch.tensor(1.0, device=logits.device, dtype=logits.dtype, requires_grad=True)

    def scale_gradient(part: slice) -> torch.Tensor:
        loss = F.binary_cross_entropy_with_logits(logits[part] * scale, y[part])
        return torch.autograd.grad(loss, [scale], create_graph=True)[0]

    if logits.numel() < 2:
        return scale_gradient(slice(None)) ** 2
    return scale_gradient(slice(0, None, 2)) * scale_gradient(slice(1, None, 2))


class InvariantRiskMinimization(BaseMethod):
    """A linear probe trained on the mean environment loss plus the mean IRMv1 penalty."""

    def fit(self, train_loader, val_loader=None) -> None:
        config = self.config
        torch.manual_seed(self.seed)
        train = collect(train_loader, self.device, torch.float32)
        val = None if val_loader is None else [collect(val_loader, self.device, torch.float32)]

        def loss_fn(logits, y, z, epoch):
            losses, penalties = [], []
            for env in z.unique():
                env_logits, env_y = logits[z == env], y[z == env]
                losses.append(F.binary_cross_entropy_with_logits(env_logits, env_y))
                penalties.append(irm_penalty(env_logits, env_y))
            weight = 1.0 if epoch < config.penalty_anneal_epochs else config.penalty_weight
            loss = torch.stack(losses).mean() + weight * torch.stack(penalties).mean()
            # As in the reference implementation, rescale the loss once the penalty weight is large.
            return loss / weight if weight > 1.0 else loss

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
