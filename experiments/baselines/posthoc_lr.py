"""Post-hoc orthogonalized logistic regression."""

import torch

from experiments.baselines.base import (
    BaseMethod,
    collect,
    midpoint_bias,
    normalize_probe,
    pooled_loss,
    train_probe,
)


class PosthocOrthogonalizedLR(BaseMethod):
    """Two-stage baseline with the shared-plus-residual form of CARE.

    Stage one fits a logistic regression on the pooled data; its unit-norm direction is the shared
    direction. Stage two fits one logistic regression per environment and keeps, as the residual of
    that environment, the unit-norm part of its direction that is orthogonal to the shared one.
    """

    def fit(self, train_loader, val_loader=None) -> None:
        config = self.config
        # The paper's runs drew one batch before collecting the data. The batch is unused, but drawing
        # it advances the generator that shuffles ``train_loader`` and so sets the order of the rows
        # collected below, on which the floating-point results depend.
        next(iter(train_loader))
        acts, y, z = collect(train_loader, self.device)
        val = None if val_loader is None else collect(val_loader, self.device)

        def fit_probe(train_set, val_set, lr, weight_decay, max_epochs):
            w, b, summary = train_probe(
                [train_set],
                None if val_set is None else [val_set],
                pooled_loss,
                device=self.device,
                lr=lr,
                weight_decay=weight_decay,
                max_epochs=max_epochs,
                patience=config.early_stopping_patience,
            )
            return (*normalize_probe(w, b), summary)

        torch.manual_seed(self.seed)
        shared, shared_bias, summary = fit_probe(
            (acts, y, z), val, config.shared_lr, config.shared_weight_decay, config.shared_max_epochs
        )
        summaries = [summary]

        envs = z.unique()
        residuals = []
        for env in envs:
            torch.manual_seed(self.seed + env.item() + 1)  # a separate initialization per environment
            env_train = tuple(tensor[z == env] for tensor in (acts, y, z))
            env_val = None if val is None else tuple(tensor[val[2] == env] for tensor in val)
            direction, _, summary = fit_probe(
                env_train, env_val, config.env_lr, config.env_weight_decay, config.env_max_epochs
            )
            residual = direction - (direction @ shared) * shared
            residual = residual / residual.norm() if residual.norm() > 1e-8 else torch.zeros_like(residual)
            residuals.append(residual)
            summaries.append(summary)

        # One bias for the combined predictor: shared logit plus the residual logit of each example's
        # environment.
        combined_logits = acts @ shared
        for env, residual in zip(envs, residuals):
            combined_logits[z == env] += acts[z == env] @ residual

        self.direction, self.bias = shared.cpu(), shared_bias.cpu()
        self.residuals = [residual.cpu() for residual in residuals]
        self.combined_bias = midpoint_bias(combined_logits, y).cpu()

        reasons = {summary["termination_reason"] for summary in summaries}
        self.training_summary = {
            "termination_reason": reasons.pop() if len(reasons) == 1 else "mixed",
            "trained_epochs": max(summary["trained_epochs"] for summary in summaries),
            "configured_max_epochs": max(config.shared_max_epochs, config.env_max_epochs),
        }

    def get_directions(self):
        return {
            **super().get_directions(),
            "combined_bias": self.combined_bias.clone(),
            "attributes": [residual.unsqueeze(1) for residual in self.residuals],
        }
