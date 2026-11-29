"""The CARE model: a shared concept direction plus one orthogonal residual per environment."""

from typing import List, NamedTuple, Optional

import torch
import torch.nn as nn

EPS = 1e-8


class CAREOutput(NamedTuple):
    """Logits produced by one forward pass. Lists are indexed by environment."""

    shared_logits: torch.Tensor  # [batch, 1]  <x, w0> + b_S
    combined_logits: List[torch.Tensor]  # each [batch, 1]  <x, w0> + <x, r_e> + b_C
    residual_logits: List[torch.Tensor]  # each [batch, 1]  <x, r_e>


class CAREModel(nn.Module):
    """Concept directions for a binary concept observed in ``num_envs`` environments.

    The model holds a shared direction ``w0``, used in every environment, and one residual
    direction ``r_e`` per environment. Each residual is orthogonal to ``w0`` and every direction
    has unit norm. The two inference modes of the paper are

        CARE(S):  logit(x)    = <x, w0> + b_S              (shared direction only)
        CARE(C):  logit(x, e) = <x, w0> + <x, r_e> + b_C   (shared + residual of environment e)

    Args:
        d_model: dimension of the activations.
        num_envs: number of training environments.
        dtype: parameter dtype; use the dtype of the activations.
    """

    def __init__(self, d_model: int, num_envs: int, dtype: torch.dtype = torch.float32):
        super().__init__()
        self.d_model = d_model
        self.num_envs = num_envs

        # Column 0 parameterizes the shared direction; column 1 + e parameterizes the residual of
        # environment e. Orthogonal initialization requires float32, so we initialize and then cast.
        weight = torch.empty(d_model, 1 + num_envs, dtype=torch.float32)
        nn.init.orthogonal_(weight)
        self.weight = nn.Parameter(weight.to(dtype))
        self.shared_bias = nn.Parameter(torch.zeros(1, dtype=dtype))  # b_S
        self.combined_bias = nn.Parameter(torch.zeros(1, dtype=dtype))  # b_C

    def _directions(self):
        """Return the unit-norm shared direction [d, 1] and the list of residuals, each [d, 1]."""
        shared_raw = self.weight[:, :1]
        shared = shared_raw / (shared_raw.norm(dim=0, keepdim=True) + EPS)

        residuals = []
        for e in range(self.num_envs):
            raw = self.weight[:, 1 + e : 2 + e]
            # Remove the component along the shared direction (Gram-Schmidt), then normalize.
            coeff = (raw.T @ shared_raw) / (shared_raw.T @ shared_raw + EPS)
            orthogonal = raw - shared_raw @ coeff.T
            residuals.append(orthogonal / (orthogonal.norm(dim=0, keepdim=True) + EPS))
        return shared, residuals

    def forward(self, x: torch.Tensor) -> CAREOutput:
        """Compute the logits of every head for activations ``x`` of shape [batch, d_model]."""
        shared, residuals = self._directions()
        shared_logits = x @ shared + self.shared_bias
        combined_logits = [x @ shared + x @ r + self.combined_bias for r in residuals]
        residual_logits = [x @ r for r in residuals]
        return CAREOutput(shared_logits, combined_logits, residual_logits)

    @torch.no_grad()
    def shared_direction(self) -> torch.Tensor:
        """The shared direction ``w0``, shape [d_model]."""
        return self._directions()[0].squeeze(1)

    @torch.no_grad()
    def residual_directions(self) -> torch.Tensor:
        """The residual directions ``r_e``, shape [num_envs, d_model]."""
        return torch.cat(self._directions()[1], dim=1).T

    @torch.no_grad()
    def logits(self, x: torch.Tensor, envs: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Concept logits for activations ``x`` of shape [batch, d_model].

        Without ``envs`` this is CARE(S). With ``envs`` (environment index of each example,
        shape [batch]) this is CARE(C): each example also uses the residual of its environment.
        """
        shared_projection = x @ self.shared_direction()
        if envs is None:
            return shared_projection + self.shared_bias
        residual_projection = (x * self.residual_directions()[envs]).sum(dim=1)
        return shared_projection + residual_projection + self.combined_bias
