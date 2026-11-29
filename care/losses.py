"""CARE training objective.

The objective is a weighted sum of three terms:

    joint loss                 trains the shared direction and the residuals together: in each
                               environment e, classify with <x, w0> + <x, r_e> + b_C.
    environment signal loss    asks each residual to carry concept signal by itself in its own
                               environment: classify with <x, r_e> alone.
    invariance regularizer     optional penalty on the shared logit <x, w0> + b_S that asks the
                               shared direction to work equally well in every environment.
                               One of V-REx, IRM, or GroupDRO.

Every classification term is a binary cross-entropy. ``labels`` holds the concept label of each
example (0 or 1) and ``envs`` its environment index.
"""

from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

from care.model import CAREOutput

REGULARIZERS = ("none", "vrex", "irm", "groupdro")


def _per_env_mean_bce(logits_per_env: List[torch.Tensor], labels, envs) -> Optional[torch.Tensor]:
    """Average over environments of the BCE of head e on the examples of environment e.

    Environments with fewer than two examples in the batch are skipped. Returns None if that
    leaves no environment.
    """
    total, num_envs = 0.0, 0
    for e, logits in enumerate(logits_per_env):
        mask = envs == e
        if mask.sum() < 2:
            continue
        total = total + F.binary_cross_entropy_with_logits(logits[mask], labels[mask].float().reshape(-1, 1))
        num_envs += 1
    return total / num_envs if num_envs > 0 else None


def joint_loss(output: CAREOutput, labels, envs) -> Optional[torch.Tensor]:
    """Classification loss of the combined logit <x, w0> + <x, r_e> + b_C in each environment."""
    return _per_env_mean_bce(output.combined_logits, labels, envs)


def environment_signal_loss(output: CAREOutput, labels, envs) -> Optional[torch.Tensor]:
    """Classification loss of each residual alone, <x, r_e>, in its own environment."""
    return _per_env_mean_bce(output.residual_logits, labels, envs)


def _shared_risk_per_env(shared_logits, labels, envs) -> List[torch.Tensor]:
    """BCE of the shared logit in each environment present in the batch."""
    labels = labels.float().reshape(-1, 1)
    risks = []
    for e in torch.unique(envs):
        mask = envs == e
        if mask.sum() < 2:
            continue
        risks.append(F.binary_cross_entropy_with_logits(shared_logits[mask], labels[mask]))
    return risks


def vrex_penalty(shared_logits, labels, envs) -> torch.Tensor:
    """V-REx (Krueger et al., 2021): variance of the shared risk across environments."""
    risks = _shared_risk_per_env(shared_logits, labels, envs)
    if len(risks) < 2:
        return torch.tensor(0.0, device=shared_logits.device)
    return torch.var(torch.stack(risks))


def groupdro_penalty(shared_logits, labels, envs) -> torch.Tensor:
    """GroupDRO-style gap: worst-environment shared risk minus the mean shared risk."""
    risks = _shared_risk_per_env(shared_logits, labels, envs)
    if len(risks) < 2:
        return torch.tensor(0.0, device=shared_logits.device)
    risks = torch.stack(risks)
    return risks.max() - risks.mean()


def irm_penalty(shared_logits, labels, envs) -> torch.Tensor:
    """IRMv1 (Arjovsky et al., 2019): squared gradient of each environment's shared risk with
    respect to a fixed scalar classifier w = 1 placed on top of the shared logit."""
    logits = shared_logits.view(-1)
    labels = labels.float().view(-1)
    env_ids = torch.unique(envs)
    penalty = torch.zeros((), device=logits.device)
    for e in env_ids:
        mask = envs == e
        scale = torch.tensor(1.0, device=logits.device, dtype=logits.dtype, requires_grad=True)
        risk = F.binary_cross_entropy_with_logits(scale * logits[mask], labels[mask])
        grad = torch.autograd.grad(risk, scale, create_graph=True)[0]
        penalty = penalty + grad.pow(2)
    return penalty / env_ids.numel()


_PENALTIES = {"vrex": vrex_penalty, "irm": irm_penalty, "groupdro": groupdro_penalty}


def care_loss(
    output: CAREOutput,
    labels: torch.Tensor,
    envs: torch.Tensor,
    *,
    joint_weight: float = 1.0,
    env_signal_weight: float = 0.0,
    regularizer: str = "none",
    regularizer_weight: float = 0.0,
) -> Dict[str, torch.Tensor]:
    """Weighted CARE objective. Returns each active term and their weighted sum under "total"."""
    if regularizer not in REGULARIZERS:
        raise ValueError(f"Unknown regularizer {regularizer!r}; choose one of {REGULARIZERS}.")

    terms: Dict[str, torch.Tensor] = {}
    if regularizer != "none" and regularizer_weight > 0:
        terms["regularizer"] = _PENALTIES[regularizer](output.shared_logits, labels, envs)
    if joint_weight > 0:
        terms["joint"] = joint_loss(output, labels, envs)
    if env_signal_weight > 0:
        terms["env_signal"] = environment_signal_loss(output, labels, envs)

    weights = {"regularizer": regularizer_weight, "joint": joint_weight, "env_signal": env_signal_weight}
    terms = {name: value for name, value in terms.items() if value is not None}
    total = 0.0
    for name, value in terms.items():
        total = total + weights[name] * value
    terms["total"] = total
    return terms
