"""Helpers shared by the intervention-based evaluations."""

from typing import Any, Dict, Optional

import torch


def prepare_intervention_kwargs(
    intervention_type: str,
    *,
    strength: float,
    y_labels: Optional[torch.Tensor] = None,
    z_labels: Optional[torch.Tensor] = None,
    cf_acts: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Arguments that ``forward_with_intervention`` needs for one batch.

    "patch" uses the counterfactual activations, "ablate_and_add" uses the labels, and both use the
    environment labels to route each example to the residual of its environment.
    """
    kwargs: Dict[str, Any] = {"strength": strength}
    if z_labels is not None:
        kwargs["z_labels"] = z_labels
    if intervention_type == "patch":
        if cf_acts is None:
            raise ValueError("patch requires counterfactual activations")
        kwargs["counterfactual_acts"] = cf_acts
    elif intervention_type == "ablate_and_add":
        if y_labels is None:
            raise ValueError("ablate_and_add requires y_labels")
        kwargs["y_labels"] = y_labels
    else:
        raise ValueError(f"Unknown intervention type: {intervention_type}")
    return kwargs
