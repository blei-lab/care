"""Probe accuracy of concept directions."""

from typing import Dict, List, Optional

import numpy as np
import torch
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader


def evaluate_probe(
    dataloader: DataLoader,
    directions: List[torch.Tensor],
    device: str = "cuda",
    shared_bias: Optional[torch.Tensor] = None,
    combined_bias: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Classification accuracy when directions are used as linear probes.

    ``directions[0]`` is the shared direction; ``directions[1 + e]``, if present, is the residual of
    environment ``e``. The loader yields ``(activations, y_labels, z_labels)``.

    Returns:
        ``acc_shared`` and ``acc_shared_z{e}``: accuracy of ``<x, shared> + shared_bias``, overall
            and within environment ``e``.
        ``acc_attr{e}`` and ``acc_attr{e}_matched``: accuracy of residual ``e`` alone, overall and
            within its own environment.
        ``acc_combined`` and ``acc_combined_z{e}``: accuracy of
            ``<x, shared> + <x, residual of the example's environment> + combined_bias``.
            With a single direction this is the shared probe.
    """
    if not isinstance(directions, list):
        raise ValueError("directions must be a list of tensors")

    # Accept [d] vectors and [d, k] matrices whose columns are directions.
    flat_directions = []
    for d in directions:
        if not torch.is_tensor(d):
            raise ValueError(f"Expected tensor in directions list, got {type(d)}")
        if d.dim() == 1 and d.numel() > 0:
            flat_directions.append(d)
        elif d.dim() == 2:
            for i in range(d.shape[1]):
                if d[:, i].numel() > 0:
                    flat_directions.append(d[:, i])
    if len(flat_directions) == 0:
        raise ValueError("No valid directions provided (all were empty)")

    directions = torch.stack([d.to(device) for d in flat_directions])  # [num_dirs, d_model]
    directions = directions / (directions.norm(dim=1, keepdim=True) + 1e-8)
    num_directions = directions.shape[0]

    def _prepare_bias(bias):
        if bias is None:
            return None
        if not torch.is_tensor(bias):
            bias = torch.tensor(bias)
        return bias.to(device).reshape(-1)

    shared_bias = _prepare_bias(shared_bias)
    combined_bias = _prepare_bias(combined_bias)

    all_projections = []
    all_labels = []
    all_z_labels = []
    for acts, y_labels, z_labels in dataloader:
        acts = acts.to(device)
        # Match the activations' dtype so that half-precision activations can be probed.
        projections = acts @ directions.to(dtype=acts.dtype).T  # [batch, num_dirs]
        all_projections.append(projections)
        all_labels.append(y_labels.to(device))
        if z_labels is not None:
            all_z_labels.append(z_labels.to(device))

    all_projections = torch.cat(all_projections, dim=0)  # [N, num_dirs]
    all_labels = torch.cat(all_labels, dim=0).cpu().numpy()  # [N]
    all_z_labels = torch.cat(all_z_labels, dim=0) if all_z_labels else None

    shared_bias_scalar = None
    if shared_bias is not None:
        shared_bias_scalar = shared_bias.to(dtype=all_projections.dtype)[0]
    combined_bias_scalar = None
    if combined_bias is not None:
        combined_bias_scalar = combined_bias.to(dtype=all_projections.dtype)[0]

    metrics = {}

    # Each direction used alone.
    for i in range(num_directions):
        if i == 0 and shared_bias_scalar is not None:
            logits = all_projections[:, i] + shared_bias_scalar
        else:
            logits = all_projections[:, i]
        preds = (logits > 0).cpu().numpy()
        name = "shared" if i == 0 else f"attr{i-1}"
        metrics[f"acc_{name}"] = accuracy_score(all_labels, preds)

        if all_z_labels is not None:
            z_labels_np = all_z_labels.cpu().numpy()
            if name == "shared":
                for z_val in np.unique(z_labels_np):
                    mask = z_labels_np == z_val
                    metrics[f"acc_{name}_z{int(z_val)}"] = accuracy_score(all_labels[mask], preds[mask])
            else:
                matched_mask = z_labels_np == i - 1
                if matched_mask.any():
                    metrics[f"acc_{name}_matched"] = accuracy_score(all_labels[matched_mask], preds[matched_mask])

    # Shared direction plus the residual of each example's environment.
    if num_directions > 1:
        if all_z_labels is not None:
            combined_logits = all_projections[:, 0].clone()
            if combined_bias_scalar is not None:
                combined_logits += combined_bias_scalar
            residual_indices = all_z_labels + 1  # environment e -> directions[1 + e]
            valid_mask = residual_indices < num_directions
            if valid_mask.any():
                sample_indices = torch.arange(len(all_projections), device=device)[valid_mask]
                combined_logits[valid_mask] += all_projections[sample_indices, residual_indices[valid_mask].long()]
        else:
            combined_logits = all_projections.sum(dim=1)
            if combined_bias_scalar is not None:
                combined_logits += combined_bias_scalar
    else:
        combined_logits = all_projections[:, 0]
        if shared_bias_scalar is not None:
            combined_logits += shared_bias_scalar
        elif combined_bias_scalar is not None:
            combined_logits += combined_bias_scalar

    combined_preds = (combined_logits > 0).cpu().numpy()
    metrics["acc_combined"] = accuracy_score(all_labels, combined_preds)
    if all_z_labels is not None:
        z_labels_np = all_z_labels.cpu().numpy()
        for z_val in np.unique(z_labels_np):
            mask = z_labels_np == z_val
            metrics[f"acc_combined_z{int(z_val)}"] = accuracy_score(all_labels[mask], combined_preds[mask])

    return metrics
