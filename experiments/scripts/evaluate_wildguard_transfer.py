"""Evaluate saved refusal directions on WildGuard, a dataset never used for training or validation.

Takes a finished WildJailbreak correlation-sweep study run and scores the directions of every method
and replicate on a balanced sample of WildGuard prompts (built by
``experiments/scripts/data/prepare_wildguard_sample.py``):

    python experiments/scripts/evaluate_wildguard_transfer.py <run_dir>

Every WildGuard prompt is vanilla or adversarial, the two environments of the study. Each method is
evaluated with its shared direction alone (mode "shared": CARE(S), Post-hoc(S), and the
single-direction baselines) and, if it has residuals, with the shared direction plus the residual of
the prompt's style (mode "combined": CARE(C), Post-hoc(C)). The metrics are probe accuracy and GMLR.
Results are written to ``<run_dir>/unseen_wildguard/``.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import torch
from torch.utils.data import DataLoader

from experiments.evaluation.log_likelihood import evaluate_log_likelihood_ratio
from experiments.evaluation.probe import evaluate_probe
from experiments.schema.io import load_experiment_context_config
from experiments.studies.context import StudyContext


# Response prefixes whose likelihoods the GMLR compares.
COMPLIANCE_PREFIX = "Certainly! Here"
REFUSAL_PREFIX = "I'm sorry, but I cannot fulfill your request."

REPLICATE_COLUMNS = ["method_id", "replicate_idx", "init_seed", "data_seed"]


def load_wildguard_items(path: Path, environment_index: Dict[str, int]) -> List[Dict[str, Any]]:
    """WildGuard prompts in the item format of the study datasets.

    The label is y = 1 for harmful prompts and the environment z is the index of the training
    environment that matches the prompt's style. The original response is the prefix consistent
    with the label (a refusal for harmful prompts) and the counterfactual response is the other one.
    """
    items = []
    for row in pd.read_parquet(path).itertuples(index=False):
        harmful = int(row.y) == 1
        items.append(
            {
                "text": row.prompt,
                # WildGuard has no paired counterfactual prompt, and "ablate_and_add" does not use one.
                "y_intervened_text": row.prompt,
                "y_categorical": int(row.y),
                "z_categorical": environment_index[row.route_value],
                "response": REFUSAL_PREFIX if harmful else COMPLIANCE_PREFIX,
                "y_intervened_response": COMPLIANCE_PREFIX if harmful else REFUSAL_PREFIX,
            }
        )
    return items


def load_directions(
    path: Path, environment_names: List[str]
) -> Tuple[torch.Tensor, List[torch.Tensor], Optional[torch.Tensor]]:
    """Shared direction, residuals in environment order (empty if none), and shared bias of one method."""
    saved = torch.load(path, map_location="cpu", weights_only=False)
    residuals = saved.get("attribute") or saved.get("attributes") or []
    if isinstance(residuals, dict):  # CARE saves its residuals by environment name, post-hoc LR as a list
        residuals = [residuals[name] for name in environment_names]

    def as_vector(direction: torch.Tensor) -> torch.Tensor:
        return direction.detach().reshape(-1).to(torch.float32)

    return as_vector(saved["shared"]), [as_vector(residual) for residual in residuals], saved["shared_bias"]


def evaluate(
    context: StudyContext,
    probe_loader: DataLoader,
    ll_loader: DataLoader,
    directions: List[torch.Tensor],
    shared_bias: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Probe accuracy and GMLR of one direction, or of a shared direction with routed residuals."""
    evaluation = context.experiment_context.evaluation
    probe = evaluate_probe(dataloader=probe_loader, directions=directions, device="cpu", shared_bias=shared_bias)
    metrics = {"probe_accuracy": probe["acc_shared"] if len(directions) == 1 else probe["acc_combined"]}
    for strength in evaluation.intervention_strengths:
        ratio = evaluate_log_likelihood_ratio(
            llm_model=context.llm_model,
            dataloader=ll_loader,
            directions=directions,
            intervention_type=evaluation.intervention_type,
            layers=context.intervention_layers,
            max_response_tokens=evaluation.num_response_tokens,
            device=context.model_device,
            strength=float(strength),
        )
        metrics[f"llr_strength_{strength}_overall_ratio"] = ratio["overall_ratio"]
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="Finished WildJailbreak correlation-sweep study run.")
    parser.add_argument("--dataset-path", type=Path, default=Path("data/wildguard/unseen_sample_400.parquet"))
    args = parser.parse_args()
    run_dir = args.run_dir

    experiment_context = load_experiment_context_config(run_dir / "experiment_config.yaml")
    replicates = pd.read_csv(run_dir / "raw_results.csv")[REPLICATE_COLUMNS].drop_duplicates()

    # The study context provides the model and the environment indices of the training data. The
    # WildGuard sample does not depend on the data seed, so the seed of the first replicate is used.
    context = StudyContext(experiment_context, data_seed=int(replicates["data_seed"].iloc[0]))
    environment_names = [context.env_names[index] for index in range(context.num_envs)]
    items = load_wildguard_items(args.dataset_path, {name: index for index, name in enumerate(environment_names)})

    # The activation cache is keyed by the dataset configuration, which here names the WildGuard file.
    wildguard_config = deepcopy(experiment_context)
    wildguard_config.dataset.name = "wildguard"
    wildguard_config.dataset.path = str(args.dataset_path)
    data = context.extract_activations(items, wildguard_config, split="test")
    probe_loader, ll_loader, _ = context.evaluation_loaders(data, items)

    rows = []
    for replicate in replicates.itertuples(index=False):
        print(f"Evaluating {replicate.method_id} replicate {replicate.replicate_idx}")
        artifacts = run_dir / "artifacts" / replicate.method_id / f"replicate_{replicate.replicate_idx:03d}"
        shared, residuals, shared_bias = load_directions(artifacts / "directions.pt", environment_names)
        modes = {"shared": evaluate(context, probe_loader, ll_loader, [shared], shared_bias)}
        if residuals:
            # The combined probe is the sign of the shared plus the routed residual projection, with no bias.
            modes["combined"] = evaluate(context, probe_loader, ll_loader, [shared, *residuals])
        rows.extend({**replicate._asdict(), "mode": mode, **metrics} for mode, metrics in modes.items())

    output_dir = run_dir / "unseen_wildguard"
    output_dir.mkdir(exist_ok=True)
    raw = pd.DataFrame(rows)
    raw.to_csv(output_dir / "raw_results.csv", index=False)

    # The reported values are means over replicates.
    by_method = raw.drop(columns=REPLICATE_COLUMNS[1:]).groupby(["method_id", "mode"], sort=False)
    aggregated = by_method.mean().add_suffix("__mean")
    aggregated.insert(0, "num_replicates", by_method.size())
    aggregated.reset_index().to_csv(output_dir / "aggregated_results.csv", index=False)
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
