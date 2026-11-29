"""Semi-synthetic swap-cost study: does CARE's decomposition reflect a known concept structure?

Known concept directions are planted on top of real activations. An example with concept label
``y`` in environment ``z`` has the activation

    x = shift_z + SIGNAL_SCALE * (2y - 1) * signal_z + noise,

where the noise is a row of the noise bank (GPT-2 layer-10 activations of the subject-verb
sentences, see ``build_noise_bank.py``), randomly projected to the study dimension, centered, and
RMS-normalized. The four regimes differ in the directions ``signal_z`` and ``shift_z`` (see
``regime_directions``). Every method is trained with P(z = y) = 0.95 and tested on the reversed
distribution, P(z = y) = 0.05.

For every seed, dimension, regime, and method the study records the probe accuracy on the reversed
test set. For the methods with one residual per environment, the accuracy uses the residual of each
example's true environment, and the study also records the accuracy with the residuals swapped
across the two environments. The swap cost is the difference between the two.

The full study takes about half an hour on one CPU core.

    python experiments/scripts/semisynthetic/study.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence, Tuple

import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from care import CAREConfig, fit_care
from experiments.baselines.configs import (
    DIMConfig,
    GroupDROConfig,
    IRMConfig,
    PosthocLRConfig,
    SimpleLRConfig,
    VREXConfig,
)
from experiments.baselines.dim import DifferenceInMeans
from experiments.baselines.group_dro import GroupDRO
from experiments.baselines.irm import InvariantRiskMinimization
from experiments.baselines.posthoc_lr import PosthocOrthogonalizedLR
from experiments.baselines.simple_lr import SimpleLogisticRegression
from experiments.baselines.vrex import VarianceRiskExtrapolation

D_MODELS = (128, 256, 512, 768)  # activation dimensions; the paper averages over them
NUM_SEEDS = 20
TRAIN_SIZE, TEST_SIZE = 600, 1000
CORRELATION = 0.95  # P(z = y) in the training set; the test set reverses it
SIGNAL_SCALE = 2.75  # size of the concept signal
SPURIOUS_SCALE = 2.0  # size of the environment shift that carries no concept signal
OPPOSING_COSINE = -0.8  # cosine between two directions that partially cancel each other
NUM_EPOCHS = 300  # every method is trained with full-batch Adam and no weight decay
LR = 0.05

# The index of a regime and the position of a method in METHODS enter the seed of each fit (see
# ``run_study``). The regime indices are those of the paper's runs.
REGIMES = {"shared_only": 0, "mixed": 2, "hard_mixed": 4, "environment_specific": 5}
CARE_REGULARIZERS = {"CARE-V-REx": "vrex", "CARE-IRM": "irm", "CARE-GroupDRO": "groupdro"}
_OPTIMIZATION = dict(lr=LR, weight_decay=0.0, max_epochs=NUM_EPOCHS)
BASELINES = {
    "LR": (SimpleLogisticRegression, SimpleLRConfig(**_OPTIMIZATION)),
    "Post-hoc LR": (
        PosthocOrthogonalizedLR,
        PosthocLRConfig(
            shared_lr=LR,
            shared_weight_decay=0.0,
            shared_max_epochs=NUM_EPOCHS,
            env_lr=LR,
            env_weight_decay=0.0,
            env_max_epochs=NUM_EPOCHS,
        ),
    ),
    "DIM": (DifferenceInMeans, DIMConfig()),
    "IRM": (InvariantRiskMinimization, IRMConfig(**_OPTIMIZATION)),
    "V-REx": (VarianceRiskExtrapolation, VREXConfig(**_OPTIMIZATION, penalty_weight=10.0, penalty_anneal_epochs=100)),
    "GroupDRO": (GroupDRO, GroupDROConfig(**_OPTIMIZATION)),
}
METHODS = (*CARE_REGULARIZERS, *BASELINES)

Directions = Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]  # shared [d], residuals [2, d] or None, bias


def load_noise(noise_bank_path: str, d_model: int) -> torch.Tensor:
    """Noise vectors [N, d_model]: the noise bank, randomly projected, centered, and RMS-normalized."""
    noise = torch.load(noise_bank_path, map_location="cpu")["raw_activations"].float()
    if d_model < noise.shape[1]:
        generator = torch.Generator().manual_seed(10_000 + d_model)
        projection, _ = torch.linalg.qr(torch.randn(noise.shape[1], d_model, generator=generator))
        noise = noise @ projection
    noise = noise - noise.mean(dim=0, keepdim=True)
    return noise / noise.pow(2).mean().sqrt()


def sample_directions(d_model: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Three random orthonormal directions: the shared direction and one direction per environment."""
    generator = torch.Generator().manual_seed(seed)
    basis, _ = torch.linalg.qr(torch.randn(d_model, 3, generator=generator))
    return basis[:, 0], basis[:, 1], basis[:, 2]


def _opposing(direction: torch.Tensor, orthogonal: torch.Tensor) -> torch.Tensor:
    """Unit vector with cosine OPPOSING_COSINE to ``direction``, in the plane of the two orthonormal inputs."""
    vector = OPPOSING_COSINE * direction + (1.0 - OPPOSING_COSINE**2) ** 0.5 * orthogonal
    return vector / (vector.norm() + 1e-8)


def regime_directions(regime: str, shared: torch.Tensor, env0: torch.Tensor, env1: torch.Tensor):
    """Concept signal and concept-free shift of each environment in one regime.

    Returns ``(signals, shifts)``, each a pair indexed by environment.

        shared_only            The concept lies along the shared direction in both environments.
                               Each environment is shifted along its own direction, which correlates
                               with the label in training but carries no concept signal.
        mixed                  The concept lies along the shared direction plus an environment-specific
                               direction orthogonal to it.
        hard_mixed             As in mixed, but the environment-specific deviation has cosine -0.8 with
                               the shared direction and partially cancels it.
        environment_specific   The concept lies along conflicting directions in the two environments;
                               the shared direction only carries the concept-free shift.
    """
    zero = torch.zeros_like(shared)
    # Environment-specific directions: orthogonal to the shared direction, cosine -0.8 with each other.
    specific = (env0, _opposing(env0, env1))
    if regime == "shared_only":
        return (shared, shared), (SPURIOUS_SCALE * env0, SPURIOUS_SCALE * env1)
    if regime == "mixed":
        return (shared + specific[0], shared + specific[1]), (zero, zero)
    if regime == "hard_mixed":
        return (shared + _opposing(shared, specific[0]), shared + _opposing(shared, specific[1])), (zero, zero)
    if regime == "environment_specific":
        return specific, (-SPURIOUS_SCALE * shared, SPURIOUS_SCALE * shared)
    raise ValueError(f"Unknown regime {regime!r}; choose one of {list(REGIMES)}.")


def sample_split(signals, shifts, noise: torch.Tensor, *, num_samples: int, reverse: bool, seed: int):
    """Sample activations x [N, d], concept labels y [N], and environments z [N].

    Labels are balanced. A fraction CORRELATION of the examples has z = y, or z != y if ``reverse``.
    """
    generator = torch.Generator().manual_seed(seed)
    majority = round(num_samples // 2 * CORRELATION)
    minority = num_samples // 2 - majority
    xs, ys, zs = [], [], []
    for y in (0, 1):
        for z in (0, 1):
            count = majority if (z == y) != reverse else minority
            mean = shifts[z] + SIGNAL_SCALE * (2 * y - 1) * signals[z]
            rows = torch.randint(len(noise), (count,), generator=generator)
            xs.append(mean + noise[rows])
            ys.append(torch.full((count,), y))
            zs.append(torch.full((count,), z))
    order = torch.randperm(num_samples, generator=generator)
    return torch.cat(xs)[order], torch.cat(ys)[order], torch.cat(zs)[order]


def fit_care_directions(method: str, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, seed: int) -> Directions:
    """Fit CARE with the regularizer of ``method`` and return the directions of CARE(C)."""
    config = CAREConfig(
        joint_weight=1.0,
        env_signal_weight=0.5,
        regularizer=CARE_REGULARIZERS[method],
        regularizer_weight=1.0,
        lr=LR,
        weight_decay=0.0,
        num_epochs=NUM_EPOCHS,
        batch_size=len(y),
    )
    model = fit_care(x, y, z, config, seed=seed)
    return model.shared_direction(), model.residual_directions(), model.combined_bias.detach()


def fit_baseline_directions(method: str, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, seed: int) -> Directions:
    """Fit a comparison method and return its direction(s)."""
    method_class, config = BASELINES[method]
    model = method_class(config, seed=seed)
    model.device = torch.device("cpu")  # the baselines default to the GPU when there is one
    model.fit(DataLoader(TensorDataset(x, y, z), batch_size=len(y)))
    directions = model.get_directions()
    residuals = torch.cat(directions["attributes"], dim=1).T if directions["attributes"] else None
    return directions["shared"].squeeze(1), residuals, directions["combined_bias"]


def probe_accuracy(x, y, z, shared, residuals, bias) -> float:
    """Accuracy of sign(<x, shared> + <x, residuals[z]> + bias); without residuals, of the shared direction."""
    logits = x @ shared + bias
    if residuals is not None:
        for env in (0, 1):
            logits[z == env] += x[z == env] @ residuals[env]
    return ((logits > 0) == y.bool()).float().mean().item()


def run_study(noise_bank_path: str, *, d_models: Sequence[int] = D_MODELS, num_seeds: int = NUM_SEEDS) -> pd.DataFrame:
    """Run every seed, dimension, regime, and method. Returns one row per fit."""
    torch.set_num_threads(1)
    rows = []
    for d_model in d_models:
        noise = load_noise(noise_bank_path, d_model)
        for regime, regime_index in REGIMES.items():
            print(f"d_model={d_model}, regime={regime}", flush=True)
            for seed in range(num_seeds):
                shared, env0, env1 = sample_directions(d_model, seed=10_000 + seed)
                signals, shifts = regime_directions(regime, shared, env0, env1)
                train = sample_split(signals, shifts, noise, num_samples=TRAIN_SIZE, reverse=False, seed=20_000 + seed)
                test = sample_split(signals, shifts, noise, num_samples=TEST_SIZE, reverse=True, seed=30_000 + seed)
                for method_index, method in enumerate(METHODS):
                    fit_seed = 40_000 + 1_000_000 * method_index + 1_000 * d_model + 100 * regime_index + seed
                    fit = fit_care_directions if method in CARE_REGULARIZERS else fit_baseline_directions
                    shared_direction, residuals, bias = fit(method, *train, seed=fit_seed)

                    row = {"d_model": d_model, "regime": regime, "seed": seed, "method": method}
                    row["accuracy"] = probe_accuracy(*test, shared_direction, residuals, bias)
                    if residuals is not None:
                        row["swap_accuracy"] = probe_accuracy(*test, shared_direction, residuals.flip(0), bias)
                        row["swap_cost"] = row["accuracy"] - row["swap_accuracy"]
                    rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the semi-synthetic swap-cost study.")
    parser.add_argument("--noise-bank", default="cache/activations/subject_verb_gpt2_l10_noise_bank.pt")
    parser.add_argument("--output", default="experiment_outputs/semisynthetic/results.csv")
    parser.add_argument("--d-models", type=int, nargs="+", default=list(D_MODELS))
    parser.add_argument("--num-seeds", type=int, default=NUM_SEEDS)
    args = parser.parse_args()

    results = run_study(args.noise_bank, d_models=args.d_models, num_seeds=args.num_seeds)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)
    print(f"Results saved to: {args.output}")


if __name__ == "__main__":
    main()
