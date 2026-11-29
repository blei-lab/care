"""Sample a dataset to a target joint distribution of the concept label and the example attributes.

A ``JointDistribution`` gives the marginal of the concept label ``y``, the distribution of the attributes
that are correlated with the label (``nuisance_config``, for example the prompt style at correlation rho),
and the distribution of the attributes that are independent of the label (``nuance_config``, for example
the ToxiGen target group). A cell is one combination of the label and all of these attributes.
"""

import math
from itertools import product
from typing import Any, Dict, Tuple

import pandas as pd

from experiments.schema.experiment import JointDistribution


def sample_to_distribution(
    data: pd.DataFrame, distribution: JointDistribution, sample_size: int, seed: int
) -> pd.DataFrame:
    """Sample about ``sample_size`` rows of ``data`` so that the cell sizes follow ``distribution``.

    A cell with fewer rows than its target contributes every row it has, so the sample can be smaller than
    ``sample_size``. The result is shuffled.
    """
    columns = [distribution.y_attribute]
    for config in (distribution.nuisance_config, distribution.nuance_config):
        if config is not None:
            columns.extend(config.attributes)
    cells = {cell: rows for cell, rows in data.groupby(columns)}
    targets = _integer_targets(_ideal_targets(distribution, sample_size), sample_size, cells)

    samples = []
    for cell, target in targets.items():
        count = min(target, len(cells[cell])) if cell in cells else 0
        if count < target:
            print(f"Only {count} of {target} examples available for {dict(zip(columns, cell))}")
        if count:
            samples.append(cells[cell].sample(n=count, random_state=seed))
    return pd.concat(samples, ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)


def _ideal_targets(distribution: JointDistribution, total: int) -> Dict[Tuple, float]:
    """Fractional size of each cell: ``total * p(y) * p(nuisance | y) * p(nuance)``."""
    nuisance, nuance = distribution.nuisance_config, distribution.nuance_config
    nuance_probs = _joint({name: nuance.marginals[name] for name in nuance.attributes} if nuance else {})
    ideal = {}
    for y, y_prob in distribution.y_marginal.items():
        nuisance_probs = _joint(
            {name: nuisance.y_correlation[y][name] for name in nuisance.attributes} if nuisance else {}
        )
        for nuisance_values, nuisance_prob in nuisance_probs.items():
            for nuance_values, nuance_prob in nuance_probs.items():
                ideal[(y,) + nuisance_values + nuance_values] = y_prob * total * nuisance_prob * nuance_prob
    return ideal


def _joint(distributions: Dict[str, Dict[Any, float]]) -> Dict[Tuple, float]:
    """Joint distribution of independent attributes, keyed by the tuple of their values."""
    joint = {}
    for values in product(*distributions.values()):
        prob = 1.0
        for attribute_distribution, value in zip(distributions.values(), values):
            prob *= attribute_distribution[value]
        joint[values] = prob
    return joint


def _integer_targets(
    ideal: Dict[Tuple, float], total: int, cells: Dict[Tuple, pd.DataFrame]
) -> Dict[Tuple, int]:
    """Round the cell sizes down, then give the remaining examples to the cells with the largest remainders.

    Only cells that still have unused rows receive an extra example; ties go to the first cell.
    """
    targets = {cell: math.floor(size) for cell, size in ideal.items()}
    remainders = {cell: ideal[cell] - targets[cell] for cell in ideal}
    for _ in range(total - sum(targets.values())):
        eligible = [cell for cell in remainders if cell in cells and targets[cell] < len(cells[cell])]
        if not eligible:
            break
        cell = max(eligible, key=remainders.get)
        targets[cell] += 1
        remainders[cell] = 0
    return {cell: target for cell, target in targets.items() if target > 0}
