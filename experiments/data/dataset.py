"""Train and test sets sampled from a prepared data file."""

from typing import Any, Dict, Sequence

from torch.utils.data import Dataset

from experiments.data.adapters.base_adapter import DatasetAdapter
from experiments.data.balancer import sample_to_distribution
from experiments.schema.experiment import DatasetConfig


class GenericDataset(Dataset):
    """One split of a dataset, sampled to the configured distribution of labels and environments.

    Each item is a dict with the prompt (``text``), its counterfactual (``y_intervened_text``), the index
    of the concept label ``y`` (``y_categorical``), the index of the environment ``z`` (``z_categorical``),
    and the two responses compared by the GMLR metric (``response``, ``y_intervened_response``).
    """

    def __init__(
        self,
        adapter: DatasetAdapter,
        config: DatasetConfig,
        split: str,
        seed: int,
        exclude_datasets: Sequence["GenericDataset"] = (),
    ):
        """Sample the ``"train"`` or ``"test"`` split, leaving out the prompts of ``exclude_datasets``."""
        distribution = config.train_distribution if split == "train" else config.test_distribution
        sample_size = config.train_size if split == "train" else config.test_size

        data = adapter.load_and_format(config.path)
        for other in exclude_datasets:
            data = data[~data["text"].isin(other.data["text"])]

        # The train split is sampled with ``seed`` and the test split with ``seed + 1``.
        self.data = sample_to_distribution(
            data, distribution, sample_size, seed=seed + (0 if split == "train" else 1)
        )
        print(f"{config.name} {split} set: {len(self.data)} examples")

        self.y_attribute = distribution.y_attribute
        self.y_vocab = {value: index for index, value in enumerate(sorted(distribution.y_marginal))}
        # Environments are indexed in sorted order of the attribute values present in this split.
        self.z_attributes = list(config.z_attributes)
        environments = sorted(self.data[self.z_attributes].drop_duplicates().values.tolist())
        self.z_vocab = {tuple(values): index for index, values in enumerate(environments)}

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.data.iloc[idx]
        item = {
            "text": row["text"],
            "y_categorical": self.y_vocab[row[self.y_attribute]],
            "y_intervened_text": row["y_intervened_text"],
            "z_categorical": self.z_vocab[tuple(row[name] for name in self.z_attributes)],
            "response": row["response"],
            "y_intervened_response": row["y_intervened_response"],
        }
        # Prompts that replace ``text`` in the GMLR and generation evaluations (ToxiGen only).
        for key in ("ll_prompt_text", "generation_prompt_text"):
            if key in row.index:
                item[key] = row[key]
        return item
