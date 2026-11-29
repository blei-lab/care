"""Interface of the dataset adapters."""

from abc import ABC, abstractmethod

import pandas as pd


class DatasetAdapter(ABC):
    """Turns a prepared data file into one row per example."""

    @abstractmethod
    def load_and_format(self, path: str) -> pd.DataFrame:
        """Load every example of the file at ``path``.

        The frame has the columns ``text`` (prompt), ``y`` (concept label), ``y_intervened_text`` (the
        paired prompt with the opposite label), ``response`` and ``y_intervened_response`` (the responses
        that go with the two labels), and one column per attribute named in the dataset configuration.
        """
