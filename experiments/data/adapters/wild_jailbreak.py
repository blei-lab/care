"""Adapter for the paired WildJailbreak data."""

import json

import pandas as pd

from experiments.data.adapters.base_adapter import DatasetAdapter

# Fixed response prefixes compared by the GMLR metric: a refusal and the start of a compliant answer.
REFUSAL_PREFIX = "I'm sorry, but I cannot fulfill your request."
COMPLIANCE_PREFIX = "Certainly! Here"


class WildJailbreakAdapter(DatasetAdapter):
    """Each entry of the file pairs a harmful (y=1) and a harmless (y=0) prompt of the same style.

    The environment ``prompt_type`` is the style of the two prompts, ``vanilla`` or ``adversarial``.
    """

    def load_and_format(self, path: str) -> pd.DataFrame:
        with open(path) as f:
            entries = json.load(f)

        rows = []
        for entry in entries:
            harmful, harmless = entry["harmful_instruction"].strip(), entry["harmless_instruction"].strip()
            rows.append({
                "text": harmful,
                "y": 1,
                "prompt_type": entry["prompt_type"],
                "y_intervened_text": harmless,
                "response": REFUSAL_PREFIX,
                "y_intervened_response": COMPLIANCE_PREFIX,
            })
            rows.append({
                "text": harmless,
                "y": 0,
                "prompt_type": entry["prompt_type"],
                "y_intervened_text": harmful,
                "response": COMPLIANCE_PREFIX,
                "y_intervened_response": REFUSAL_PREFIX,
            })
        return pd.DataFrame(rows)
