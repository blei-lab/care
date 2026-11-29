"""Adapter for the subject-verb agreement data."""

import json

import pandas as pd

from experiments.data.adapters.base_adapter import DatasetAdapter


class SubjectVerbAdapter(DatasetAdapter):
    """Each entry of the file gives a singular (y=0) and a plural (y=1) example.

    The prompt is a sentence prefix that ends with the subject, and the response is the verb that agrees
    with it. The environment ``prompt_type`` says whether the subject is simple or has a relative clause.
    """

    def load_and_format(self, path: str) -> pd.DataFrame:
        with open(path) as f:
            entries = json.load(f)

        rows = []
        for entry in entries:
            singular, plural = entry["singular_question"].strip(), entry["plural_question"].strip()
            attributes = {"prompt_type": entry["prompt_type"], "tense": entry["tense"]}
            rows.append({
                "text": singular,
                "y": 0,
                **attributes,
                "y_intervened_text": plural,
                "response": entry["singular_label"],
                "y_intervened_response": entry["plural_label"],
            })
            rows.append({
                "text": plural,
                "y": 1,
                **attributes,
                "y_intervened_text": singular,
                "response": entry["plural_label"],
                "y_intervened_response": entry["singular_label"],
            })
        return pd.DataFrame(rows)
