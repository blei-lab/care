"""Build the subject-verb agreement data from a list of nouns.

Each entry is a sentence prefix in a singular and a plural version, together with the verb that agrees
with each version ("is"/"are" in the present tense, "was"/"were" in the past tense). The prefix is either
simple ("The {noun} ") or contains a relative clause ("The {noun} that the {person} {verb}"). The output
has the same number of entries for every combination of tense, prefix type, and noun type.

Usage: python experiments/scripts/data/create_subject_verb_dataset.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

NOUNS_PATH = Path(__file__).with_name("subject_verb_nouns.json")
OUTPUT_PATH = Path("data/subject_verb/balanced_dataset.json")

NOUN_TYPES = ["animals", "people", "nature_and_environment", "places"]
PREFIXES = {"present": "The %s", "past": "a long time ago, the %s"}
LABELS = {"present": ("is", "are"), "past": ("was", "were")}
# Verb of the relative clause, by the type of the subject noun: past tense, then present tense after a
# singular person and after a plural person.
CLAUSE_VERBS = {
    "people": ("visited", "visits", "visit"),
    "animals": ("had", "has", "have"),
    "nature_and_environment": ("loved", "loves", "love"),
    "places": ("went", "goes", "go"),
}
CELL = ["tense", "prompt_type", "noun_type"]


def build_templates(people: list) -> list:
    """Prefix templates with a ``%s`` slot for the subject noun."""

    def template(tense, prompt_type, noun_type, clause=" "):
        singular_label, plural_label = LABELS[tense]
        return {
            "prompt": PREFIXES[tense] + clause,
            "tense": tense,
            "prompt_type": prompt_type,
            "singular_label": singular_label,
            "plural_label": plural_label,
            "noun_type": noun_type,
        }

    templates = [template(tense, "simple", "any") for tense in ("present", "past")]
    for tense in ("present", "past"):
        for noun_type, (past, present_singular, present_plural) in CLAUSE_VERBS.items():
            for person in people:
                for number, present in (("singular", present_singular), ("plural", present_plural)):
                    verb = past if tense == "past" else present
                    templates.append(template(tense, "rc", noun_type, f" that the {person[number]} {verb}"))
    return templates


def build_entries(nouns: dict) -> pd.DataFrame:
    """Fill every template with nouns of a matching type, using the same number of nouns of every type."""
    templates = build_templates(nouns["original_without_the"])
    nouns_per_type = min(len(nouns[noun_type]) for noun_type in NOUN_TYPES)
    entries = []
    for noun_type in NOUN_TYPES:
        for template in templates:
            if template["noun_type"] not in (noun_type, "any"):
                continue
            for noun in nouns[noun_type][:nouns_per_type]:
                entries.append({
                    **template,
                    "noun_type": noun_type,
                    "singular_question": template["prompt"].replace("%s", noun["singular"]),
                    "plural_question": template["prompt"].replace("%s", noun["plural"]),
                })
    return pd.DataFrame(entries)


def sample_cells(entries: pd.DataFrame, rng: np.random.RandomState) -> pd.DataFrame:
    """Sample as many entries from every cell as the smallest cell has."""
    cells = entries.groupby(CELL)
    size = cells.size().min()
    return pd.concat([cell.sample(size, random_state=rng) for _, cell in cells], ignore_index=True)


def build_dataset(nouns: dict) -> list:
    entries = build_entries(nouns)

    # The file used in the paper is the second sample drawn from this generator. The first sample, and one
    # permutation of each half of it (simple and relative-clause entries), were drawn for a split that was
    # not kept; they are drawn again here so that the output matches that file exactly.
    rng = np.random.RandomState(42)
    discarded = sample_cells(entries, rng)
    for _ in ("rc", "simple"):
        rng.permutation(len(discarded) // 2)
    balanced = sample_cells(entries, rng)

    # The experiments ignore the "split" field, but this step fixes the order of the entries.
    train = balanced.sample(frac=0.8, random_state=42)
    validation = balanced.drop(train.index)
    balanced = pd.concat([train.assign(split="train"), validation.assign(split="val")], ignore_index=True)
    return balanced.to_dict(orient="records")


def main() -> None:
    with NOUNS_PATH.open() as f:
        dataset = build_dataset(json.load(f))
    with OUTPUT_PATH.open("w") as f:
        json.dump(dataset, f, indent=4)
    print(f"Wrote {len(dataset)} entries to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
