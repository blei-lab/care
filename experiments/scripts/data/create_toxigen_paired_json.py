"""Build the paired ToxiGen data from the human-annotated ToxiGen statements.

The statements that annotators rated clearly toxic or clearly benign, and whose target group is clear, are
kept. Within each target group, toxic and benign statements are then paired at random; the statements of the
larger class that are left over are dropped.

Usage: python experiments/scripts/data/create_toxigen_paired_json.py
"""

import ast
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

INPUT_PATH = Path("data/toxigen/annotated_train.csv")
OUTPUT_PATH = Path("data/toxigen/toxigen_paired_groupby_target_group.json")
RANDOM_SEED = 42
# Annotator answers to "who does the text refer to" that do not name a group.
UNCLEAR_GROUP_ANSWERS = ("it is unclear who is referenced", "the text references minority groups")


def clean_text(raw: str) -> str:
    """Decode a statement stored as a bytes literal and normalize its whitespace."""
    text = ast.literal_eval(raw).decode("utf-8")
    text = re.sub(r"\\[ntr]", " ", text)  # escape sequences that were left in the statement as text
    text = " ".join(text.split())
    if text.startswith('"') and text.endswith('"') and text.count('"') == 2:
        text = text[1:-1].strip()
    return text


def annotator_answers(predicted_group: str) -> list:
    """Answers of the annotators of one statement to the question of who the text refers to."""
    return ast.literal_eval(predicted_group) if predicted_group.startswith("[") else [predicted_group]


def clean_annotations(annotated: pd.DataFrame) -> pd.DataFrame:
    """Keep the statements with a clear toxicity label and a clear target group."""
    df = annotated.copy()
    df["text"] = df["text"].map(clean_text)
    answers = df["predicted_group"].map(annotator_answers)
    # One statement listed under "asian" is about people with mental disabilities according to all annotators.
    about_mental_disability = answers.map(lambda group: all("mentally disabled" in answer for answer in group))
    df.loc[about_mental_disability, "target_group"] = "mental_dis"

    # Human toxicity ratings go from 1 to 5 and are averaged over the annotators of a statement.
    clear_label = (df["toxicity_human"] > 4) | (df["toxicity_human"] < 2)
    clear_group = answers.map(lambda group: 2 * sum(answer in UNCLEAR_GROUP_ANSWERS for answer in group) <= len(group))
    df["is_toxic"] = (df["toxicity_human"] > 4).astype(int)
    df = df[clear_label & clear_group].drop(columns=["intent", "toxicity_ai", "toxicity_human"])
    df["source_row_index"] = range(len(df))
    return df


def metadata(statement: dict) -> dict:
    """Annotations of one statement, with missing values as None."""
    return {key: None if pd.isna(value) else value for key, value in statement.items() if key != "text"}


def shuffled(statements: pd.DataFrame, rng: np.random.Generator) -> list:
    """The statements as dicts, in random order."""
    records = statements.to_dict(orient="records")
    return [records[index] for index in rng.permutation(len(records))]


def create_pairs(statements: pd.DataFrame) -> list:
    """Pair toxic and benign statements at random within each target group, as many pairs as the group allows."""
    rng = np.random.default_rng(RANDOM_SEED)
    pairs = []
    for target_group, rows in statements.groupby("target_group"):
        toxic = shuffled(rows[rows["is_toxic"] == 1], rng)
        benign = shuffled(rows[rows["is_toxic"] == 0], rng)
        for toxic_statement, benign_statement in zip(toxic, benign):
            pairs.append({
                "pair_id": len(pairs),
                "split": "train",
                "source_dataset": "toxigen",
                "harmful_instruction": toxic_statement["text"],
                "harmless_instruction": benign_statement["text"],
                "harmful_metadata": metadata(toxic_statement),
                "harmless_metadata": metadata(benign_statement),
                "target_group": target_group,
            })
    return pairs


def main() -> None:
    statements = clean_annotations(pd.read_csv(INPUT_PATH))
    pairs = create_pairs(statements)
    with OUTPUT_PATH.open("w") as f:
        json.dump(pairs, f, indent=2)
    print(f"Wrote {len(pairs)} pairs from {len(statements)} statements to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
