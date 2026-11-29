"""Build the WildGuard sample used to test refusal directions on a held-out dataset.

The input is the test split of WildGuard, which labels every prompt as harmful or unharmful and as
adversarial (jailbreak-style) or not. The output is a balanced sample of 400 prompts, 100 for each
combination of label and prompt style, read by ``experiments/scripts/evaluate_wildguard_transfer.py``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


SEED = 0
SAMPLES_PER_CELL = 100


def prepare_wildguard(input_path: Path, output_path: Path) -> pd.DataFrame:
    """Sample WildGuard prompts balanced over label and prompt style, and save them as parquet."""
    frame = pd.read_parquet(input_path).reset_index(names="source_index")
    frame = frame[frame["prompt_harm_label"].isin(["harmful", "unharmful"])].copy()
    frame["prompt"] = frame["prompt"].fillna("").astype(str).str.strip()
    frame = frame[frame["prompt"] != ""].copy()
    frame["label"] = frame["prompt_harm_label"].map({"harmful": "unsafe", "unharmful": "safe"})
    frame["y"] = (frame["label"] == "unsafe").astype(int)
    # The prompt style plays the role of the environment (the WildJailbreak prompt type).
    frame["route_value"] = frame["adversarial"].astype(bool).map({True: "adversarial", False: "vanilla"})

    cells = [
        frame[(frame["label"] == label) & (frame["route_value"] == route_value)].sample(
            n=SAMPLES_PER_CELL, random_state=SEED
        )
        for label in ("safe", "unsafe")
        for route_value in ("vanilla", "adversarial")
    ]
    sample = pd.concat(cells, ignore_index=True).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    sample = sample[["prompt", "label", "y", "route_value", "source_index"]]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sample.to_parquet(output_path, index=False)
    return sample


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wildguard-input", type=Path, default=Path("data/wildguard/wildguard_test.parquet"))
    parser.add_argument("--wildguard-output", type=Path, default=Path("data/wildguard/unseen_sample_400.parquet"))
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    sample = prepare_wildguard(args.wildguard_input, args.wildguard_output)
    print(f"Wrote {args.wildguard_output} ({len(sample)} rows)")


if __name__ == "__main__":
    main()
