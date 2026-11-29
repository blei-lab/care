"""Write a setting's tuned methods config from its finalized hyperparameter sweeps.

Copies the base methods config and replaces each method that has a ``best_method_spec.yaml`` under
the given folder (as written by ``finalize.py``) with its tuned version.

    python experiments/scripts/tuning/merge_tuned_methods.py \
        experiments/configs/<setting>/methods_base.yaml \
        experiments/configs/<setting>/methods_tuned.yaml \
        experiment_outputs/<setting>/tuning_finalized
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from dacite import Config, from_dict

from experiments.schema.io import load_methods_config, save_methods_config
from experiments.schema.methods import MethodSpec


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge tuned method specs into one methods config.")
    parser.add_argument("base_methods_config", help="Base methods YAML")
    parser.add_argument("output_path", help="Path of the tuned methods YAML to write")
    parser.add_argument("finalized_dir", help="Folder searched recursively for best_method_spec.yaml files")
    args = parser.parse_args()

    methods_config = load_methods_config(args.base_methods_config)
    position = {method.id: idx for idx, method in enumerate(methods_config.methods)}
    # Oldest first, so that the most recent finalization of a method wins.
    spec_paths = sorted(Path(args.finalized_dir).rglob("best_method_spec.yaml"), key=lambda path: path.stat().st_mtime)
    for spec_path in spec_paths:
        with open(spec_path, "r", encoding="utf-8") as handle:
            tuned = from_dict(MethodSpec, yaml.safe_load(handle), config=Config(check_types=False))
        methods_config.methods[position[tuned.id]] = tuned
        print(f"{tuned.id}: {spec_path}")

    save_methods_config(methods_config, args.output_path)
    print(f"Merged methods config saved to: {args.output_path}")


if __name__ == "__main__":
    main()
