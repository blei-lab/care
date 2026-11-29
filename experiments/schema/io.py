"""Loading and saving the experiment, methods, and study configurations (YAML)."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from dacite import Config, from_dict

from experiments.schema.experiment import ExperimentContextConfig
from experiments.schema.methods import MethodsConfig
from experiments.schema.study import StudyConfig


def deep_update(base: dict, updates: dict) -> dict:
    """Recursively update nested dictionary."""
    for key, value in updates.items():
        if '.' in key:
            parts = key.split('.', 1)
            if parts[0] not in base:
                base[parts[0]] = {}
            deep_update(base[parts[0]], {parts[1]: value})
        elif isinstance(value, dict) and key in base and isinstance(base[key], dict):
            deep_update(base[key], value)
        else:
            base[key] = value
    return base


def _load_yaml_dict(config_path: Path) -> dict:
    with open(config_path, 'r', encoding='utf-8') as f:
        config_dict = yaml.safe_load(f) or {}
    if not isinstance(config_dict, dict):
        raise ValueError(f"Expected YAML mapping at {config_path}, got {type(config_dict).__name__}")
    return config_dict


def build_timestamped_name(base_name: Optional[str] = None) -> str:
    """Name of a run directory: the base name followed by a timestamp."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{base_name}_{timestamp}" if base_name else timestamp


def load_experiment_context_config(config_path: Path | str) -> ExperimentContextConfig:
    """Load the experiment configuration shared by all methods of a study."""
    config_dict = _load_yaml_dict(Path(config_path))
    allowed_keys = {"dataset", "model", "extraction", "evaluation", "train_split"}
    unexpected = sorted(set(config_dict) - allowed_keys)
    if unexpected:
        raise ValueError(f"Unexpected keys in experiment config {config_path}: {unexpected}")
    config = from_dict(ExperimentContextConfig, config_dict, config=Config(check_types=False))
    config.validate()
    return config


def save_experiment_context_config(config: ExperimentContextConfig, path: Path | str) -> None:
    """Save shared experiment context to YAML."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        yaml.dump(asdict(config), handle, default_flow_style=False, sort_keys=False)


def load_methods_config(config_path: Path | str) -> MethodsConfig:
    """Load a method collection from YAML."""
    config_path = Path(config_path)
    config_dict = _load_yaml_dict(config_path)
    if "methods" not in config_dict:
        raise ValueError("MethodsConfig YAML must define a top-level 'methods' list")

    config = from_dict(
        MethodsConfig,
        config_dict,
        config=Config(check_types=False),
    )
    config.validate()
    return config


def save_methods_config(config: MethodsConfig, path: Path | str) -> None:
    """Save methods config to YAML."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        yaml.dump(asdict(config), handle, default_flow_style=False, sort_keys=False)


def load_study_config(config_path: Path | str) -> StudyConfig:
    """Load a study config from YAML."""
    config_path = Path(config_path)
    config_dict = _load_yaml_dict(config_path)
    config = from_dict(
        StudyConfig,
        config_dict,
        config=Config(check_types=False),
    )
    config.validate()
    return config


def save_study_config(config: StudyConfig, path: Path | str) -> None:
    """Save study config to YAML."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        yaml.dump(asdict(config), handle, default_flow_style=False, sort_keys=False)
