"""Method configuration: the methods a study fits, each with its hyperparameters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


SUPPORTED_METHOD_KINDS = {
    "care",
    "dim",
    "simple_lr",
    "posthoc_lr",
    "irm",
    "vrex",
    "group_dro",
    "external",
}


@dataclass
class MethodSpec:
    """Single method definition.

    ``config`` is method-local only. Shared experiment context lives in
    ``ExperimentContextConfig`` and should not be duplicated here.
    """

    id: str
    kind: str
    enabled: bool = True
    config: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if not self.id or not self.id.strip():
            raise ValueError("Method id must be non-empty")
        if self.kind not in SUPPORTED_METHOD_KINDS:
            raise ValueError(
                f"Unsupported method kind {self.kind!r}. "
                f"Expected one of {sorted(SUPPORTED_METHOD_KINDS)}."
            )
        if not isinstance(self.config, dict):
            raise ValueError("Method config must be a dictionary")


@dataclass
class MethodsConfig:
    """Collection of runnable methods for a study."""

    methods: List[MethodSpec] = field(default_factory=list)

    def validate(self) -> None:
        if not self.methods:
            raise ValueError("MethodsConfig.methods must be non-empty")

        seen_ids = set()
        enabled_count = 0
        for method in self.methods:
            method.validate()
            if method.id in seen_ids:
                raise ValueError(f"Duplicate method id: {method.id}")
            seen_ids.add(method.id)
            if method.enabled:
                enabled_count += 1

        if enabled_count == 0:
            raise ValueError("At least one method must be enabled")

    def enabled_methods(self) -> List[MethodSpec]:
        return [method for method in self.methods if method.enabled]
