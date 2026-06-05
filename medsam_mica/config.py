from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence


@dataclass(frozen=True)
class SegmentationCase:
    """Metadata and metrics for a single segmentation attempt."""

    case_id: str
    dice: float
    prompt_type: str = "box"
    modality: Optional[str] = None
    anatomy: Optional[str] = None
    pathology: Optional[str] = None
    site: Optional[str] = None
    scanner: Optional[str] = None
    prompt_success: Optional[bool] = None
    metadata: Dict[str, str] = field(default_factory=dict)

    def get(self, key: str) -> Optional[str]:
        if hasattr(self, key):
            value = getattr(self, key)
            if value is not None:
                return str(value)
        return self.metadata.get(key)


@dataclass(frozen=True)
class FailureBankConfig:
    """Thresholds and matching keys for clean/corrupted case pairing."""

    success_threshold: float = 0.8
    failure_threshold: float = 0.2
    match_on: Sequence[str] = ("anatomy",)
    contrast_on: Sequence[str] = ("modality",)
    max_pairs_per_failure: int = 3


@dataclass(frozen=True)
class PatchSpec:
    """Describes a causal intervention on a module output."""

    module_name: str
    output_index: Optional[int] = None
    scale: float = 1.0
    feature_dim: int = -1
    feature_indices: Optional[Sequence[int]] = None
    token_dim: Optional[int] = None
    token_indices: Optional[Sequence[int]] = None
