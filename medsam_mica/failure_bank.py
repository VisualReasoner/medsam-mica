from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence

from .config import FailureBankConfig, SegmentationCase


@dataclass(frozen=True)
class FailurePair:
    clean_case: SegmentationCase
    corrupt_case: SegmentationCase
    contrast_axes: Dict[str, str]


class FailureBank:
    """Stores successful and failed segmentation cases and matches them."""

    def __init__(
        self,
        cases: Sequence[SegmentationCase],
        config: FailureBankConfig,
    ) -> None:
        self.config = config
        self.cases = list(cases)
        self.successes = [case for case in self.cases if case.dice >= config.success_threshold]
        self.failures = [case for case in self.cases if case.dice <= config.failure_threshold]

    def summary(self) -> Dict[str, int]:
        return {
            "total_cases": len(self.cases),
            "num_successes": len(self.successes),
            "num_failures": len(self.failures),
        }

    def matched_pairs(self) -> List[FailurePair]:
        pairs: List[FailurePair] = []
        for failure in self.failures:
            matches_for_failure = 0
            for clean in self.successes:
                if clean.case_id == failure.case_id:
                    continue
                if not self._matches_axes(clean, failure, self.config.match_on):
                    continue
                contrast_axes = self._contrast_axes(clean, failure, self.config.contrast_on)
                if not contrast_axes:
                    continue
                pairs.append(FailurePair(clean_case=clean, corrupt_case=failure, contrast_axes=contrast_axes))
                matches_for_failure += 1
                if matches_for_failure >= self.config.max_pairs_per_failure:
                    break
        return pairs

    @staticmethod
    def _matches_axes(left: SegmentationCase, right: SegmentationCase, axes: Sequence[str]) -> bool:
        for axis in axes:
            if left.get(axis) != right.get(axis):
                return False
        return True

    @staticmethod
    def _contrast_axes(left: SegmentationCase, right: SegmentationCase, axes: Sequence[str]) -> Dict[str, str]:
        contrast: Dict[str, str] = {}
        for axis in axes:
            left_value = left.get(axis)
            right_value = right.get(axis)
            if left_value is not None and right_value is not None and left_value != right_value:
                contrast[axis] = f"{left_value}->{right_value}"
        return contrast


def build_failure_bank(
    cases: Iterable[SegmentationCase],
    config: FailureBankConfig | None = None,
) -> FailureBank:
    return FailureBank(list(cases), config or FailureBankConfig())
