from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, List

from .patching import PatchMeasurement


@dataclass(frozen=True)
class RoutingEdge:
    source: str
    target: str
    score: float
    delta_dice: float
    delta_boundary_f1: float


class CircuitGraph:
    """A lightweight routing graph from module outputs to mask logits."""

    def __init__(self, edges: Iterable[RoutingEdge]) -> None:
        self.edges = list(edges)

    @classmethod
    def from_patch_measurements(
        cls,
        measurements: Iterable[PatchMeasurement],
        *,
        target_node: str = "mask_logits",
        min_delta_dice: float = 0.0,
    ) -> "CircuitGraph":
        edges: List[RoutingEdge] = []
        for measurement in measurements:
            if measurement.delta_dice < min_delta_dice:
                continue
            edges.append(
                RoutingEdge(
                    source=measurement.patch_spec.module_name,
                    target=target_node,
                    score=measurement.delta_dice + measurement.delta_boundary_f1,
                    delta_dice=measurement.delta_dice,
                    delta_boundary_f1=measurement.delta_boundary_f1,
                )
            )
        edges.sort(key=lambda edge: edge.score, reverse=True)
        return cls(edges)

    def top_edges(self, k: int = 10) -> List[RoutingEdge]:
        return self.edges[:k]

    def to_json(self, output_path: str | Path) -> None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump([asdict(edge) for edge in self.edges], handle, indent=2)
