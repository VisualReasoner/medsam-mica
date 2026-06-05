from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import dataclass
from fnmatch import fnmatch
from typing import Dict, Iterable, List, Mapping, Sequence

import torch


def _clone_structure(value):
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, tuple):
        return tuple(_clone_structure(item) for item in value)
    if isinstance(value, list):
        return [_clone_structure(item) for item in value]
    if isinstance(value, Mapping):
        return {key: _clone_structure(item) for key, item in value.items()}
    return value


def resolve_module_names(model: torch.nn.Module, patterns: Iterable[str]) -> List[str]:
    names = [name for name, _ in model.named_modules()]
    resolved: List[str] = []
    for pattern in patterns:
        matched = [name for name in names if name == pattern or fnmatch(name, pattern)]
        if not matched:
            raise KeyError(f"No module matched pattern '{pattern}'.")
        for name in matched:
            if name not in resolved:
                resolved.append(name)
    return resolved


@dataclass
class ActivationRecorder(AbstractContextManager):
    """Caches forward activations for a set of module names."""

    model: torch.nn.Module
    module_patterns: Sequence[str]
    clone_tensors: bool = True

    def __post_init__(self) -> None:
        self.module_names = resolve_module_names(self.model, self.module_patterns)
        module_map = dict(self.model.named_modules())
        self._handles = []
        self.cache: Dict[str, object] = {}
        for name in self.module_names:
            handle = module_map[name].register_forward_hook(self._make_hook(name))
            self._handles.append(handle)

    def _make_hook(self, name: str):
        def hook(_module, _inputs, output):
            self.cache[name] = _clone_structure(output) if self.clone_tensors else output

        return hook

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
