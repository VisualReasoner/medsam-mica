from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Sequence

import torch

from .config import PatchSpec
from .instrumentation import ActivationRecorder, _clone_structure
from .metrics import boundary_f1_score, dice_score, false_negative_rate, false_positive_rate, hausdorff95


def _extract_tensor(output, output_index):
    if output_index is None:
        if not isinstance(output, torch.Tensor):
            raise TypeError("Expected a tensor output when output_index is None.")
        return output
    if not isinstance(output, (tuple, list)):
        raise TypeError("output_index can only be used on tuple/list outputs.")
    return output[output_index]


def _replace_tensor(output, output_index, patched_tensor):
    if output_index is None:
        return patched_tensor
    if isinstance(output, tuple):
        items = list(output)
        items[output_index] = patched_tensor
        return tuple(items)
    if isinstance(output, list):
        items = list(output)
        items[output_index] = patched_tensor
        return items
    raise TypeError("output_index can only be used on tuple/list outputs.")


def _patched_tensor(base: torch.Tensor, clean: torch.Tensor, spec: PatchSpec) -> torch.Tensor:
    patched = base.clone()
    selection = [slice(None)] * patched.ndim
    has_selection = False
    if spec.token_indices is not None:
        if spec.token_dim is None:
            raise ValueError("token_dim must be provided when token_indices are set.")
        selection[spec.token_dim] = list(spec.token_indices)
        has_selection = True
    if spec.feature_indices is not None:
        selection[spec.feature_dim] = list(spec.feature_indices)
        has_selection = True

    if not has_selection:
        return patched + spec.scale * (clean - patched)

    index = tuple(selection)
    patched[index] = patched[index] + spec.scale * (clean[index] - patched[index])
    return patched


@dataclass(frozen=True)
class PatchMeasurement:
    patch_spec: PatchSpec
    baseline_dice: float
    patched_dice: float
    delta_dice: float
    baseline_boundary_f1: float
    patched_boundary_f1: float
    delta_boundary_f1: float
    baseline_fn: float
    patched_fn: float
    baseline_fp: float
    patched_fp: float
    baseline_hd95: float | None
    patched_hd95: float | None


class SegmentationPatcher:
    """Captures clean activations and patches them into corrupted forwards."""

    def __init__(
        self,
        model: torch.nn.Module,
        forward_fn: Callable[..., torch.Tensor],
    ) -> None:
        self.model = model
        self.forward_fn = forward_fn

    def capture(self, module_names: Iterable[str], *args, **kwargs) -> tuple[torch.Tensor, Dict[str, object]]:
        with ActivationRecorder(self.model, list(module_names)) as recorder:
            output = self.forward_fn(*args, **kwargs)
        return output, recorder.cache

    def measure(
        self,
        patch_specs: Sequence[PatchSpec],
        *,
        clean_args: Sequence | None = None,
        clean_kwargs: Dict | None = None,
        corrupt_args: Sequence | None = None,
        corrupt_kwargs: Dict | None = None,
        target_mask: torch.Tensor,
    ) -> List[PatchMeasurement]:
        clean_args = tuple(clean_args or ())
        clean_kwargs = dict(clean_kwargs or {})
        corrupt_args = tuple(corrupt_args or ())
        corrupt_kwargs = dict(corrupt_kwargs or {})

        module_names = [spec.module_name for spec in patch_specs]
        _, clean_cache = self.capture(module_names, *clean_args, **clean_kwargs)
        baseline_logits = self.forward_fn(*corrupt_args, **corrupt_kwargs)
        baseline_dice = dice_score(baseline_logits, target_mask, from_logits=True)
        baseline_boundary = boundary_f1_score(baseline_logits, target_mask, from_logits=True)
        baseline_fn = false_negative_rate(baseline_logits, target_mask, from_logits=True)
        baseline_fp = false_positive_rate(baseline_logits, target_mask, from_logits=True)
        baseline_hd95 = hausdorff95(baseline_logits, target_mask, from_logits=True)

        module_map = dict(self.model.named_modules())
        measurements: List[PatchMeasurement] = []
        for spec in patch_specs:
            clean_output = clean_cache[spec.module_name]

            def hook(_module, _inputs, output):
                base_tensor = _extract_tensor(output, spec.output_index)
                clean_tensor = _extract_tensor(clean_output, spec.output_index)
                patched = _patched_tensor(base_tensor, clean_tensor.to(base_tensor.device), spec)
                return _replace_tensor(output, spec.output_index, patched)

            handle = module_map[spec.module_name].register_forward_hook(hook)
            try:
                patched_logits = self.forward_fn(*corrupt_args, **corrupt_kwargs)
            finally:
                handle.remove()

            patched_dice = dice_score(patched_logits, target_mask, from_logits=True)
            patched_boundary = boundary_f1_score(patched_logits, target_mask, from_logits=True)
            patched_fn = false_negative_rate(patched_logits, target_mask, from_logits=True)
            patched_fp = false_positive_rate(patched_logits, target_mask, from_logits=True)
            patched_hd95 = hausdorff95(patched_logits, target_mask, from_logits=True)
            measurements.append(
                PatchMeasurement(
                    patch_spec=spec,
                    baseline_dice=baseline_dice,
                    patched_dice=patched_dice,
                    delta_dice=patched_dice - baseline_dice,
                    baseline_boundary_f1=baseline_boundary,
                    patched_boundary_f1=patched_boundary,
                    delta_boundary_f1=patched_boundary - baseline_boundary,
                    baseline_fn=baseline_fn,
                    patched_fn=patched_fn,
                    baseline_fp=baseline_fp,
                    patched_fp=patched_fp,
                    baseline_hd95=baseline_hd95,
                    patched_hd95=patched_hd95,
                )
            )
        return measurements
