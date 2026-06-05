from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from segment_anything import sam_model_registry


@dataclass(frozen=True)
class PromptInputs:
    boxes: Optional[torch.Tensor] = None
    point_coords: Optional[torch.Tensor] = None
    point_labels: Optional[torch.Tensor] = None
    masks: Optional[torch.Tensor] = None


@dataclass
class MedSAMOutput:
    low_res_logits: torch.Tensor
    logits: torch.Tensor
    image_embedding: torch.Tensor
    sparse_prompt_embeddings: torch.Tensor
    dense_prompt_embeddings: torch.Tensor


def load_medsam(
    checkpoint: str | Path,
    *,
    model_type: str = "vit_b",
    device: str | torch.device = "cpu",
) -> torch.nn.Module:
    model = sam_model_registry[model_type](checkpoint=str(checkpoint))
    return model.to(device).eval()


def load_image(path: str | Path) -> tuple[np.ndarray, torch.Tensor]:
    image = np.array(Image.open(path))
    if image.ndim == 2:
        image = np.repeat(image[:, :, None], 3, axis=-1)
    if image.shape[-1] == 4:
        image = image[:, :, :3]
    image = image.astype(np.float32)
    original = image.copy()
    pil = Image.fromarray(image.astype(np.uint8))
    resized = np.array(pil.resize((1024, 1024), resample=Image.BILINEAR)).astype(np.float32)
    resized = (resized - resized.min()) / np.clip(resized.max() - resized.min(), a_min=1e-8, a_max=None)
    tensor = torch.from_numpy(resized).permute(2, 0, 1).unsqueeze(0)
    return original, tensor


def load_binary_mask(path: str | Path, *, size: Optional[tuple[int, int]] = None) -> torch.Tensor:
    mask = np.array(Image.open(path))
    if mask.ndim == 3:
        mask = mask[..., 0]
    mask = (mask > 0).astype(np.float32)
    tensor = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0)
    if size is not None and tuple(mask.shape) != tuple(size):
        tensor = F.interpolate(tensor, size=size, mode="nearest")
    return tensor


def scale_box_to_1024(box: Sequence[float], original_hw: tuple[int, int]) -> torch.Tensor:
    h, w = original_hw
    scale = torch.tensor([1024.0 / w, 1024.0 / h, 1024.0 / w, 1024.0 / h])
    return torch.as_tensor(box, dtype=torch.float32).reshape(1, 4) * scale


def scale_points_to_1024(points: Sequence[Sequence[float]], original_hw: tuple[int, int]) -> torch.Tensor:
    h, w = original_hw
    scale = torch.tensor([1024.0 / w, 1024.0 / h], dtype=torch.float32)
    coords = torch.as_tensor(points, dtype=torch.float32).reshape(1, -1, 2)
    return coords * scale


def forward_medsam(
    model: torch.nn.Module,
    image_tensor: torch.Tensor,
    prompts: PromptInputs,
    *,
    output_size: Optional[tuple[int, int]] = None,
    input_mode: str = "medsam",
) -> MedSAMOutput:
    if image_tensor.ndim == 3:
        image_tensor = image_tensor.unsqueeze(0)
    device = next(model.parameters()).device
    image_tensor = image_tensor.to(device=device, dtype=torch.float32)
    if input_mode == "medsam":
        encoder_input = image_tensor
    elif input_mode == "sam":
        encoder_input = image_tensor
        if float(encoder_input.max().detach().cpu()) <= 2.0:
            encoder_input = encoder_input * 255.0
        encoder_input = torch.stack([model.preprocess(image) for image in encoder_input], dim=0)
    else:
        raise ValueError(f"Unsupported input_mode: {input_mode}")
    image_embedding = model.image_encoder(encoder_input)

    points = None
    if prompts.point_coords is not None and prompts.point_labels is not None:
        points = (prompts.point_coords.to(device), prompts.point_labels.to(device))

    boxes = prompts.boxes.to(device) if prompts.boxes is not None else None
    masks = prompts.masks.to(device) if prompts.masks is not None else None
    sparse_embeddings, dense_embeddings = model.prompt_encoder(points=points, boxes=boxes, masks=masks)
    low_res_logits, _ = model.mask_decoder(
        image_embeddings=image_embedding,
        image_pe=model.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse_embeddings,
        dense_prompt_embeddings=dense_embeddings,
        multimask_output=False,
    )

    if output_size is None:
        output_size = (image_tensor.shape[-2], image_tensor.shape[-1])
    logits = F.interpolate(low_res_logits, size=output_size, mode="bilinear", align_corners=False)
    return MedSAMOutput(
        low_res_logits=low_res_logits,
        logits=logits,
        image_embedding=image_embedding,
        sparse_prompt_embeddings=sparse_embeddings,
        dense_prompt_embeddings=dense_embeddings,
    )
