"""GPU-accelerated image preprocessing."""
from __future__ import annotations

from typing import Sequence, Union

import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _resize_and_crop(
    tensor: torch.Tensor,
    img_size: int,
    resize_size: int | Sequence[int],
    interpolation: InterpolationMode,
    antialias: bool,
) -> torch.Tensor:
    if isinstance(resize_size, int):
        resize_size = (resize_size, resize_size)
    tensor = TF.resize(tensor, resize_size, interpolation=interpolation, antialias=antialias)
    return TF.center_crop(tensor, [img_size, img_size])


def preprocess_images(
    images: Union[Sequence[torch.Tensor], torch.Tensor],
    img_size: int,
    resize: int | None,
    device: torch.device,
    antialias: bool = True,
) -> torch.Tensor:
    """Preprocess images on GPU with resize, crop, and normalization."""
    resize_size = resize if resize is not None else img_size
    if isinstance(images, torch.Tensor):
        batch = images.to(device, non_blocking=True)
        if batch.dim() == 3:
            batch = batch.unsqueeze(0)
        batch = _resize_and_crop(
            batch,
            img_size,
            resize_size,
            interpolation=InterpolationMode.BILINEAR,
            antialias=antialias,
        )
    else:
        processed: list[torch.Tensor] = []
        for img in images:
            img = img.to(device, non_blocking=True)
            img = _resize_and_crop(
                img,
                img_size,
                resize_size,
                interpolation=InterpolationMode.BILINEAR,
                antialias=antialias,
            )
            processed.append(img)
        batch = torch.stack(processed, dim=0)
    return TF.normalize(batch, IMAGENET_MEAN, IMAGENET_STD)


def preprocess_masks(
    masks: Union[Sequence[torch.Tensor], torch.Tensor],
    img_size: int,
    resize: int | None,
    device: torch.device,
) -> torch.Tensor:
    """Preprocess masks on GPU with resize and crop."""
    resize_size = resize if resize is not None else img_size
    if isinstance(masks, torch.Tensor):
        batch = masks.to(device, non_blocking=True)
        if batch.dim() == 3:
            batch = batch.unsqueeze(0)
        batch = _resize_and_crop(
            batch,
            img_size,
            resize_size,
            interpolation=InterpolationMode.NEAREST,
            antialias=False,
        )
        return batch
    processed: list[torch.Tensor] = []
    for mask in masks:
        mask = mask.to(device, non_blocking=True)
        mask = _resize_and_crop(
            mask,
            img_size,
            resize_size,
            interpolation=InterpolationMode.NEAREST,
            antialias=False,
        )
        processed.append(mask)
    return torch.stack(processed, dim=0)
