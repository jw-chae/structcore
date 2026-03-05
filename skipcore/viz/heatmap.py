"""Visualization utilities for anomaly heatmaps."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw


_IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def _unnormalize(image: torch.Tensor) -> torch.Tensor:
    """Reverse ImageNet normalization."""
    return image * _IMAGENET_STD + _IMAGENET_MEAN


def _to_uint8(image: torch.Tensor) -> np.ndarray:
    """Convert tensor to uint8 numpy array."""
    image = image.clamp(0, 1)
    return (image.permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)


def _colormap(values: np.ndarray) -> np.ndarray:
    """Apply red-green-blue colormap."""
    v = np.clip(values, 0.0, 1.0)
    r = np.clip(1.5 * v, 0, 1)
    g = np.clip(1.5 * (1 - np.abs(v - 0.5) * 2), 0, 1)
    b = np.clip(1.5 * (1 - v), 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def save_image(image: torch.Tensor, path: str | Path) -> None:
    """Save the original (unnormalized) image."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    image = _unnormalize(image)
    image_np = _to_uint8(image)
    Image.fromarray(image_np).save(path)


def save_mask(mask: torch.Tensor | None, path: str | Path) -> None:
    """Save mask as grayscale PNG."""
    if mask is None:
        return
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if mask.dim() == 3:
        mask = mask.squeeze(0)
    mask_np = mask.detach().cpu().numpy()
    mask_np = np.clip(mask_np, 0.0, 1.0)
    mask_u8 = (mask_np * 255.0).astype(np.uint8)
    Image.fromarray(mask_u8, mode="L").save(path)


def save_overlay(image: torch.Tensor, anomaly_map: torch.Tensor, path: str | Path, alpha: float = 0.5) -> None:
    """Save image with anomaly heatmap overlay."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    image = _unnormalize(image)
    image_np = _to_uint8(image)
    amap = anomaly_map.squeeze(0).cpu().numpy()
    amap = (amap - amap.min()) / max(amap.max() - amap.min(), 1e-8)
    heat = _colormap(amap)
    overlay = (image_np * (1 - alpha) + heat * alpha).astype(np.uint8)
    Image.fromarray(overlay).save(path)


def _bbox_from_map(
    anomaly_map: torch.Tensor,
    quantile: float = 0.995,
    zscore: float = 2.5,
    min_area: int = 64,
) -> tuple[int, int, int, int] | None:
    """Find bbox from high-response anomaly region."""
    amap = anomaly_map.squeeze(0).detach().cpu().numpy().astype(np.float32)
    if amap.ndim != 2:
        return None

    spread = float(amap.max() - amap.min())
    if spread < 1e-8:
        return None

    q = float(np.clip(quantile, 0.0, 1.0))
    s = float(max(zscore, 0.0))
    threshold = max(float(np.quantile(amap, q)), float(amap.mean() + s * amap.std()))
    mask = amap >= threshold

    if int(mask.sum()) < int(max(min_area, 1)):
        return None

    ys, xs = np.where(mask)
    if ys.size == 0:
        return None

    y0 = int(ys.min())
    y1 = int(ys.max())
    x0 = int(xs.min())
    x1 = int(xs.max())
    return (x0, y0, x1, y1)


def save_bbox_overlay(
    image: torch.Tensor,
    anomaly_map: torch.Tensor,
    path: str | Path,
    quantile: float = 0.995,
    zscore: float = 2.5,
    min_area: int = 64,
    line_width: int = 2,
    color: tuple[int, int, int] = (255, 0, 0),
) -> None:
    """Save original image with anomaly bbox if region exists."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    image = _unnormalize(image)
    image_np = _to_uint8(image)
    pil_image = Image.fromarray(image_np)

    bbox = _bbox_from_map(
        anomaly_map=anomaly_map,
        quantile=quantile,
        zscore=zscore,
        min_area=min_area,
    )
    if bbox is not None:
        drawer = ImageDraw.Draw(pil_image)
        drawer.rectangle(bbox, outline=color, width=int(max(line_width, 1)))

    pil_image.save(path)
