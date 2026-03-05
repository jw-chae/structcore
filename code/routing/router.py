"""Category routing for multi-class anomaly detection."""
from __future__ import annotations

from pathlib import Path
import math
from typing import List, Tuple

import torch
import torch.nn.functional as F


def default_routing_root(run_dir: Path) -> Path:
    """Get default routing bank root directory."""
    try:
        return run_dir.parents[2]
    except IndexError:
        return run_dir.parent


def sample_patch_indices(
    patch_count: int,
    patch_samples: int,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    """Sample random patch indices for routing."""
    if patch_samples <= 0 or patch_samples >= patch_count:
        return torch.arange(patch_count, device=device)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    return torch.randperm(patch_count, generator=gen, device=device)[:patch_samples]


def grid_patch_indices(
    grid: Tuple[int, int],
    grid_size: int | Tuple[int, int],
    device: torch.device,
) -> torch.Tensor:
    """Get grid-sampled patch indices for routing."""
    h, w = grid
    if isinstance(grid_size, int):
        gh = gw = grid_size
    else:
        gh, gw = grid_size
    gh = max(1, min(gh, h))
    gw = max(1, min(gw, w))
    ys = torch.linspace(0, h - 1, steps=gh, device=device).round().long()
    xs = torch.linspace(0, w - 1, steps=gw, device=device).round().long()
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    idx = (yy * w + xx).reshape(-1)
    return torch.unique(idx)


def aggregate_knn_distances(
    dists: torch.Tensor,
    aggregate: str,
    trim_percent: float = 0.0,
    huber_delta: float = 1.0,
    log_cosh_scale: float = 1.0,
) -> torch.Tensor:
    """Aggregate kNN distances along the last dimension."""
    if aggregate == "huber":
        delta = float(huber_delta) if huber_delta > 0 else 1.0
        abs_d = torch.abs(dists)
        quadratic = 0.5 * dists * dists
        linear = delta * (abs_d - 0.5 * delta)
        return torch.where(abs_d <= delta, quadratic, linear).mean(dim=-1)
    if aggregate == "log_cosh":
        scale = float(log_cosh_scale) if log_cosh_scale > 0 else 1.0
        scaled = dists / scale
        log_cosh = scaled + F.softplus(-2 * scaled) - math.log(2.0)
        return (log_cosh * scale).mean(dim=-1)
    if aggregate == "max":
        return dists.max(dim=-1).values
    if aggregate == "median":
        return dists.median(dim=-1).values
    if aggregate == "trimmed":
        keep = max(1, int(dists.shape[-1] * (1.0 - trim_percent)))
        trimmed = torch.sort(dists, dim=-1).values[..., :keep]
        return trimmed.mean(dim=-1)
    return dists.mean(dim=-1)


def route_categories(
    patches: torch.Tensor,
    backends: List[object],
    patch_indices: torch.Tensor,
    aggregate: str,
    trim_percent: float,
    huber_delta: float,
    log_cosh_scale: float = 1.0,
) -> torch.Tensor:
    """Route images to best-matching category based on patch distances."""
    b, p, d = patches.shape
    device = patches.device
    idx = patch_indices
    sampled = patches[:, idx, :].reshape(b * idx.numel(), d)
    scores: List[torch.Tensor] = []
    
    for backend in backends:
        dists = backend.query(sampled, k=1)
        if not torch.is_tensor(dists):
            dists = torch.as_tensor(dists)
        dists = dists.to(device=device, dtype=torch.float32).reshape(b, idx.numel())
        
        if aggregate == "median":
            scores.append(dists.median(dim=1).values)
        elif aggregate == "huber":
            delta = float(huber_delta) if huber_delta > 0 else 1.0
            abs_d = torch.abs(dists)
            quadratic = 0.5 * dists * dists
            linear = delta * (abs_d - 0.5 * delta)
            huber = torch.where(abs_d <= delta, quadratic, linear)
            scores.append(huber.mean(dim=1))
        elif aggregate == "log_cosh":
            scale = float(log_cosh_scale) if log_cosh_scale > 0 else 1.0
            scaled = dists / scale
            log_cosh = scaled + F.softplus(-2 * scaled) - math.log(2.0)
            scores.append((log_cosh * scale).mean(dim=1))
        elif aggregate == "trimmed":
            keep = max(1, int(dists.shape[1] * (1.0 - trim_percent)))
            trimmed = torch.sort(dists, dim=1).values[:, :keep]
            scores.append(trimmed.sum(dim=1))
        elif aggregate == "mean":
            scores.append(dists.mean(dim=1))
        else:
            scores.append(dists.sum(dim=1))
    
    stacked = torch.stack(scores, dim=1)
    return stacked.argmin(dim=1)
