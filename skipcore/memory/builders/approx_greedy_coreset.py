"""Approximate greedy coreset builder for memory bank construction."""
from __future__ import annotations

from typing import List

import numpy as np
import torch
import os
import time

from skipcore.memory.bank import MemoryBank
from skipcore.utils.dtype import resolve_dtype
from skipcore.utils.registry import MEMORY_BUILDERS

try:
    from tqdm import tqdm as _tqdm
except Exception:
    def _tqdm(iterable, **_kwargs):
        return iterable


@MEMORY_BUILDERS.register("approx_greedy_coreset")
class ApproxGreedyCoresetBuilder:
    """Approximate greedy coreset selection for memory bank."""
    
    def __init__(
        self,
        percentage: float,
        seed: int = 0,
        number_of_starting_points: int = 10,
        dimension_to_project_features_to: int = 192,
        device: str | None = None,
        dtype: str = "fp32",
        return_ordered_indices: bool = False,
        keep_in_gpu: bool = False,
    ) -> None:
        if not 0 < percentage <= 1:
            raise ValueError("percentage must be in (0, 1].")
        self.percentage = percentage
        self.seed = seed
        self.number_of_starting_points = number_of_starting_points
        self.dimension_to_project_features_to = dimension_to_project_features_to
        self.device = device
        self.dtype = dtype
        self.return_ordered_indices = return_ordered_indices
        self.keep_in_gpu = keep_in_gpu

    def __call__(self, patches: torch.Tensor, positions: torch.Tensor | None = None) -> MemoryBank:
        preferred = self.device
        if preferred is None:
            preferred = "cuda" if torch.cuda.is_available() else "cpu"

        show_progress = os.environ.get("SKIPCORE_DEBUG", "0") == "1"

        def _run_on(device: torch.device) -> MemoryBank:
            keep_gpu = self.keep_in_gpu and device.type == "cuda"
            if keep_gpu:
                data = patches.to(dtype=torch.float32, device=device, non_blocking=True)
                pos = None if positions is None else positions.to(dtype=torch.float32, device=device, non_blocking=True)
            else:
                data = patches.to(dtype=torch.float32, device="cpu")
                pos = None if positions is None else positions.to(dtype=torch.float32, device="cpu")
            n = data.shape[0]

            if self.percentage >= 1:
                embeddings = data.to(dtype=resolve_dtype(self.dtype))
                pos_out = None if pos is None else pos.to(dtype=torch.float32)
                metadata = {"dtype": self.dtype, "count": str(embeddings.shape[0]), "method": "approx_greedy_full"}
                return MemoryBank(embeddings=embeddings, positions=pos_out, metadata=metadata)

            # Project for distance computation
            if data.shape[1] != self.dimension_to_project_features_to:
                mapper = torch.nn.Linear(data.shape[1], self.dimension_to_project_features_to, bias=False).to(device)
                if device.type == "cuda":
                    reduced = torch.empty((n, self.dimension_to_project_features_to), device=device, dtype=torch.float32)
                    chunk = max(1, 256 * 1024 * 1024 // max(1, data.shape[1] * 4))
                    for start in range(0, n, chunk):
                        end = min(n, start + chunk)
                        batch = data[start:end].to(device, non_blocking=True)
                        reduced[start:end] = mapper(batch)
                        del batch
                else:
                    reduced = mapper(data)
            else:
                reduced = data.to(device)

            num_start = int(np.clip(self.number_of_starting_points, 1, n))
            rng = np.random.default_rng(self.seed)
            start_points = rng.choice(n, num_start, replace=False).tolist()

            chunk = max(1, 128 * 1024 * 1024 // max(1, reduced.shape[1] * 4))
            min_dists = torch.empty(n, device=reduced.device, dtype=torch.float32)
            start_centers = reduced[start_points]

            with torch.no_grad():
                for start in range(0, n, chunk):
                    end = min(n, start + chunk)
                    chunk_feats = reduced[start:end]
                    diff = chunk_feats.unsqueeze(1) - start_centers.unsqueeze(0)
                    dist = torch.sum(diff * diff, dim=2)
                    min_dists[start:end] = torch.sqrt(dist + 1e-12).mean(dim=1)

                num_samples = int(n * self.percentage)
                centers: List[int] = []

                loop = _tqdm(range(num_samples), desc="Coreset selection", disable=not show_progress)
                for _ in loop:
                    select_idx = int(torch.argmax(min_dists).item())
                    centers.append(select_idx)

                    new_center = reduced[select_idx].unsqueeze(0)
                    for start in range(0, n, chunk):
                        end = min(n, start + chunk)
                        chunk_feats = reduced[start:end]
                        dist = torch.sum((chunk_feats - new_center) ** 2, dim=1).sqrt()
                        min_dists[start:end] = torch.minimum(min_dists[start:end], dist)

            indices = torch.tensor(centers, dtype=torch.long)
            embeddings = data[indices].to(dtype=resolve_dtype(self.dtype))
            pos_out = None if pos is None else pos[indices].to(dtype=torch.float32)
            metadata = {
                "dtype": self.dtype,
                "count": str(len(centers)),
                "method": "approx_greedy_coreset",
                "percentage": str(self.percentage),
            }
            return MemoryBank(embeddings=embeddings, positions=pos_out, metadata=metadata)

        try:
            return _run_on(torch.device(preferred))
        except RuntimeError as e:
            if "out of memory" in str(e).lower() and preferred != "cpu":
                torch.cuda.empty_cache()
                return _run_on(torch.device("cpu"))
            raise
