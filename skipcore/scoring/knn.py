"""KNN-based anomaly scorer."""
from __future__ import annotations

import os
from typing import Tuple

import torch

from skipcore.utils.registry import SCORERS


@SCORERS.register("knn_l2")
class KNNScorer:
    """KNN-based anomaly scorer for PatchCore."""
    
    def __init__(
        self,
        backend,
        k: int = 1,
        num_neighbors: int | None = None,
        knn_score_mode: str = "mean",
        knn_quantile: float = 0.8,
        image_agg: str = "max",
        image_topk_ratio: float = 0.01,
        debug: bool = False,
        **_: object,
    ) -> None:
        self.backend = backend
        self.k = num_neighbors if num_neighbors is not None else k
        self.knn_score_mode = knn_score_mode
        self.knn_quantile = float(knn_quantile)
        self.image_agg = image_agg
        self.image_topk_ratio = float(image_topk_ratio)
        self.debug = debug or os.environ.get("SKIPCORE_DEBUG", "0") == "1"
        self._debug_logged = False

    def score(self, patches: torch.Tensor, positions: torch.Tensor | None = None) -> Tuple[torch.Tensor, torch.Tensor]:
        def _knn_reduce(distances: torch.Tensor) -> torch.Tensor:
            if distances.ndim == 1:
                distances = distances.unsqueeze(1)
            
            if self.debug and not self._debug_logged:
                print(f"[DEBUG KNNScorer] k={self.k}, knn_score_mode={self.knn_score_mode}")
                print(f"[DEBUG KNNScorer] distances.shape={distances.shape}")
                self._debug_logged = True
            
            if self.k == 1 or distances.shape[1] == 1:
                return distances[:, 0]
            
            if self.knn_score_mode == "max" or self.knn_score_mode == "min":
                return distances[:, 0]
            elif self.knn_score_mode == "mean":
                return distances.mean(dim=1)
            elif self.knn_score_mode == "quantile":
                q_idx = int(self.knn_quantile * (distances.shape[1] - 1))
                sorted_dists, _ = distances.sort(dim=1)
                return sorted_dists[:, q_idx]
            else:
                raise KeyError(f"Unsupported knn_score_mode: {self.knn_score_mode}")

        if patches.dim() == 2:
            b, d = patches.shape
            queries = patches
            distances = self.backend.query(queries, k=self.k)
            image_scores = _knn_reduce(distances)
            patch_scores = image_scores.unsqueeze(1)
            return patch_scores, image_scores

        b, p, d = patches.shape
        queries = patches.reshape(b * p, d)
        distances = self.backend.query(queries, k=self.k)
        patch_scores = _knn_reduce(distances).view(b, p)
        
        if self.image_agg == "max":
            image_scores = patch_scores.max(dim=1).values
        elif self.image_agg == "mean":
            image_scores = patch_scores.mean(dim=1)
        elif self.image_agg == "topk_mean":
            k = max(1, int(round(p * self.image_topk_ratio)))
            topk_vals = torch.topk(patch_scores, k, dim=1).values
            image_scores = topk_vals.mean(dim=1)
        else:
            raise KeyError(f"Unsupported image_agg: {self.image_agg}")
        
        return patch_scores, image_scores
