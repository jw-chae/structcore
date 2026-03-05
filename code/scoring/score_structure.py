"""Score-Structure Augmentation for Image-Level Scoring."""
from __future__ import annotations

from typing import Dict, List, Optional
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class ScoreStructureStats:
    """Statistics from normal score maps for Mahalanobis computation."""
    mean: torch.Tensor
    std: torch.Tensor
    cov_inv: Optional[torch.Tensor] = None


class ScoreStructureAugmentor:
    """
    Computes structure features from patch score maps and augments image scores.
    
    Args:
        enable: Whether to enable structure augmentation
        lambda_struct: Weight for structure score component
        cov_mode: Covariance type (diag or full)
        features: List of feature names to compute
        topk_ratio: Ratio for topk features
        phi_mode: Feature preset mode (full or base_3d)
        struct_mode: How to combine scores (combined, base_only, struct_only)
    """
    def __init__(
        self,
        enable: bool = True,
        lambda_struct: float = 0.1,
        cov_mode: str = "diag",
        features: Optional[List[str]] = None,
        topk_ratio: float = 0.01,
        phi_mode: Optional[str] = None,
        struct_mode: str = "combined",
        distance_type: str = "mahalanobis",
    ) -> None:
        self.enable = enable
        self.lambda_struct = lambda_struct
        self.cov_mode = cov_mode
        self.topk_ratio = topk_ratio
        self.struct_mode = struct_mode
        self.phi_mode = phi_mode
        self.distance_type = str(distance_type).lower()
        self.stats: Optional[ScoreStructureStats] = None
        self.auto_lambda: Optional[float] = None  # Auto-scaled lambda storage

        if features is None:
            if phi_mode is not None:
                self.features = self._features_from_phi_mode(phi_mode)
            else:
                self.features = [
                    "mean", "std", "q90", "q95", "q99", "q99_q90_gap",
                    "topk_mean", "topk_ratio", "area_95", "tv", "perimeter_area"
                ]
        else:
            self.features = features

        # === Alias normalization / de-duplication ===
        # Historically we exposed "tail" as an alias; this caused accidental duplication
        # with q99_q90_gap (both represent q99-q90) and can break ablation/paper claims.
        # We now treat "tail" as an alias for tail-mass (topk_mean) and ensure features
        # are unique while preserving the first occurrence order.
        self.features = ["topk_mean" if f == "tail" else f for f in self.features]
        seen = set()
        deduped: List[str] = []
        for f in self.features:
            if f in seen:
                continue
            seen.add(f)
            deduped.append(f)
        self.features = deduped

    @staticmethod
    def _features_from_phi_mode(phi_mode: str) -> List[str]:
        mode = str(phi_mode).lower()
        if mode == "full":
            # Full 11D feature set - best performance
            return ["mean", "std", "q90", "q95", "q99", "q99_q90_gap", "topk_mean", "topk_ratio", "area_95", "tv", "perimeter_area"]
        if mode == "base_3d":
            # Minimal 3D baseline: std (spread) + topk_mean (tail-mass) + tv (coherence)
            return ["std", "topk_mean", "tv"]
        # Legacy aliases for compatibility
        if mode == "max":
            return ["max"]
        if mode == "q99":
            return ["q99"]
        if mode == "compact":
            return ["std", "topk_ratio", "tv"]
        if mode == "stats":
            return ["mean", "std", "q90", "q95", "q99", "q99_q90_gap", "topk_mean", "topk_ratio", "area_95"]
        raise ValueError(f"Unknown phi_mode: {phi_mode}. Supported: full, base_3d")

    def compute_phi_batch(self, score_maps: torch.Tensor) -> torch.Tensor:
        """Compute structure features for a batch of score maps."""
        if score_maps.dim() == 2:
            score_maps = score_maps.unsqueeze(0)
        if score_maps.dim() != 3:
            raise ValueError(f"score_maps must be [B,H,W] or [H,W], got {tuple(score_maps.shape)}")

        bsz, h, w = score_maps.shape
        s = score_maps.reshape(bsz, -1)
        eps = 1e-8
        features = []

        if "max" in self.features:
            features.append(s.max(dim=1).values)
        if "mean" in self.features:
            features.append(s.mean(dim=1))
        if "std" in self.features:
            features.append(s.std(dim=1))

        q90 = q95 = q99 = None
        if any(f in self.features for f in ["q90", "q99_q90_gap"]):
            q90 = torch.quantile(s, 0.90, dim=1)
            if "q90" in self.features:
                features.append(q90)
        if any(f in self.features for f in ["q95", "area_95"]):
            q95 = torch.quantile(s, 0.95, dim=1)
            if "q95" in self.features:
                features.append(q95)
        if any(f in self.features for f in ["q99", "q99_q90_gap"]):
            q99 = torch.quantile(s, 0.99, dim=1)
            if "q99" in self.features:
                features.append(q99)
        if "q99_q90_gap" in self.features and q99 is not None and q90 is not None:
            features.append(q99 - q90)

        topk_mean = None
        if any(f in self.features for f in ["topk_mean", "topk_ratio"]):
            k = max(1, int(s.shape[1] * self.topk_ratio))
            topk_vals = torch.topk(s, k, dim=1).values
            topk_mean = topk_vals.mean(dim=1)
            if "topk_mean" in self.features:
                features.append(topk_mean)
        if "topk_ratio" in self.features:
            mean_val = s.mean(dim=1)
            features.append(topk_mean / (mean_val + eps))

        if "area_95" in self.features:
            if q95 is None:
                q95 = torch.quantile(s, 0.95, dim=1)
            features.append((s > q95.unsqueeze(1)).float().mean(dim=1))

        if "tv" in self.features:
            tv_h = (score_maps[:, 1:, :] - score_maps[:, :-1, :]).abs().mean(dim=(1, 2))
            tv_w = (score_maps[:, :, 1:] - score_maps[:, :, :-1]).abs().mean(dim=(1, 2))
            features.append(tv_h + tv_w)

        if "perimeter_area" in self.features:
            if q95 is None:
                q95 = torch.quantile(s, 0.95, dim=1)
            mask = (score_maps > q95.view(-1, 1, 1)).float()
            area = mask.sum(dim=(1, 2)) + eps
            pad = F.pad(mask.unsqueeze(1), (1, 1, 1, 1), value=0).squeeze(1)
            neigh = (
                (mask != pad[:, 1:h + 1, :w]) |
                (mask != pad[:, 1:h + 1, 2:w + 2]) |
                (mask != pad[:, :h, 1:w + 1]) |
                (mask != pad[:, 2:h + 2, 1:w + 1])
            )
            perimeter = (mask * neigh.float()).sum(dim=(1, 2))
            features.append(perimeter / area)


        # === NEW: Multiscale features (blur with sigma=4) ===
        if any(f in self.features for f in ["std_blur4", "tail_blur4", "tv_blur4"]):
            # Apply Gaussian blur with sigma=4
            kernel_size = 9  # ~2*sigma + 1
            sigma = 4.0
            blurred = self._gaussian_blur(score_maps, kernel_size, sigma)
            s_blur = blurred.reshape(bsz, -1)
            
            if "std_blur4" in self.features:
                features.append(s_blur.std(dim=1))
            if "tail_blur4" in self.features:
                q99_blur = torch.quantile(s_blur, 0.99, dim=1)
                q90_blur = torch.quantile(s_blur, 0.90, dim=1)
                features.append(q99_blur - q90_blur)
            if "tv_blur4" in self.features:
                tv_h_blur = (blurred[:, 1:, :] - blurred[:, :-1, :]).abs().mean(dim=(1, 2))
                tv_w_blur = (blurred[:, :, 1:] - blurred[:, :, :-1]).abs().mean(dim=(1, 2))
                features.append(tv_h_blur + tv_w_blur)

        # === NEW: Shape features with tau threshold ===
        if any(f in self.features for f in ["n_components_tau", "largest_comp_ratio_tau", "mass_tau"]):
            # Use tau = mean + 2*std as threshold (adaptive per image)
            mean_val = s.mean(dim=1)
            std_val = s.std(dim=1)
            tau = mean_val + 2 * std_val  # [B]
            
            n_comps = []
            largest_ratios = []
            mass_taus = []
            for i in range(bsz):
                mask = (score_maps[i] > tau[i]).float()
                n_comp, largest_ratio = self._count_components(mask)
                n_comps.append(n_comp)
                largest_ratios.append(largest_ratio)
                # mass_tau: fraction of pixels above tau threshold
                mass_taus.append(mask.mean().item())
            
            if "n_components_tau" in self.features:
                features.append(torch.tensor(n_comps, device=score_maps.device, dtype=score_maps.dtype))
            if "largest_comp_ratio_tau" in self.features:
                features.append(torch.tensor(largest_ratios, device=score_maps.device, dtype=score_maps.dtype))
            if "mass_tau" in self.features:
                features.append(torch.tensor(mass_taus, device=score_maps.device, dtype=score_maps.dtype))

        return torch.stack(features, dim=1)

    @staticmethod
    def _gaussian_blur(x: torch.Tensor, kernel_size: int, sigma: float) -> torch.Tensor:
        """Apply Gaussian blur to [B, H, W] tensor."""
        # Create 1D Gaussian kernel
        coords = torch.arange(kernel_size, device=x.device, dtype=x.dtype) - kernel_size // 2
        kernel_1d = torch.exp(-0.5 * (coords / sigma) ** 2)
        kernel_1d = kernel_1d / kernel_1d.sum()
        
        # Create 2D kernel
        kernel_2d = kernel_1d.view(-1, 1) @ kernel_1d.view(1, -1)
        kernel_2d = kernel_2d.view(1, 1, kernel_size, kernel_size)
        
        # Apply convolution with padding
        x_4d = x.unsqueeze(1)  # [B, 1, H, W]
        pad = kernel_size // 2
        blurred = F.conv2d(x_4d, kernel_2d, padding=pad)
        return blurred.squeeze(1)  # [B, H, W]

    @staticmethod
    def _count_components(mask: torch.Tensor) -> tuple:
        """Count connected components and largest component ratio using flood fill."""
        # Simple CPU-based connected component counting
        mask_np = mask.cpu().numpy()
        h, w = mask_np.shape
        visited = [[False] * w for _ in range(h)]
        
        def bfs(start_i: int, start_j: int) -> int:
            """BFS to count component size."""
            from collections import deque
            queue = deque([(start_i, start_j)])
            visited[start_i][start_j] = True
            size = 0
            while queue:
                i, j = queue.popleft()
                size += 1
                for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    ni, nj = i + di, j + dj
                    if 0 <= ni < h and 0 <= nj < w and not visited[ni][nj] and mask_np[ni, nj] > 0.5:
                        visited[ni][nj] = True
                        queue.append((ni, nj))
            return size
        
        component_sizes = []
        for i in range(h):
            for j in range(w):
                if mask_np[i, j] > 0.5 and not visited[i][j]:
                    size = bfs(i, j)
                    component_sizes.append(size)
        
        n_components = len(component_sizes)
        total_area = sum(component_sizes) if component_sizes else 1
        largest_ratio = max(component_sizes) / total_area if component_sizes else 0.0
        
        return float(n_components), float(largest_ratio)

    def fit_from_phi(self, phi_matrix: torch.Tensor) -> None:
        """Fit stats from precomputed phi matrix."""
        if not self.enable:
            return
        mean = phi_matrix.mean(dim=0)
        std = phi_matrix.std(dim=0) + 1e-6
        cov_inv = None
        if self.cov_mode == "full":
            centered = phi_matrix - mean
            cov = (centered.T @ centered) / (phi_matrix.shape[0] - 1)
            cov = cov + torch.eye(cov.shape[0], device=cov.device) * 1e-4
            cov_inv = torch.inverse(cov)
        self.stats = ScoreStructureStats(mean=mean, std=std, cov_inv=cov_inv)
    
    def mahalanobis(self, phi: torch.Tensor) -> torch.Tensor:
        """Compute Mahalanobis distance from normal distribution."""
        if self.stats is None:
            raise RuntimeError("ScoreStructureAugmentor has not been fit")
        
        single = phi.dim() == 1
        if single:
            phi = phi.unsqueeze(0)
        
        mean = self.stats.mean.to(phi.device)
        
        if self.cov_mode == "diag":
            std = self.stats.std.to(phi.device)
            diff = (phi - mean) / std
            dist = (diff ** 2).sum(dim=1).sqrt()
        else:
            cov_inv = self.stats.cov_inv.to(phi.device)
            diff = phi - mean
            dist = torch.sqrt(torch.einsum("bi,ij,bj->b", diff, cov_inv, diff))
        
        return dist.squeeze(0) if single else dist

    def distance(self, phi: torch.Tensor) -> torch.Tensor:
        """Compute distance between phi and normal stats using the configured metric.

        Supported distance_type values:
          - mahalanobis (default): diag/full based on cov_mode
          - euclidean: L2(φ-μ)
          - manhattan: L1(φ-μ)
          - chebyshev: L∞(φ-μ)
          - cosine: 1 - cos(φ, μ)
          - l1_std / zscore_sum: Σ |(φ-μ)/σ|
          - chebyshev_std: max |(φ-μ)/σ|

        Notes:
          - "standardized euclidean" is identical to diag Mahalanobis.
        """
        if self.stats is None:
            raise RuntimeError("ScoreStructureAugmentor has not been fit")

        dt = str(self.distance_type).lower()

        # Aliases
        if dt in {"mahalanobis_diag", "standardized_euclidean", "std_euclidean", "l2_std"}:
            dt = "mahalanobis"

        single = phi.dim() == 1
        if single:
            phi = phi.unsqueeze(0)

        mean = self.stats.mean.to(phi.device)
        diff = phi - mean

        if dt == "mahalanobis":
            dist = self.mahalanobis(phi)
            return dist if not single else dist.squeeze(0)

        if dt == "euclidean":
            dist = torch.linalg.norm(diff, ord=2, dim=1)
            return dist.squeeze(0) if single else dist

        if dt in {"manhattan", "l1"}:
            dist = diff.abs().sum(dim=1)
            return dist.squeeze(0) if single else dist

        if dt in {"chebyshev", "linf", "l_inf"}:
            dist = diff.abs().amax(dim=1)
            return dist.squeeze(0) if single else dist

        if dt in {"l1_std", "zscore_sum", "zscore_l1"}:
            std = self.stats.std.to(phi.device)
            z = diff / std
            dist = z.abs().sum(dim=1)
            return dist.squeeze(0) if single else dist

        if dt in {"chebyshev_std", "linf_std", "zscore_linf"}:
            std = self.stats.std.to(phi.device)
            z = diff / std
            dist = z.abs().amax(dim=1)
            return dist.squeeze(0) if single else dist

        if dt == "cosine":
            # cosine_similarity returns [-1, 1]; distance in [0, 2]
            mean_rep = mean.unsqueeze(0).expand_as(phi)
            sim = F.cosine_similarity(phi, mean_rep, dim=1, eps=1e-8)
            dist = 1.0 - sim
            return dist.squeeze(0) if single else dist

        raise ValueError(
            f"Unknown distance_type: {self.distance_type}. "
            "Supported: mahalanobis, euclidean, manhattan, chebyshev, cosine, l1_std, chebyshev_std"
        )
    
    def augment_score(
        self,
        base_score: torch.Tensor,
        score_map: torch.Tensor,
    ) -> torch.Tensor:
        """Augment base image score with structure-based score."""
        if not self.enable or self.stats is None:
            return base_score
        
        if score_map.dim() == 2:
            phi = self.compute_phi_batch(score_map.unsqueeze(0))
            struct_score = self.distance(phi).squeeze(0)
        else:
            phi = self.compute_phi_batch(score_map)
            struct_score = self.distance(phi)
        
        if self.struct_mode == "struct_only":
            return struct_score
        if self.struct_mode == "base_only":
            return base_score
        return base_score + self.lambda_struct * struct_score
    
    def save(self, path: str) -> None:
        """Save fitted statistics."""
        if self.stats is None:
            raise RuntimeError("Cannot save: stats not fitted")
        data = {
            "mean": self.stats.mean.detach().cpu(),
            "std": self.stats.std.detach().cpu(),
            "cov_inv": None if self.stats.cov_inv is None else self.stats.cov_inv.detach().cpu(),
            "features": self.features,
            "lambda_struct": self.lambda_struct,
            "cov_mode": self.cov_mode,
            "topk_ratio": self.topk_ratio,
            "phi_mode": self.phi_mode,
            "struct_mode": self.struct_mode,
            "distance_type": self.distance_type,
            "auto_lambda": self.auto_lambda,  # Save auto-scaled lambda
        }
        torch.save(data, path)
    
    def load(self, path: str) -> None:
        """Load fitted statistics."""
        data = torch.load(path, map_location="cpu")
        self.stats = ScoreStructureStats(
            mean=data["mean"],
            std=data["std"],
            cov_inv=data.get("cov_inv"),
        )
        self.features = data.get("features", self.features)
        self.lambda_struct = data.get("lambda_struct", self.lambda_struct)
        self.cov_mode = data.get("cov_mode", self.cov_mode)
        self.topk_ratio = data.get("topk_ratio", self.topk_ratio)
        self.phi_mode = data.get("phi_mode", self.phi_mode)
        self.struct_mode = data.get("struct_mode", self.struct_mode)
        self.distance_type = str(data.get("distance_type", getattr(self, "distance_type", "mahalanobis"))).lower()
        self.auto_lambda = data.get("auto_lambda", None)  # Load auto-scaled lambda
