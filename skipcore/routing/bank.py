"""Routing bank builder."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from skipcore.memory.builders.kcenter import KCenterMemoryBuilder
from skipcore.utils.dtype import resolve_dtype
from skipcore.utils.io import save_json


def build_routing_bank(
    embeddings: torch.Tensor,
    bank_size: int,
    seed: int,
    max_samples: Optional[int] = None,
    normalize: str = "l2",
    dtype: str = "fp32",
    method: str = "kcenter",
) -> Tuple[torch.Tensor, Dict[str, object]]:
    """Build routing bank using K-Center or random selection."""
    method_key = str(method).lower()
    data = embeddings
    if method_key in ("kcenter", "k-center", "k_center"):
        if normalize == "l2":
            data = F.normalize(data, p=2, dim=1)
        kcenter = KCenterMemoryBuilder(
            K=bank_size,
            seed=seed,
            max_samples=max_samples,
            dtype=dtype,
        )
        bank = kcenter(data, positions=None)
        bank_embeddings = bank.embeddings
    elif method_key in ("random", "rand"):
        n = data.shape[0]
        rng = np.random.default_rng(seed)
        if max_samples is not None and n > max_samples:
            indices = rng.choice(n, int(max_samples), replace=False)
            idx = torch.as_tensor(indices, device=data.device)
            data = data[idx]
            n = data.shape[0]
        if bank_size >= n:
            bank_embeddings = data
        else:
            indices = rng.choice(n, bank_size, replace=False)
            idx = torch.as_tensor(indices, device=data.device)
            bank_embeddings = data[idx]
        if normalize == "l2":
            bank_embeddings = F.normalize(bank_embeddings, p=2, dim=1)
        bank_embeddings = bank_embeddings.to(dtype=resolve_dtype(dtype))
    else:
        raise ValueError(f"Unsupported routing bank method: {method}")
    meta = {
        "count": int(bank_embeddings.shape[0]),
        "dim": int(bank_embeddings.shape[1]),
        "normalize": normalize,
        "seed": int(seed),
        "max_samples": max_samples,
        "method": method_key,
    }
    return bank_embeddings, meta


def save_routing_bank(
    run_dir: Path,
    embeddings: torch.Tensor,
    meta: Dict[str, object],
    bank_name: str = "routing_bank.npy",
    meta_name: str = "routing_bank.json",
) -> None:
    """Save routing bank to disk."""
    np.save(run_dir / bank_name, embeddings.cpu().numpy())
    meta = dict(meta)
    meta["bank_name"] = bank_name
    save_json(run_dir / meta_name, meta)
