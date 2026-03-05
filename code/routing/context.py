"""Routing context builder."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from skipcore.engine import build_inference_backend
from skipcore.utils import get_dataset_categories


@dataclass
class RoutingContext:
    """Container for routing backends."""
    backends: List[object]
    categories: List[str]
    device: torch.device


def build_routing_context(
    cfg: Dict[str, Any],
    routing_root: Path,
    routing_exp: str,
    routing_seed: int,
    routing_bank_name: str,
    routing_backend_type: str,
    routing_normalize: str,
    routing_categories: Optional[Sequence[str]] = None,
    device: Optional[torch.device] = None,
) -> RoutingContext:
    """Build routing context with backends for each category.
    
    NOTE:
    - Always loads routing_bank.npy for routing.
    """
    if routing_categories is None:
        routing_categories = cfg.get("dataset", {}).get("categories", [])
        if not routing_categories:
            dataset_name = cfg.get("dataset", {}).get("name", "")
            routing_categories = get_dataset_categories(dataset_name)
    if not routing_categories:
        raise RuntimeError("routing.enable requires routing.categories or dataset.categories.")
    
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    backends: List[object] = []
    categories: List[str] = []

    for cat in routing_categories:
        cat_name = str(cat)
        routing_bank_path = routing_root / cat_name / routing_exp / f"seed{routing_seed}" / routing_bank_name
        if not routing_bank_path.exists():
            print(f"[WARNING] routing bank not found, skipping category: {cat_name}")
            continue
        
        # Only load routing_bank (~32KB), NOT the full memory_bank (~10MB)
        routing_bank = torch.from_numpy(np.load(routing_bank_path)).to(dtype=torch.float32, device=device)
        routing_backend_cfg = {
            "type": routing_backend_type,
            "normalize_l2": routing_normalize == "l2",
        }
        cat_backend = build_inference_backend(routing_backend_cfg, routing_bank)

        backends.append(cat_backend)
        categories.append(cat_name)

    return RoutingContext(backends=backends, categories=categories, device=device)
