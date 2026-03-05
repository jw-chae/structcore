"""Data loading utilities."""
from typing import Dict, Any, List, Tuple
import inspect

from torch.utils.data import DataLoader
import torch

from skipcore.utils.registry import DATASETS


def build_dataset(cfg: Dict[str, Any], split: str):
    """Build dataset from configuration."""
    dataset_cls = DATASETS.get(cfg["name"])

    kwargs: Dict[str, Any] = dict(
        root=cfg["root"],
        category=cfg["category"],
        split=split,
        img_size=cfg.get("img_size", 224),
        resize=cfg.get("resize"),
        gpu_preprocess=cfg.get("gpu_preprocess", False),
    )

    # Optional dataset-specific parameters
    try:
        sig = inspect.signature(dataset_cls.__init__)
        if "tiling" in sig.parameters and "tiling" in cfg:
            kwargs["tiling"] = cfg.get("tiling")
    except Exception:
        pass

    return dataset_cls(**kwargs)


def _collate_variable(batch: List[Tuple[torch.Tensor, int, torch.Tensor, str]]):
    """Collate function for variable-size images (GPU preprocessing)."""
    images, labels, masks, paths = zip(*batch)
    return list(images), torch.as_tensor(labels), list(masks), list(paths)


def build_loader(cfg: Dict[str, Any], split: str, shuffle: bool) -> DataLoader:
    """Build DataLoader from configuration."""
    dataset = build_dataset(cfg, split)
    num_workers = cfg.get("num_workers", 4)
    gpu_preprocess = cfg.get("gpu_preprocess", False)
    collate_fn = _collate_variable if gpu_preprocess else None
    pin_memory = cfg.get("pin_memory", True)
    persistent_workers = cfg.get("persistent_workers", num_workers > 0)
    
    if num_workers == 0:
        pin_memory = False
        persistent_workers = False
    
    kwargs = dict(
        batch_size=cfg.get("batch_size", 8),
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        collate_fn=collate_fn,
    )
    if num_workers > 0:
        kwargs["prefetch_factor"] = cfg.get("prefetch_factor", 4)
    
    return DataLoader(dataset, **kwargs)
