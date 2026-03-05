"""VisA dataset implementation (same structure as MVTec)."""
from __future__ import annotations

from skipcore.data.datasets.mvtec import MVTecDataset
from skipcore.utils.registry import DATASETS


@DATASETS.register("visa")
class VisADataset(MVTecDataset):
    """VisA Anomaly Detection dataset.
    
    Uses the same folder structure as MVTec AD:
    - root/category/train/good/*.png
    - root/category/test/good/*.png
    - root/category/test/<defect_type>/*.png
    - root/category/ground_truth/<defect_type>/*_mask.png
    """
    pass
