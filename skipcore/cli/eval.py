#!/usr/bin/env python
"""
Evaluation CLI for SkipCore.

Usage:
    # Single category
    python -m skipcore.cli.eval --config configs/mvtec_default.yaml
    
    # All categories (benchmark mode)
    python -m skipcore.cli.eval --config configs/mvtec_default.yaml --all
    
    # With FPS/VRAM measurement
    python -m skipcore.cli.eval --config configs/mvtec_default.yaml --all --measure-speed
    
    # Multiple datasets
    python -m skipcore.cli.eval --config configs/mvtec_default.yaml --datasets mvtec visa --all
"""
from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from tqdm import tqdm

from skipcore.data.loaders import build_loader
from skipcore.data.gpu_transforms import preprocess_images, preprocess_masks
from skipcore.engine import build_feature_extractor, build_inference_backend, build_scorer
from skipcore.eval.metrics import image_metrics, industrial_metrics, pixel_metrics
from skipcore.memory.bank import MemoryBank
from skipcore.postprocess.maps import blur_map, patches_to_map
from skipcore.postprocess.thresholds import choose_threshold
from skipcore.viz.heatmap import save_overlay, save_image, save_mask, save_bbox_overlay
from skipcore.scoring.score_structure import ScoreStructureAugmentor
from skipcore.routing.router import (
    default_routing_root,
    grid_patch_indices,
    route_categories,
    sample_patch_indices,
)
from skipcore.routing.context import build_routing_context
from skipcore.utils import (
    load_yaml, save_yaml, save_json,
    set_seed, apply_runtime_settings, make_patch_positions,
    Timer, TimingStats, get_gpu_memory_peak_mb, reset_gpu_memory_stats, get_bank_memory_mb,
    MVTEC_CATEGORIES, VISA_CATEGORIES, get_dataset_categories,
    build_run_dir, ResultStreamer, save_benchmark_results, compute_image_auroc_variants,
)

# Ensure registries are populated
import skipcore.data.datasets  # noqa: F401
from skipcore.models.feature_extractors import vit_patchcore  # noqa: F401
from skipcore.models.backbones import dinov2_multilayer  # noqa: F401
from skipcore.inference import torch_knn, faiss_gpu  # noqa: F401
from skipcore.scoring import knn  # noqa: F401


def log_debug(msg: str, verbose: bool = True) -> None:
    if verbose:
        print(f"[DEBUG] {msg}")


def log_info(msg: str) -> None:
    print(f"[INFO] {msg}")


def log_section(title: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def eval_single_category(
    cfg: Dict[str, Any],
    category: str,
    exp_name: str,
    measure_speed: bool = False,
    warmup_iters: int = 5,
    measure_iters: int = 20,
    enable_viz: bool = True,
    viz_topk: int = 8,
    viz_max_samples: int = 0,
    viz_alpha: float = 0.5,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Evaluate a single category with optional speed measurement."""
    
    cfg = copy.deepcopy(cfg)
    cfg["dataset"]["category"] = category
    cfg["experiment"]["name"] = exp_name
    
    set_seed(cfg.get("experiment", {}).get("seed", 0))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Build run directory
    dataset = cfg["dataset"]["name"]
    seed = cfg["experiment"].get("seed", 0)
    run_dir = build_run_dir(dataset, category, exp_name, seed)

    viz_cfg = cfg.get("viz", {})
    viz_output_dir = viz_cfg.get("output_dir")
    qual_dir = Path(viz_output_dir) if viz_output_dir else run_dir / "qualitative"
    viz_max_samples = int(viz_max_samples)
    save_all_viz = viz_max_samples < 0
    viz_limit = viz_max_samples if viz_max_samples > 0 else 0
    saved_samples = 0
    viz_index = 0
    viz_bbox = bool(viz_cfg.get("bbox", True))
    viz_bbox_quantile = float(viz_cfg.get("bbox_quantile", 0.995))
    viz_bbox_zscore = float(viz_cfg.get("bbox_zscore", 2.5))
    viz_bbox_min_area = int(viz_cfg.get("bbox_min_area", 64))
    viz_bbox_line_width = int(viz_cfg.get("bbox_line_width", 2))
    
    # Load memory bank
    bank_path = run_dir / "memory_bank.pt"
    if not bank_path.exists():
        log_debug(f"Memory bank not found: {bank_path}", verbose)
        return {}
    
    reset_gpu_memory_stats()
    
    bank = MemoryBank.load(bank_path)
    bank_memory_mb = get_bank_memory_mb(bank.embeddings)
    log_debug(f"Memory bank loaded: {bank.embeddings.shape}, {bank_memory_mb:.2f} MB", verbose)
    
    # Build pipeline
    runtime = cfg.get("runtime", {})
    use_inference_mode = apply_runtime_settings(runtime)
    inference_ctx = torch.inference_mode if use_inference_mode else torch.no_grad
    
    gpu_preprocess = bool(cfg.get("dataset", {}).get("gpu_preprocess", False))
    img_size = int(cfg["dataset"].get("img_size", 224))
    resize = cfg["dataset"].get("resize")
    
    backbone_cfg = cfg.get("backbone", {})
    extractor = build_feature_extractor(cfg["features"], backbone_cfg=backbone_cfg)
    if hasattr(extractor, "backbone"):
        extractor.backbone.to(device)
    
    scoring_cfg = cfg.get("scoring", {})
    backend = build_inference_backend(cfg["inference"], bank.embeddings)
    scorer = build_scorer(scoring_cfg, backend=backend, bank=bank.embeddings, 
                          positions=bank.positions, stats=bank.stats)
    
    # Score structure
    struct_cfg = cfg.get("score_structure", {})
    struct_enabled = bool(struct_cfg.get("enable", False))
    struct_lambda = float(struct_cfg.get("lambda_struct", 0.0))
    struct_auto = bool(struct_cfg.get("lambda_auto_scale", False))
    
    struct_augmentor = None
    if struct_enabled:
        struct_stats_path = run_dir / "score_structure.pt"
        struct_augmentor = ScoreStructureAugmentor(
            enable=True,
            lambda_struct=struct_lambda,
            cov_mode=str(struct_cfg.get("cov_mode", "diag")),
            features=struct_cfg.get("features", None),
            topk_ratio=float(struct_cfg.get("topk_ratio", 0.01)),
            phi_mode=struct_cfg.get("phi_mode", None),
            struct_mode=str(struct_cfg.get("struct_mode", "combined")),
        )
        if struct_stats_path.exists():
            struct_augmentor.load(str(struct_stats_path))
        if struct_auto and struct_augmentor.auto_lambda is not None:
            struct_augmentor.lambda_struct = struct_augmentor.auto_lambda
        struct_lambda = struct_augmentor.lambda_struct
    
    # Routing
    routing_cfg = cfg.get("routing", {})
    routing_enabled = bool(routing_cfg.get("enable", False))
    routing_select_bank = bool(routing_cfg.get("select_bank", True))
    routing_backends = []
    routing_cat_names = []
    routing_root = None
    routing_seed = int(routing_cfg.get("seed", seed))
    
    if routing_enabled:
        bank_root_value = routing_cfg.get("bank_root", None)
        if bank_root_value is None or str(bank_root_value).strip() == "":
            bank_root_value = default_routing_root(run_dir)
        routing_root = Path(bank_root_value)
        
        routing_categories = routing_cfg.get("categories", None) or get_dataset_categories(dataset)
        
        try:
            ctx = build_routing_context(
                cfg=cfg,
                routing_root=routing_root,
                routing_exp=exp_name,
                routing_seed=routing_seed,
                routing_bank_name=routing_cfg.get("bank_name", "routing_bank.npy"),
                routing_backend_type=routing_cfg.get("backend", "torch_knn"),
                routing_normalize=routing_cfg.get("normalize", "l2"),
                routing_categories=routing_categories,
                device=device,
            )
            routing_backends = ctx.backends
            routing_cat_names = ctx.categories
        except Exception:
            routing_enabled = False
    
    loader = build_loader(cfg["dataset"], split="test", shuffle=False)
    
    # ==================== EVALUATION ====================
    all_base_scores = []
    all_struct_scores = []
    all_final_scores = []
    all_labels = []
    all_paths = []
    pixel_maps = []
    pixel_masks = []
    
    routing_correct = 0
    routing_total = 0
    
    # Visualization
    use_topk = enable_viz and viz_topk > 0
    top_fp: List[tuple] = []
    top_fn: List[tuple] = []
    
    # Timing
    timing_stats = TimingStats() if measure_speed else None
    
    batch_idx = 0
    desc = f"Eval {category}" if verbose else None
    for images, labels, masks, paths in tqdm(loader, desc=desc, leave=False, disable=not verbose):
        batch_idx += 1
        
        if gpu_preprocess:
            images = preprocess_images(images, img_size, resize, device)
            if masks is not None:
                masks = preprocess_masks(masks, img_size, resize, device).cpu()
        else:
            images = images.to(device)
        
        # Timing
        should_measure = measure_speed and warmup_iters < batch_idx <= warmup_iters + measure_iters
        
        with inference_ctx():
            # Extract features
            if should_measure:
                with Timer() as t_extract:
                    patches = extractor(images)
                extract_ms = t_extract.elapsed_ms
            else:
                patches = extractor(images)
                extract_ms = 0.0
            
            positions = None
            if extractor.last_grid_shape is not None:
                grid = extractor.last_grid_shape
                coords = make_patch_positions(grid, device=patches.device, dtype=patches.dtype)
                positions = coords.repeat(patches.shape[0], 1).reshape(patches.shape[0], -1, 2)
            
            # Routing
            if routing_enabled and routing_backends:
                routing_grid_size = routing_cfg.get("grid_size", None)
                if routing_grid_size is not None and extractor.last_grid_shape is not None:
                    patch_indices = grid_patch_indices(extractor.last_grid_shape, routing_grid_size, patches.device)
                else:
                    patch_indices = sample_patch_indices(
                        patches.shape[1],
                        int(routing_cfg.get("patch_samples", 0)),
                        int(routing_cfg.get("seed", 0)),
                        patches.device
                    )
                
                routed = route_categories(
                    patches,
                    routing_backends,
                    patch_indices,
                    str(routing_cfg.get("aggregate", "huber")).lower(),
                    float(routing_cfg.get("trim_percent", 0.0) or 0.0),
                    float(routing_cfg.get("huber_delta", 1.0) or 1.0),
                    float(routing_cfg.get("log_cosh_scale", 1.0) or 1.0),
                )
                
                if category in routing_cat_names:
                    gt_idx = routing_cat_names.index(category)
                    routing_correct += int((routed == gt_idx).sum().item())
                    routing_total += int(routed.numel())
            
            # Score
            if should_measure:
                with Timer() as t_knn:
                    if routing_enabled and routing_select_bank and routing_backends and routing_root is not None:
                        patch_scores = patches.new_zeros(patches.shape[0], patches.shape[1])
                        base_image_scores = patches.new_zeros(patches.shape[0])
                        unique_idx = torch.unique(routed).tolist()
                        for idx in unique_idx:
                            if idx < 0 or idx >= len(routing_cat_names):
                                continue
                            cat_name = routing_cat_names[int(idx)]
                            bank_path = routing_root / cat_name / exp_name / f"seed{routing_seed}" / "memory_bank.pt"
                            if not bank_path.exists():
                                continue
                            cat_bank = MemoryBank.load(bank_path)
                            cat_backend = build_inference_backend(cfg["inference"], cat_bank.embeddings)
                            cat_scorer = build_scorer(
                                cfg["scoring"],
                                backend=cat_backend,
                                bank=cat_bank.embeddings,
                                positions=cat_bank.positions,
                                stats=cat_bank.stats,
                            )
                            mask = routed == idx
                            if not mask.any():
                                continue
                            sub_patches = patches[mask]
                            sub_positions = positions[mask] if positions is not None else None
                            sub_scores, sub_image = cat_scorer.score(sub_patches, positions=sub_positions)
                            patch_scores[mask] = sub_scores
                            base_image_scores[mask] = sub_image
                            del cat_bank, cat_backend, cat_scorer
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                    else:
                        patch_scores, base_image_scores = scorer.score(patches, positions=positions)
                knn_ms = t_knn.elapsed_ms
            else:
                if routing_enabled and routing_select_bank and routing_backends and routing_root is not None:
                    patch_scores = patches.new_zeros(patches.shape[0], patches.shape[1])
                    base_image_scores = patches.new_zeros(patches.shape[0])
                    unique_idx = torch.unique(routed).tolist()
                    for idx in unique_idx:
                        if idx < 0 or idx >= len(routing_cat_names):
                            continue
                        cat_name = routing_cat_names[int(idx)]
                        bank_path = routing_root / cat_name / exp_name / f"seed{routing_seed}" / "memory_bank.pt"
                        if not bank_path.exists():
                            continue
                        cat_bank = MemoryBank.load(bank_path)
                        cat_backend = build_inference_backend(cfg["inference"], cat_bank.embeddings)
                        cat_scorer = build_scorer(
                            cfg["scoring"],
                            backend=cat_backend,
                            bank=cat_bank.embeddings,
                            positions=cat_bank.positions,
                            stats=cat_bank.stats,
                        )
                        mask = routed == idx
                        if not mask.any():
                            continue
                        sub_patches = patches[mask]
                        sub_positions = positions[mask] if positions is not None else None
                        sub_scores, sub_image = cat_scorer.score(sub_patches, positions=sub_positions)
                        patch_scores[mask] = sub_scores
                        base_image_scores[mask] = sub_image
                        del cat_bank, cat_backend, cat_scorer
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                else:
                    patch_scores, base_image_scores = scorer.score(patches, positions=positions)
                knn_ms = 0.0
        
        all_base_scores.extend(base_image_scores.cpu().numpy().tolist())
        all_paths.extend(paths)
        
        # Struct augmentation
        final_image_scores = base_image_scores
        if struct_augmentor is not None and extractor.last_grid_shape is not None:
            score_maps = patches_to_map(patch_scores, extractor.last_grid_shape, img_size)
            score_maps = blur_map(
                score_maps,
                float(cfg.get("postprocess", {}).get("blur_sigma", 0)),
                use_torch=bool(cfg.get("postprocess", {}).get("blur_torch", False)),
            )
            
            phi = struct_augmentor.compute_phi_batch(score_maps.squeeze(1))
            if struct_augmentor.stats is not None and struct_augmentor.stats.mean is not None:
                struct_contribution = struct_augmentor.mahalanobis(phi)
                all_struct_scores.extend(struct_contribution.cpu().numpy().tolist())
            
            final_image_scores = struct_augmentor.augment_score(base_image_scores, score_maps.squeeze(1))
        
        all_final_scores.extend(final_image_scores.cpu().numpy().tolist())
        all_labels.extend(labels.numpy().tolist())
        
        # Pixel maps and postprocess timing
        if should_measure:
            with Timer() as t_post:
                if extractor.last_grid_shape is not None:
                    maps = patches_to_map(patch_scores, extractor.last_grid_shape, img_size)
                    maps = blur_map(
                        maps,
                        float(cfg.get("postprocess", {}).get("blur_sigma", 0)),
                        use_torch=bool(cfg.get("postprocess", {}).get("blur_torch", False)),
                    )
                    maps_cpu = maps.cpu()
            postprocess_ms = t_post.elapsed_ms
            
            batch_size = images.shape[0]
            timing_stats.add_sample(
                extract_ms / batch_size,
                knn_ms / batch_size,
                postprocess_ms / batch_size,
                (extract_ms + knn_ms + postprocess_ms) / batch_size,
            )
        else:
            if extractor.last_grid_shape is not None:
                maps = patches_to_map(patch_scores, extractor.last_grid_shape, img_size)
                maps = blur_map(
                    maps,
                    float(cfg.get("postprocess", {}).get("blur_sigma", 0)),
                    use_torch=bool(cfg.get("postprocess", {}).get("blur_torch", False)),
                )
                maps_cpu = maps.cpu()
            else:
                maps_cpu = None
        
        # Collect pixel maps
        if maps_cpu is not None:
            for i in range(maps_cpu.shape[0]):
                mask_i = masks[i] if masks is not None else None
                if mask_i is not None:
                    pixel_maps.append(maps_cpu[i].squeeze(0).numpy())
                    pixel_masks.append(mask_i.squeeze(0).numpy())
                
                # Visualization
                if enable_viz:
                    label = int(labels[i].item())
                    score = float(final_image_scores[i].item())
                    if save_all_viz or (viz_limit > 0 and saved_samples < viz_limit):
                        rel = Path(paths[i])
                        base = f"{viz_index:06d}_score_{score:.4f}_label_{label}__{rel.parent.name}__{rel.stem}"
                        out_dir = qual_dir / "all"
                        save_image(images[i].cpu(), out_dir / f"{base}__orig.png")
                        save_mask(mask_i.cpu() if mask_i is not None else None, out_dir / f"{base}__mask.png")
                        save_overlay(images[i].cpu(), maps_cpu[i], out_dir / f"{base}__overlay.png", alpha=viz_alpha)
                        if viz_bbox:
                            save_bbox_overlay(
                                images[i].cpu(),
                                maps_cpu[i],
                                out_dir / f"{base}__bbox.png",
                                quantile=viz_bbox_quantile,
                                zscore=viz_bbox_zscore,
                                min_area=viz_bbox_min_area,
                                line_width=viz_bbox_line_width,
                            )
                        saved_samples += 1
                    if use_topk:
                        item = (score, paths[i], images[i].cpu(), maps_cpu[i], mask_i)
                        if label == 0:  # Normal - false positive if high score
                            top_fp.append(item)
                            top_fp = sorted(top_fp, key=lambda x: x[0], reverse=True)[:viz_topk]
                        else:  # Anomaly - false negative if low score
                            top_fn.append(item)
                            top_fn = sorted(top_fn, key=lambda x: x[0])[:viz_topk]
                    viz_index += 1
    
    # ==================== COMPUTE METRICS ====================
    base_scores_np = np.asarray(all_base_scores, dtype=np.float32)
    final_scores_np = np.asarray(all_final_scores, dtype=np.float32)
    labels_np = np.asarray(all_labels, dtype=np.int64)
    struct_scores_np = np.asarray(all_struct_scores, dtype=np.float32) if all_struct_scores else None
    
    # AUROC variants
    variants = compute_image_auroc_variants(base_scores_np, struct_scores_np, labels_np, struct_lambda)
    metrics = image_metrics(final_scores_np, labels_np)
    metrics.update(variants)
    
    # Industrial metrics
    threshold_cfg = cfg.get("postprocess", {}).get("threshold", None)
    if threshold_cfg is not None:
        threshold_info = choose_threshold(final_scores_np, labels_np, threshold_cfg)
        metrics.update(threshold_info)
        metrics.update(industrial_metrics(final_scores_np, labels_np, threshold=threshold_info.get("threshold")))
    else:
        metrics.update(industrial_metrics(final_scores_np, labels_np))
    
    # Pixel metrics
    if pixel_maps and pixel_masks:
        maps_np = np.stack(pixel_maps, axis=0)
        masks_np = np.stack(pixel_masks, axis=0)
        fpr_limit = float(cfg.get("eval", {}).get("pixel_fpr_limit", 0.3))
        pixel_m = pixel_metrics(maps_np, masks_np, fpr_limit=fpr_limit, compute_pro=True)
        metrics.update(pixel_m)
    
    # Routing
    if routing_total > 0:
        metrics["routing_acc"] = float(routing_correct / routing_total)
    
    # Timing
    if timing_stats is not None:
        metrics.update(timing_stats.to_dict())
    
    # Memory
    metrics["bank_memory_mb"] = bank_memory_mb
    metrics["gpu_peak_mb"] = get_gpu_memory_peak_mb()
    
    # Metadata
    metrics["category"] = category
    metrics["dataset"] = dataset
    metrics["exp_name"] = exp_name
    metrics["seed"] = seed
    metrics["routing_agg"] = str(routing_cfg.get("aggregate", "huber"))
    metrics["coreset_pct"] = float(cfg.get("memory", {}).get("percentage", 0.01)) * 100
    metrics["layers"] = str(cfg.get("backbone", {}).get("layers", []))
    metrics["bank_size"] = int(routing_cfg.get("bank_size", 0))
    metrics["timestamp"] = datetime.now().isoformat()
    
    # Save metrics (JSON and CSV)
    run_dir.mkdir(parents=True, exist_ok=True)
    save_json(run_dir / "metrics.json", metrics)
    
    # Save metrics CSV with same format as benchmark
    metrics_csv = run_dir / "metrics.csv"
    csv_fields = [
        "exp_name", "routing_agg", "dataset", "category", "seed",
        "coreset_pct", "layers", "bank_size",
        "image_auroc", "image_ap", "image_f1_max",
        "i_auroc_base", "i_auroc_struct_only", "i_auroc_hybrid",
        "pixel_auroc", "pixel_ap", "pixel_f1_max", "pixel_aupro", "pixel_pro",
        "routing_acc",
        "extract_ms", "knn_ms", "postprocess_ms", "total_ms", "fps",
        "bank_memory_mb", "gpu_peak_mb",
    ]
    with metrics_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerow(metrics)
    
    # Save scores CSV
    scores_csv = run_dir / "scores.csv"
    with scores_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        if struct_scores_np is not None and len(struct_scores_np) == len(all_paths):
            writer.writerow(["path", "label", "base_score", "struct_score", "final_score"])
            for p, y, bs, ss, fs in zip(all_paths, all_labels, all_base_scores, all_struct_scores, all_final_scores):
                writer.writerow([p, int(y), float(bs), float(ss), float(fs)])
        else:
            writer.writerow(["path", "label", "score"])
            for p, y, s in zip(all_paths, all_labels, all_final_scores):
                writer.writerow([p, int(y), float(s)])
    
    # Save visualizations (top-k FP/FN)
    if enable_viz and (top_fp or top_fn):
        qual_dir.mkdir(parents=True, exist_ok=True)
        
        def _save_items(items: List[tuple], kind: str) -> None:
            out_dir = qual_dir / "topk"
            for score, path, image, amap, mask in items:
                rel = Path(path)
                base = f"{kind}_score_{score:.4f}__{rel.parent.name}__{rel.stem}"
                save_image(image, out_dir / f"{base}__orig.png")
                save_mask(mask.cpu() if mask is not None else None, out_dir / f"{base}__mask.png")
                save_overlay(image, amap, out_dir / f"{base}__overlay.png", alpha=viz_alpha)
                if viz_bbox:
                    save_bbox_overlay(
                        image,
                        amap,
                        out_dir / f"{base}__bbox.png",
                        quantile=viz_bbox_quantile,
                        zscore=viz_bbox_zscore,
                        min_area=viz_bbox_min_area,
                        line_width=viz_bbox_line_width,
                    )
        
        _save_items(top_fp, "fp")
        _save_items(top_fn, "fn")
    
    return metrics


def print_results(metrics: Dict[str, Any], category: str) -> None:
    """Print formatted results for a category."""
    print(f"\n📊 RESULTS: {category}")
    print("-" * 50)
    print(f"  Image AUROC:    {metrics.get('image_auroc', 0)*100:.2f}%")
    print(f"  Image AP:       {metrics.get('image_ap', 0)*100:.2f}%")
    print(f"  Image F1-max:   {metrics.get('image_f1_max', 0)*100:.2f}%")
    print(f"  Pixel AUROC:    {metrics.get('pixel_auroc', 0)*100:.2f}%")
    print(f"  Pixel AP:       {metrics.get('pixel_ap', 0)*100:.2f}%")
    print(f"  Pixel F1-max:   {metrics.get('pixel_f1_max', 0)*100:.2f}%")
    print(f"  Pixel AUPRO:    {metrics.get('pixel_aupro', 0)*100:.2f}%")
    if "routing_acc" in metrics:
        print(f"  Routing Acc:    {metrics.get('routing_acc', 0)*100:.1f}%")
    if "fps" in metrics:
        print(f"  FPS:            {metrics.get('fps', 0):.1f}")
        print(f"  VRAM Peak:      {metrics.get('gpu_peak_mb', 0):.1f} MB")


def main() -> None:
    parser = argparse.ArgumentParser(description="SkipCore Evaluation CLI")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument("--category", default=None, help="Override category (single mode)")
    parser.add_argument("--all", action="store_true", help="Evaluate all categories")
    parser.add_argument("--datasets", nargs="+", default=None, help="Datasets to evaluate (with --all)")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Seeds to evaluate")
    parser.add_argument("--exp-name", default=None, help="Override experiment name")
    parser.add_argument("--output-dir", default=None, help="Output directory for benchmark results")
    
    # Speed measurement
    parser.add_argument("--measure-speed", action="store_true", help="Measure FPS and timing")
    parser.add_argument("--warmup", type=int, default=5, help="Warmup iterations for timing")
    parser.add_argument("--measure-iters", type=int, default=20, help="Measurement iterations")
    
    # Visualization
    parser.add_argument("--no-viz", action="store_true", help="Disable visualization generation")
    parser.add_argument("--viz-topk", type=int, default=8, help="Top-k FP/FN to visualize")
    parser.add_argument(
        "--viz-max-samples",
        type=int,
        default=0,
        help="Save per-sample visualizations (orig/mask/overlay). 0 disables, -1 saves all.",
    )
    
    # Output
    parser.add_argument("--verbose", action="store_true", default=True, help="Verbose output")
    parser.add_argument("--quiet", action="store_true", help="Quiet mode")
    args = parser.parse_args()
    
    verbose = args.verbose and not args.quiet
    cfg = load_yaml(args.config)
    
    # Determine experiment name
    if args.exp_name:
        exp_name = args.exp_name
    else:
        exp_name = cfg.get("experiment", {}).get("name", "skipcore_v1")
    
    # Determine seeds
    seeds = args.seeds or [cfg.get("experiment", {}).get("seed", 0)]
    
    if args.all:
        # Benchmark mode: evaluate all categories
        datasets = args.datasets or [cfg["dataset"]["name"]]
        
        log_section("SKIPCORE EVALUATION (BENCHMARK MODE)")
        print(f"[INFO] Datasets: {datasets}")
        print(f"[INFO] Seeds: {seeds}")
        print(f"[INFO] Experiment: {exp_name}")
        print(f"[INFO] Measure Speed: {args.measure_speed}")
        
        # Setup result streaming
        if args.output_dir:
            output_dir = Path(args.output_dir)
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_dir = Path("benchmark_results") / timestamp
        
        output_dir.mkdir(parents=True, exist_ok=True)
        streamer = ResultStreamer(output_dir)
        
        all_results = []
        
        for dataset in datasets:
            categories = get_dataset_categories(dataset)
            cfg_copy = copy.deepcopy(cfg)
            cfg_copy["dataset"]["name"] = dataset
            
            if dataset == "visa":
                cfg_copy["dataset"]["root"] = cfg["dataset"].get(
                    "visa_root", "/media/jjack/Extreme SSD/dataset/visa/visa_mvtec"
                )
            
            for seed in seeds:
                cfg_copy["experiment"]["seed"] = seed
                
                log_section(f"{dataset.upper()} (seed={seed})")
                
                for cat in tqdm(categories, desc=f"Eval {dataset}"):
                    try:
                        metrics = eval_single_category(
                            cfg_copy, cat, exp_name,
                            measure_speed=args.measure_speed,
                            warmup_iters=args.warmup,
                            measure_iters=args.measure_iters,
                            enable_viz=not args.no_viz,
                            viz_topk=args.viz_topk,
                            viz_max_samples=args.viz_max_samples,
                            verbose=False,
                        )
                        if metrics:
                            metrics["seed"] = seed
                            all_results.append(metrics)
                            streamer.write(metrics)
                            if verbose:
                                auroc = metrics.get('image_auroc', 0) * 100
                                fps = metrics.get('fps', None)
                                fps_str = f", FPS: {fps:.1f}" if fps else ""
                                print(f"  ✅ {cat}: I-AUROC {auroc:.2f}%{fps_str}")
                    except Exception as e:
                        print(f"  ❌ {cat}: {e}")
        
        streamer.close()
        
        # Save summary results
        save_benchmark_results(output_dir, all_results, cfg, datasets)
        
        print(f"\n✅ Benchmark complete! Results in: {output_dir}")
    else:
        # Single category mode
        category = args.category or cfg["dataset"].get("category", "screw")
        
        log_section("SKIPCORE EVALUATION")
        log_info(f"Category: {category}")
        log_info(f"Dataset: {cfg['dataset']['name']}")
        log_info(f"Experiment: {exp_name}")
        
        for seed in seeds:
            cfg["experiment"]["seed"] = seed
            metrics = eval_single_category(
                cfg, category, exp_name,
                measure_speed=args.measure_speed,
                warmup_iters=args.warmup,
                measure_iters=args.measure_iters,
                enable_viz=not args.no_viz,
                viz_topk=args.viz_topk,
                viz_max_samples=args.viz_max_samples,
                verbose=verbose,
            )
            
            if metrics:
                print_results(metrics, category)
                run_dir = build_run_dir(cfg["dataset"]["name"], category, exp_name, seed)
                print(f"\n💾 Results saved to: {run_dir}")


if __name__ == "__main__":
    main()
