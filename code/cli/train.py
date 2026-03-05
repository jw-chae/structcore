#!/usr/bin/env python
"""
Training CLI for SkipCore.

Usage:
    # Single category
    python -m skipcore.cli.train --config configs/mvtec_default.yaml
    
    # All categories (benchmark mode)
    python -m skipcore.cli.train --config configs/mvtec_default.yaml --all
    
    # Multiple datasets
    python -m skipcore.cli.train --config configs/mvtec_default.yaml --datasets mvtec visa --all
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from tqdm import tqdm

from skipcore.data.loaders import build_loader
from skipcore.data.gpu_transforms import preprocess_images
from skipcore.engine import build_feature_extractor, build_memory_builder, build_inference_backend, build_scorer
from skipcore.memory.bank import MemoryBank
from skipcore.postprocess.maps import blur_map, patches_to_map
from skipcore.routing.bank import build_routing_bank, save_routing_bank
from skipcore.scoring.score_structure import ScoreStructureAugmentor
from skipcore.utils import (
    load_yaml, save_yaml, save_json,
    set_seed, apply_runtime_settings, make_patch_positions,
    MVTEC_CATEGORIES, VISA_CATEGORIES, get_dataset_categories,
    build_run_dir, build_exp_name,
)

# Ensure registries are populated
import skipcore.data.datasets  # noqa: F401
from skipcore.models.feature_extractors import vit_patchcore  # noqa: F401
from skipcore.models.backbones import dinov2_multilayer  # noqa: F401
from skipcore.memory.builders import approx_greedy_coreset, kcenter  # noqa: F401
from skipcore.inference import torch_knn, faiss_gpu  # noqa: F401


def log_debug(msg: str, verbose: bool = True) -> None:
    if verbose:
        print(f"[DEBUG] {msg}")


def log_info(msg: str) -> None:
    print(f"[INFO] {msg}")


def log_section(title: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def train_single_category(
    cfg: Dict[str, Any],
    category: str,
    exp_name: str,
    verbose: bool = True,
) -> Path:
    """Train a single category and return the run directory."""
    
    cfg = copy.deepcopy(cfg)
    cfg["dataset"]["category"] = category
    cfg["experiment"]["name"] = exp_name
    
    set_seed(cfg.get("experiment", {}).get("seed", 0))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    runtime = cfg.get("runtime", {})
    use_inference_mode = apply_runtime_settings(runtime)
    inference_ctx = torch.inference_mode if use_inference_mode else torch.no_grad
    gpu_preprocess = bool(cfg.get("dataset", {}).get("gpu_preprocess", False))
    img_size = int(cfg["dataset"].get("img_size", 224))
    resize = cfg["dataset"].get("resize")
    
    # Build run directory
    dataset = cfg["dataset"]["name"]
    seed = cfg["experiment"].get("seed", 0)
    run_dir = build_run_dir(dataset, category, exp_name, seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    
    log_debug(f"Run directory: {run_dir}", verbose)
    
    # Feature extractor
    backbone_cfg = cfg.get("backbone", {})
    extractor = build_feature_extractor(cfg["features"], backbone_cfg=backbone_cfg)
    if hasattr(extractor, "backbone"):
        extractor.backbone.to(device)
    log_debug(f"Backbone: {backbone_cfg.get('model_name', 'unknown')}", verbose)
    
    # Data loader
    loader = build_loader(cfg["dataset"], split="train", shuffle=False)
    log_debug(f"Train loader: {len(loader)} batches", verbose)
    
    # Memory builder
    memory_cfg = cfg["memory"]
    builder = build_memory_builder(memory_cfg)
    log_debug(f"Memory type: {memory_cfg.get('type', 'unknown')}", verbose)
    
    # Extract features
    all_patches: List[torch.Tensor] = []
    all_positions: List[torch.Tensor] = []
    total_patches = 0
    
    desc = f"Train {category}" if verbose else None
    for images, _, _, _ in tqdm(loader, desc=desc, leave=False, disable=not verbose):
        if gpu_preprocess:
            images = preprocess_images(images, img_size, resize, device)
        else:
            images = images.to(device)
        
        with inference_ctx():
            patches = extractor(images)
        
        flat = patches.reshape(-1, patches.shape[-1])
        all_patches.append(flat.cpu())
        total_patches += flat.shape[0]
        
        if extractor.last_grid_shape is not None:
            grid = extractor.last_grid_shape
            coords = make_patch_positions(grid, device=patches.device, dtype=patches.dtype)
            coords = coords.repeat(patches.shape[0], 1)
            all_positions.append(coords.cpu())
    
    all_patches = torch.cat(all_patches, dim=0)
    positions = torch.cat(all_positions, dim=0) if all_positions else None
    log_debug(f"Total patches: {total_patches}, Feature dim: {all_patches.shape[1]}", verbose)
    
    # Coreset sampling
    bank = builder(all_patches, positions)
    log_debug(f"Coreset size: {bank.embeddings.shape[0]} ({100 * bank.embeddings.shape[0] / total_patches:.1f}%)", verbose)
    
    # Save memory bank and config
    save_yaml(run_dir / "config.yaml", cfg)
    bank.save(run_dir / "memory_bank.pt")
    
    bank_bytes = bank.embeddings.element_size() * bank.embeddings.nelement()
    bank_stats = {
        "count": int(bank.embeddings.shape[0]),
        "dim": int(bank.embeddings.shape[1]),
        "dtype": str(bank.embeddings.dtype),
        "size_mib": float(bank_bytes) / (1024**2),
        "total_patches": total_patches,
        "compression_ratio": float(total_patches / bank.embeddings.shape[0]),
    }
    save_json(run_dir / "bank_stats.json", bank_stats)
    log_debug(f"Memory bank saved: {bank_stats['size_mib']:.2f} MB", verbose)
    
    # Routing bank
    routing_cfg = cfg.get("routing", {})
    routing_bank_size = int(routing_cfg.get("bank_size", 0) or 0)
    
    if routing_bank_size > 0:
        routing_seed = int(routing_cfg.get("seed", seed))
        routing_norm = routing_cfg.get("normalize", "l2")
        routing_method = routing_cfg.get("method", "kcenter")
        routing_source = str(routing_cfg.get("source", "full")).lower()
        
        if routing_source in ("coreset", "memory", "memory_bank", "bank"):
            routing_embeddings = bank.embeddings
            routing_source = "coreset"
        else:
            routing_embeddings = all_patches
            routing_source = "full"
        
        routing_bank, routing_meta = build_routing_bank(
            embeddings=routing_embeddings,
            bank_size=routing_bank_size,
            seed=routing_seed,
            max_samples=routing_cfg.get("max_samples", None),
            normalize=routing_norm,
            dtype="fp32",
            method=routing_method,
        )
        routing_meta["source"] = routing_source
        save_routing_bank(run_dir=run_dir, embeddings=routing_bank, meta=routing_meta)
        log_debug(f"Routing bank saved: {routing_bank.shape}", verbose)
    
    # Fit score structure stats if enabled
    struct_cfg = cfg.get("score_structure", {})
    struct_enabled = bool(struct_cfg.get("enable", False))
    
    if struct_enabled:
        log_debug("Fitting score structure stats...", verbose)
        struct_stats_path = run_dir / "score_structure.pt"
        auto_scale = bool(struct_cfg.get("lambda_auto_scale", False))
        struct_augmentor = ScoreStructureAugmentor(
            enable=True,
            lambda_struct=float(struct_cfg.get("lambda_struct", 0.05)),
            cov_mode=str(struct_cfg.get("cov_mode", "diag")),
            features=struct_cfg.get("features", None),
            topk_ratio=float(struct_cfg.get("topk_ratio", 0.01)),
            phi_mode=struct_cfg.get("phi_mode", None),
            struct_mode=str(struct_cfg.get("struct_mode", "combined")),
        )
        
        # Build scorer for fit
        backend = build_inference_backend(cfg["inference"], bank.embeddings)
        scorer = build_scorer(cfg["scoring"], backend=backend, bank=bank.embeddings, 
                              positions=bank.positions, stats=bank.stats)
        
        # Fit on train data
        fit_loader = build_loader(cfg["dataset"], split="train", shuffle=False)
        phi_chunks: List[torch.Tensor] = []
        base_chunks: List[torch.Tensor] = []
        
        for images, _, _, _ in tqdm(fit_loader, desc=f"Fit struct {category}" if verbose else None, 
                                     leave=False, disable=not verbose):
            if gpu_preprocess:
                images = preprocess_images(images, img_size, resize, device)
            else:
                images = images.to(device)
            
            with inference_ctx():
                patches = extractor(images)
                positions_batch = None
                if extractor.last_grid_shape is not None:
                    grid = extractor.last_grid_shape
                    coords = make_patch_positions(grid, device=patches.device, dtype=patches.dtype)
                    positions_batch = coords.repeat(patches.shape[0], 1).reshape(patches.shape[0], -1, 2)
                patch_scores, base_scores = scorer.score(patches, positions=positions_batch)
            
            if extractor.last_grid_shape is not None:
                score_maps = patches_to_map(patch_scores, extractor.last_grid_shape, img_size)
                score_maps = blur_map(
                    score_maps,
                    float(cfg.get("postprocess", {}).get("blur_sigma", 0)),
                    use_torch=bool(cfg.get("postprocess", {}).get("blur_torch", False)),
                )
                phi = struct_augmentor.compute_phi_batch(score_maps.squeeze(1)).detach().cpu()
                phi_chunks.append(phi)
                base_chunks.append(base_scores.detach().cpu())
        
        if phi_chunks:
            phi_matrix = torch.cat(phi_chunks, dim=0)
            struct_augmentor.fit_from_phi(phi_matrix)
            if auto_scale and base_chunks:
                base_scores = torch.cat(base_chunks, dim=0)
                struct_scores = struct_augmentor.mahalanobis(phi_matrix)
                sigma_base = base_scores.std()
                sigma_struct = struct_scores.std()
                auto_lambda = float(sigma_base / (sigma_struct + 1e-8))
                struct_augmentor.auto_lambda = auto_lambda
                struct_augmentor.lambda_struct = auto_lambda
            struct_augmentor.save(str(struct_stats_path))
            log_debug(f"Score structure stats saved", verbose)
    
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="SkipCore Training CLI")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument("--category", default=None, help="Override category (single mode)")
    parser.add_argument("--all", action="store_true", help="Train all categories")
    parser.add_argument("--datasets", nargs="+", default=None, help="Datasets to train (with --all)")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Seeds to train")
    parser.add_argument("--exp-name", default=None, help="Override experiment name")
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
        # Benchmark mode: train all categories
        datasets = args.datasets or [cfg["dataset"]["name"]]
        
        log_section("SKIPCORE TRAINING (BENCHMARK MODE)")
        print(f"[INFO] Datasets: {datasets}")
        print(f"[INFO] Seeds: {seeds}")
        print(f"[INFO] Experiment: {exp_name}")
        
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
                
                for cat in tqdm(categories, desc=f"Train {dataset}"):
                    try:
                        run_dir = train_single_category(cfg_copy, cat, exp_name, verbose=False)
                        if verbose:
                            print(f"  ✅ {cat} -> {run_dir}")
                    except Exception as e:
                        print(f"  ❌ {cat}: {e}")
        
        print(f"\n✅ Training complete!")
    else:
        # Single category mode
        category = args.category or cfg["dataset"].get("category", "screw")
        
        log_section("SKIPCORE TRAINING")
        log_info(f"Category: {category}")
        log_info(f"Dataset: {cfg['dataset']['name']}")
        log_info(f"Experiment: {exp_name}")
        
        for seed in seeds:
            cfg["experiment"]["seed"] = seed
            run_dir = train_single_category(cfg, category, exp_name, verbose=verbose)
            print(f"\n✅ Training complete. Output: {run_dir}")


if __name__ == "__main__":
    main()
