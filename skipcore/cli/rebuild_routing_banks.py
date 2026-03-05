#!/usr/bin/env python
"""
Rebuild routing_bank.npy from existing memory_bank.pt (coreset).
Overwrites routing banks in-place under runs/.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Any, Iterable

import torch

from skipcore.memory.bank import MemoryBank
from skipcore.routing.bank import build_routing_bank, save_routing_bank
from skipcore.utils.io import load_yaml


def _iter_run_dirs(runs_root: Path) -> Iterable[Path]:
    for bank_path in runs_root.rglob("memory_bank.pt"):
        yield bank_path.parent


def _load_cfg(run_dir: Path) -> Dict[str, Any]:
    cfg_path = run_dir / "config.yaml"
    if not cfg_path.exists():
        return {}
    try:
        return load_yaml(cfg_path)
    except Exception:
        return {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild routing banks from memory_bank.pt")
    parser.add_argument("--runs-root", default="runs", help="Root runs directory")
    parser.add_argument("--bank-size", type=int, default=None, help="Override routing bank size")
    parser.add_argument("--method", default=None, help="Routing bank method: kcenter|random")
    parser.add_argument("--normalize", default=None, help="Normalize: l2|none")
    parser.add_argument("--seed", type=int, default=None, help="Override routing seed")
    parser.add_argument("--max-samples", type=int, default=None, help="Override routing max_samples")
    parser.add_argument("--bank-name", default="routing_bank.npy", help="Routing bank filename")
    parser.add_argument("--meta-name", default="routing_bank.json", help="Routing meta filename")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing routing bank files")
    parser.add_argument("--dry-run", action="store_true", help="List targets without writing")
    args = parser.parse_args()

    runs_root = Path(args.runs_root)
    if not runs_root.exists():
        raise SystemExit(f"runs root not found: {runs_root}")

    total = 0
    rebuilt = 0
    skipped = 0

    for run_dir in _iter_run_dirs(runs_root):
        total += 1
        cfg = _load_cfg(run_dir)
        routing_cfg = cfg.get("routing", {})
        exp_cfg = cfg.get("experiment", {})

        bank_size = args.bank_size if args.bank_size is not None else routing_cfg.get("bank_size", None)
        if bank_size is None:
            print(f"[SKIP] {run_dir} (no routing.bank_size)")
            skipped += 1
            continue

        method = args.method if args.method is not None else routing_cfg.get("method", "kcenter")
        normalize = args.normalize if args.normalize is not None else routing_cfg.get("normalize", "l2")
        seed = args.seed if args.seed is not None else routing_cfg.get("seed", exp_cfg.get("seed", 0))
        max_samples = args.max_samples if args.max_samples is not None else routing_cfg.get("max_samples", None)

        out_bank = run_dir / args.bank_name
        out_meta = run_dir / args.meta_name
        if (out_bank.exists() or out_meta.exists()) and not args.overwrite:
            print(f"[SKIP] {run_dir} (exists, use --overwrite)")
            skipped += 1
            continue

        if args.dry_run:
            print(f"[DRY] {run_dir} -> {out_bank.name}")
            rebuilt += 1
            continue

        bank_path = run_dir / "memory_bank.pt"
        if not bank_path.exists():
            print(f"[SKIP] {run_dir} (missing memory_bank.pt)")
            skipped += 1
            continue

        mem = MemoryBank.load(bank_path)
        routing_bank, routing_meta = build_routing_bank(
            embeddings=mem.embeddings,
            bank_size=int(bank_size),
            seed=int(seed),
            max_samples=max_samples,
            normalize=str(normalize),
            dtype="fp32",
            method=str(method),
        )
        routing_meta["source"] = "coreset"
        routing_meta["bank_size"] = int(bank_size)
        routing_meta["normalize"] = str(normalize)
        routing_meta["seed"] = int(seed)
        routing_meta["max_samples"] = max_samples

        save_routing_bank(
            run_dir=run_dir,
            embeddings=routing_bank,
            meta=routing_meta,
            bank_name=args.bank_name,
            meta_name=args.meta_name,
        )
        print(f"[OK] {run_dir} -> {out_bank.name} ({routing_bank.shape[0]}x{routing_bank.shape[1]})")
        rebuilt += 1

        # Free memory between runs
        del mem, routing_bank
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\nDone. total={total} rebuilt={rebuilt} skipped={skipped}")


if __name__ == "__main__":
    main()
