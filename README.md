# Structcore

Structcore is a memory-based anomaly detection pipeline built around PatchCore-style kNN scoring, with optional:
- category routing,
- score-structure image-level refinement,
- qualitative visualization (overlay/mask/bbox).

This repository provides CLI-based train/eval workflows for MVTec-like datasets.

## Tested Environment

Tested in `ad_env` with:
- Python 3.10
- torch 2.5.1 + CUDA 12.1
- torchvision 0.20.1

## Installation

```bash
cd /media/jjack/Extreme\ SSD/paper_codes/Structcore

# 1) Create/activate env
conda create -n ad_env python=3.10 -y
conda activate ad_env

# 2) Install dependencies
pip install -U pip
pip install -r requirements.txt

# 3) Install package (editable)
pip install -e .
```

### Optional: FAISS backend

Default config may use `inference.type: faiss_gpu`.
If FAISS is not available, either:
1. install FAISS GPU, or
2. set `inference.type: torch_knn` in your YAML.

## Dataset Format

MVTec/VisA-style folder layout is expected:

```text
<root>/<category>/train/good/*.png
<root>/<category>/test/good/*.png
<root>/<category>/test/<defect_type>/*.png
<root>/<category>/ground_truth/<defect_type>/*_mask.png  # optional
```

Notes:
- This code currently scans `*.png` files.
- If mask files are missing, image-level evaluation still works, and pixel-level metrics can be skipped/limited.

## Quick Start

### 1) Train single category

```bash
python -m Structcore.cli.train --config configs/mvtec_default.yaml --category screw
```

### 2) Evaluate single category

```bash
python -m Structcore.cli.eval --config configs/mvtec_default.yaml --category screw
```

### 3) Train/Eval all standard categories (MVTec/VisA presets)

```bash
python -m Structcore.cli.train --config configs/mvtec_default.yaml --all
python -m Structcore.cli.eval --config configs/mvtec_default.yaml --all
```

### 4) Custom category names (example: geomedical)

For custom category sets, run per category explicitly:

```bash
python -m Structcore.cli.train --config configs/geomedical_full100_trainallga_norouting_bbox.yaml --category DO_504
python -m Structcore.cli.eval --config configs/geomedical_full100_trainallga_norouting_bbox.yaml --category DO_504
```

## Outputs

Main outputs are saved under:

```text
runs/<dataset>/<category>/<experiment_name>/seed<seed>/
```

Typical files:
- `memory_bank.pt`
- `bank_stats.json`
- `routing_bank.npy` / `routing_bank.json` (if routing enabled)
- `score_structure.pt` (if enabled)
- `scores.csv`
- `metrics.csv`, `metrics.json`
- `qualitative/` (overlay/mask/original/bbox visualizations)

## Key Config Switches

- Full memory bank (no coreset compression):
  - `memory.percentage: 1.0`
- Disable routing:
  - `routing.enable: false`
- Disable score-structure refinement (pure PatchCore-style scoring):
  - `score_structure.enable: false`
- Enable bbox visualization:
  - `viz.bbox: true`

## Useful CLI Flags

Train:
- `--config`
- `--category`
- `--all`
- `--datasets`
- `--seeds`
- `--exp-name`

Eval:
- `--config`
- `--category`
- `--all`
- `--datasets`
- `--seeds`
- `--exp-name`
- `--measure-speed`
- `--no-viz`
- `--viz-topk`
- `--viz-max-samples`
