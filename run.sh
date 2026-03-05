#!/bin/bash
# SkipCore Run Script
# Usage: ./run.sh [category] [mode]
# Example: ./run.sh screw train
#          ./run.sh screw eval
#          ./run.sh all train

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="${SCRIPT_DIR}/configs/mvtec_default.yaml"

# Default category
CATEGORY="${1:-screw}"
MODE="${2:-train}"

# All MVTec categories
ALL_CATEGORIES=(
    "bottle" "cable" "capsule" "carpet" "grid"
    "hazelnut" "leather" "metal_nut" "pill" "screw"
    "tile" "toothbrush" "transistor" "wood" "zipper"
)

run_single() {
    local cat="$1"
    local mode="$2"
    
    echo "========================================"
    echo "Running $mode for category: $cat"
    echo "========================================"
    
    # Create temporary config with updated category
    TMP_CONFIG="/tmp/skipcore_${cat}.yaml"
    sed "s/category: .*/category: ${cat}/" "$CONFIG" > "$TMP_CONFIG"
    
    if [ "$mode" == "train" ]; then
        python -m skipcore.cli.train --config "$TMP_CONFIG"
    elif [ "$mode" == "eval" ]; then
        python -m skipcore.cli.eval --config "$TMP_CONFIG"
    elif [ "$mode" == "both" ]; then
        python -m skipcore.cli.train --config "$TMP_CONFIG"
        python -m skipcore.cli.eval --config "$TMP_CONFIG"
    else
        echo "Unknown mode: $mode (use train, eval, or both)"
        exit 1
    fi
    
    rm -f "$TMP_CONFIG"
}

cd "$SCRIPT_DIR"

if [ "$CATEGORY" == "all" ]; then
    for cat in "${ALL_CATEGORIES[@]}"; do
        run_single "$cat" "$MODE"
    done
else
    run_single "$CATEGORY" "$MODE"
fi

echo ""
echo "========================================"
echo "Done!"
echo "========================================"
