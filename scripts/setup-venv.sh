#!/usr/bin/env bash
# Create a venv with CPU-only torch and the matching torchvulkan release.
# Usage: setup-venv.sh <venv-dir> [2.16|2.15]
set -euo pipefail

VENV=${1:?usage: setup-venv.sh <venv-dir> [2.16|2.15]}
TORCH_MINOR=${2:-2.16}

case "$TORCH_MINOR" in
    2.16) TORCH_SPEC="torch>=2.16,<2.17"; TV_SPEC="torchvulkan==0.3.3" ;;
    2.15) TORCH_SPEC="torch>=2.15,<2.16"; TV_SPEC="torchvulkan==0.3.2" ;;
    *) echo "untested torch version: $TORCH_MINOR (tested: 2.16, 2.15)" >&2; exit 1 ;;
esac

PYTHON=${PYTHON:-python3}
"$PYTHON" -m venv "$VENV"
"$VENV/bin/pip" install -q --upgrade pip
# CPU wheel index avoids downloading CUDA libraries that are useless on this board.
"$VENV/bin/pip" install -q "$TORCH_SPEC" --index-url https://download.pytorch.org/whl/cpu
"$VENV/bin/pip" install -q "$TV_SPEC" numpy
"$VENV/bin/pip" list 2>/dev/null | grep -iE "^(torch|torchvulkan|numpy) "
echo
echo "Activate with:"
echo "  source $VENV/bin/activate"
echo "  export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json"
