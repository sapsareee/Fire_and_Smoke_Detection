#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$SCRIPT_DIR/.venv/bin/python}"

NVIDIA_SITE="/home/hyun/.local/lib/python3.10/site-packages/nvidia"
if [ -d "$NVIDIA_SITE" ]; then
  export LD_LIBRARY_PATH="$NVIDIA_SITE/cufft/lib:$NVIDIA_SITE/cusolver/lib:$NVIDIA_SITE/nccl/lib:$NVIDIA_SITE/cudnn/lib:$NVIDIA_SITE/cusparse/lib:$NVIDIA_SITE/nvtx/lib:$NVIDIA_SITE/cuda_cupti/lib:$NVIDIA_SITE/curand/lib:$NVIDIA_SITE/cuda_runtime/lib:$NVIDIA_SITE/cuda_nvrtc/lib:$NVIDIA_SITE/cublas/lib:$NVIDIA_SITE/nvjitlink/lib:$NVIDIA_SITE/cusparselt/lib:${LD_LIBRARY_PATH:-}"
fi

if [ ! -x "$PYTHON_BIN" ]; then
  echo "Python environment not found: $PYTHON_BIN"
  echo "Run ./setup_env.sh first, or set PYTHON_BIN=/path/to/python."
  exit 1
fi

cd "$SCRIPT_DIR"
"$PYTHON_BIN" run_realsense_detection.py "$@"
