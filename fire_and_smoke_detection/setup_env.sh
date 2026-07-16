#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install "numpy<2" "torch==2.6.0" "torchvision==0.21.0"

echo "Environment ready: $SCRIPT_DIR/.venv"
echo "Run: ./run_demo.sh"
