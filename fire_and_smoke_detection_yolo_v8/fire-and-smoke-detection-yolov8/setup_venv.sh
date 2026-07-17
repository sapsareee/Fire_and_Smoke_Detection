#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

python3 -m venv --system-site-packages .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --no-deps "numpy<2" "matplotlib>=3.8" "opencv-python>=4.8,<4.12" "pyparsing>=3"
python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu "torch==2.6.0+cpu" "torchvision==0.21.0+cpu"
python -m pip install "ultralytics>=8.2" --no-deps

echo "Virtual environment is ready."
echo "Run:"
echo "  . .venv/bin/activate"
echo "  python detect_ev_fire.py"
