# Fire and Smoke Detection Test

This folder is a local runnable copy of the YOLOv8 fire/smoke detection test.

## Files

- `weights/best.pt`: trained fire/smoke YOLOv8 model
- `samples/demo.mp4`: sample input video
- `run_detection.py`: Python prediction runner
- `run_demo.sh`: shell wrapper that sets local CUDA library paths
- `run_realsense_detection.py`: real-time Intel RealSense prediction runner
- `run_realsense.sh`: shell wrapper for RealSense real-time prediction
- `setup_env.sh`: creates `.venv` and installs the Python packages needed for this PC
- `outputs/`: prediction outputs

## Run

```bash
./setup_env.sh
./run_demo.sh
```

The default output is saved under:

```text
outputs/predict/
```

To run another image or video:

```bash
./run_demo.sh --source /path/to/video.mp4
```

To force CPU:

```bash
./run_demo.sh --device cpu
```

## RealSense Live View

Connect the RealSense camera, then run:

```bash
./run_realsense.sh
```

Press `q` or `Esc` to quit.

Common options:

```bash
./run_realsense.sh --conf 0.35
./run_realsense.sh --width 1280 --height 720 --fps 30
./run_realsense.sh --device cpu
```

## Model Classes

The included model reports these classes:

```python
{0: 'Fire', 1: 'default', 2: 'smoke'}
```
