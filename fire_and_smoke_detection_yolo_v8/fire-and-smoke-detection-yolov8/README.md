![Fire Detection Demo](https://github.com/luminous0219/fire-and-smoke-detection-yolov8/blob/main/fire%20demo%201.gif)
![Fire Detection Demo](https://github.com/luminous0219/fire-and-smoke-detection-yolov8/blob/main/fire%20demo%202.gif)

**Fire and Smoke Detection Model**

This repository contains a trained model for fire and smoke detection using the Ultralytics YOLOv8 architecture. The model has been fine-tuned to detect fire and smoke in video files and images with high accuracy and can be integrated into various applications such as surveillance systems, disaster monitoring, and safety systems.

**Model Information**

Architecture: YOLOv8n (Nano) - optimized for high speed and efficiency
Trained On: Custom dataset of fire and smoke images https://universe.roboflow.com/fire-rqbio/fire-and-smoke-yikzn

Detection Capabilities:
Fire
Smoke

**Features**
Real-time fire and smoke detection
Lightweight and efficient, suitable for deployment on edge devices
Can be used with video streams or image inputs
Configurable confidence and IoU thresholds for fine-tuning detection sensitivity

## Usage

This project uses the already-trained YOLOv8 weights in `weights/best.pt`.
You do not need to train the model again to run detection.

### 1. Set Up the Python Environment

From the project root, create and activate the virtual environment:

```bash
cd fire-and-smoke-detection-yolov8
./setup_venv.sh
. .venv/bin/activate
```

The setup script installs the required packages, including CPU-only PyTorch,
Ultralytics YOLOv8, OpenCV, NumPy, and Matplotlib.

### 2. Run Detection on the Included EV Fire Video

Run inference with the included model weights and sample video:

```bash
python detect_ev_fire.py --device cpu
```

By default, the script uses:

- Weights: `weights/best.pt`
- Input video: `ev_fire_video.mp4`
- Output directory: `runs/detect_ev_fire`

The annotated detection video is saved under:

```text
runs/detect_ev_fire/
```

For example, the output file may be:

```text
runs/detect_ev_fire/ev_fire_video.avi
```

### 3. Useful Options

Use a different video:

```bash
python detect_ev_fire.py --source path/to/video.mp4 --device cpu
```

Change the confidence threshold:

```bash
python detect_ev_fire.py --conf 0.4 --device cpu
```

Save YOLO-format label files:

```bash
python detect_ev_fire.py --save-txt --save-conf --device cpu
```

Display the video while running, if your environment supports GUI windows:

```bash
python detect_ev_fire.py --show --device cpu
```

### 4. Loading the Model in Python

You can also load the pre-trained model directly with Ultralytics YOLOv8:

```python
from ultralytics import YOLO

# Load the custom-trained fire and smoke model.
model = YOLO("weights/best.pt")
results = model("ev_fire_video.mp4")
```

### 5. Running Inference on an Image or Video

Inference on an image:

```python
results = model("path_to_image.jpg")
```

Inference on a video file:

```python
results = model("path_to_video.mp4")
```

### 6. Deployment
The model can be deployed in various environments such as:

Web applications: Integrated with Gradio or Streamlit for creating an interactive web interface.
Mobile apps: Utilize the model with mobile cameras for fire and smoke detection.
Edge devices: Deploy the model on devices with limited resources for real-time detection.
