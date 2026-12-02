# LocalAi: Real-Time Emergency Vehicle & Stroboscopic Beacon Detection

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![OpenVINO 2026.4](https://img.shields.io/badge/OpenVINO-2026.4-purple.svg)](https://docs.openvino.ai/)
[![YOLO26](https://img.shields.io/badge/YOLO-v26-green.svg)](https://github.com/ultralytics/ultralytics)
[![Docker Support](https://img.shields.io/badge/Docker-DL_Streamer-blue)](https://hub.docker.com/r/intel/dlstreamer)

**LocalAi** is an edge-accelerated computer vision pipeline engineered to detect emergency vehicles (ambulances, police cars, fire trucks) in real time. 

By combining modern object detection (**YOLO26** running via **Intel OpenVINO IR**) with dynamic spatial-temporal stroboscopic light analysis (**LightBlinkDetector**), the system accurately distinguishes active emergency vehicles from regular traffic, even under difficult lighting conditions and optical reflections.

---

## Key Features

- **Edge Hardware Acceleration**: Optimized for Intel Integrated GPUs, Discrete GPUs, and Neural Processing Units (NPUs) using OpenVINO IR runtime execution.
- **Dual-Layer Emergency Detection**:
  - **Object Tracking**: Detects and tracks vehicles across frames using a high-precision IoU Tracker (`SimpleIoUTracker`).
  - **Stroboscopic Light Analysis**: Performs spatial-temporal HSV grid analysis (`LightBlinkDetector`) on vehicle roof regions to detect alternating blue/red emergency lightbar signals.
- **Evidence-Based Hysteresis Pipeline**: Utilizes log-odds evidence accumulation (`EmergencyPipeline`) to eliminate false positives caused by static reflections, body paint, or single-frame flashing.
- **Intel DL Streamer Integration**: Includes GStreamer C-accelerated pipeline support (`dlstreamer_app.py`) for low-latency video streaming and processing inside Docker.
- **Structured Metadata Output**: Emits structured JSON streams containing real-time confidence scores and precise bounding coordinates for system integration.

---

## Repository Structure

```text
├── analytics.py             # Traffic statistics and class filtering
├── config.py                # Centralized pipeline configuration & thresholds
├── detect_cars.py           # Single-image vehicle detection script
├── detect_video.py          # Video/webcam vehicle detection with live HUD & JSON export
├── dlstreamer_app.py        # Intel DL Streamer / GStreamer C-pipeline wrapper
├── emergency_detector.py    # Multi-spectral stroboscopic light and grid blink analyzer
├── pipeline.py             # Log-odds evidence hysteresis state manager
├── run_dlstreamer.sh        # Cross-platform runner script for Docker / Intel DL Streamer
├── test_offline_fallback.py # Offline test script for fallback emergency light verification
└── requirements.txt         # Project dependencies
```

---

## Installation & Requirements

### System Prerequisites
- **Python**: 3.12 (64-bit recommended)
- **OS**: Windows 11, Linux (Debian/Ubuntu), or macOS (for testing/emulation)
- **Hardware Acceleration**: Intel Core Ultra NPU, Intel Iris Xe / Arc GPU (optional, CPU fallback supported)

### Environment Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/LocalAi.git
   cd LocalAi
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On Linux/macOS:
   source venv/bin/activate
   ```

3. **Install required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

   > **Note:** For optimal tracking accuracy using CSRT trackers in standalone modules, install `opencv-contrib-python`:
   > ```bash
   > pip install opencv-contrib-python
   > ```

---

## Usage

### 1. Image Vehicle Detection
Detect vehicles in static `.jpg` or `.png` files using OpenVINO:
```bash
python detect_cars.py path/to/image.jpg --device AUTO --conf 0.40 --show
```

### 2. Video Processing & Emergency Detection
Run real-time vehicle and emergency light detection on a video file or live webcam:
```bash
# Process video on Intel GPU
python detect_video.py path/to/traffic.mp4 --device GPU --conf 0.25

# Process webcam input
python detect_video.py 0 --device AUTO
```

### 3. Lightbar Stroboscopic Analyzer Standalone Test
Test the stroboscopic light analysis pipeline directly on a raw video stream:
```bash
python emergency_detector.py path/to/video.mp4 --team --device GPU
```

### 4. Running via Intel DL Streamer (Docker)
For ultra-low-latency deployment utilizing C-based GStreamer pipelines:
```bash
chmod +x run_dlstreamer.sh
./run_dlstreamer.sh path/to/video.mp4 -d GPU
```

---

## JSON Output Schema

When `ENABLE_JSON_OUTPUT` is enabled in `config.py`, the pipeline outputs a frame-by-frame JSON payload:

```json
{
  "emergency_active": true,
  "vehicles": [
    {
      "confidence": 0.9652,
      "box_2d": [342, 180, 520, 310]
      "yellow_box_2d": [300, 150, 500, 300]
    }
  ]
}
```

---

## Configuration

System parameters—including HSV color bounds, grid resolution, tracking thresholds, and hardware targets—can be customized inside `config.py`:

- **Device Selection**: `OPENVINO_DEVICE = "GPU"` (`GPU`, `CPU`, `NPU`, or `AUTO`)
- **Night Mode Adaptability**: Automatic CLAHE contrast amplification triggered below `NIGHT_BRIGHTNESS_LIMIT`
- **Confirmation Thresholds**: Log-odds hysteresis limits (`CONFIRMED_ON_THRESHOLD = 3.0`)
