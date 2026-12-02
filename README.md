# LightsOn: Real-Time Emergency Vehicle & Stroboscopic Beacon Detection

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![OpenVINO 2026.4](https://img.shields.io/badge/OpenVINO-2026.4-purple.svg)](https://docs.openvino.ai/)
[![YOLO26](https://img.shields.io/badge/YOLO-v26-green.svg)](https://github.com/ultralytics/ultralytics)
[![Intel DL Streamer](https://img.shields.io/badge/Intel-DL_Streamer-blue.svg)](https://hub.docker.com/r/intel/dlstreamer)

**LightsOn** is an edge-accelerated computer vision pipeline engineered to detect emergency vehicles (ambulances, police cars, fire trucks) in real time. 

By combining modern object detection (**YOLO26** running via **Intel OpenVINO IR**) with dynamic spatial-temporal stroboscopic light analysis (**LightBlinkDetector**), the system accurately distinguishes active emergency vehicles from regular traffic, even under difficult lighting conditions and optical reflections.

---

## Key Features

- **Edge Hardware Acceleration**: Optimized for Intel Integrated GPUs, Discrete GPUs, and Neural Processing Units (NPUs) using OpenVINO IR runtime execution.
- **Unified Main Entry Point**: Run the full detection pipeline directly via `main.py` with flexible CLI flags.
- **Dual-Engine Processing**: Switch seamlessly between OpenCV (`cv2`) or GStreamer (`dlstreamer`) processing backends.
- **Dual-Layer Emergency Detection**:
  - **Object Tracking**: Detects and tracks vehicles across frames using a high-precision IoU Tracker (`SimpleIoUTracker` / `IouTracker`).
  - **Stroboscopic Light Analysis**: Performs spatial-temporal HSV grid analysis (`LightBlinkDetector`) on vehicle roof regions to detect alternating blue/red emergency lightbar signals.
- **Evidence-Based Hysteresis Pipeline**: Utilizes log-odds evidence accumulation (`EmergencyPipeline`) to eliminate false positives caused by static reflections, body paint, or single-frame flashing.
- **Structured Metadata Output**: Emits structured JSON streams containing real-time confidence scores, standard bounding boxes (`box_2d`), and active lightbar regions (`lightbar_box_2d`).

---

## Repository Structure

```text
.
├── main.py                  # Primary entry point (OpenCV & DL Streamer switcher)
├── analytics.py             # Traffic statistics and class filtering
├── config.py                # Centralized pipeline configuration & thresholds
├── detect_cars.py           # Single-image vehicle detection script
├── detect_video.py          # Core OpenVINO VehicleDetector class & video helper
├── dlstreamer_app.py        # Intel DL Streamer / GStreamer C-pipeline wrapper
├── emergency_detector.py    # Multi-spectral stroboscopic light and grid blink analyzer
├── json_exporter.py         # JSON metadata formatting and serialization helper
├── pipeline.py              # Log-odds evidence hysteresis state manager & ring buffer
├── run_dlstreamer.sh        # Cross-platform runner script for Docker / Intel DL Streamer
├── test_offline_fallback.py # Offline test script for fallback emergency light verification
└── requirements.txt         # Project dependencies
```

---

## Installation & Requirements

### System Prerequisites
- **Python**: 3.12 (64-bit recommended)
- **OS**: Windows 11, Linux (Debian/Ubuntu), or macOS (for testing/emulation)
- **Hardware Acceleration**: Intel Core Ultra NPU, Intel Iris Xe / Arc GPU (CPU fallback supported)

### Environment Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/LightsOn.git
   cd LightsOn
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

### 1. Main Pipeline Execution (`main.py`)

Run real-time vehicle and emergency light detection on a video file, USB webcam, or RTSP stream:

```bash
# Run on Intel NPU in real-time mode
python main.py path/to/video.mp4 -d NPU --realtime

# Run on webcam input (Device 0)
python main.py 0 -d AUTO

# Save annotated video output without displaying window
python main.py path/to/video.mp4 --no-show -o output.mp4

# Run using the Intel DL Streamer backend
python main.py path/to/video.mp4 -b dlstreamer -d GPU
```

### 2. Single-Image Vehicle Detection
Detect vehicles in static `.jpg` or `.png` files using OpenVINO:
```bash
python detect_cars.py path/to/image.jpg --device AUTO --conf 0.40 --show
```

### 3. Running via Intel DL Streamer (Docker)
For ultra-low-latency deployment utilizing C-based GStreamer pipelines:
```bash
chmod +x run_dlstreamer.sh
./run_dlstreamer.sh path/to/video.mp4 -d NPU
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
      "box_2d": [342, 180, 520, 310],
      "lightbar_box_2d": [300, 150, 500, 300]
    }
  ]
}
```

---

## Configuration

System parameters—including HSV color bounds, grid resolution, tracking thresholds, and hardware targets—can be customized inside `config.py`:

- **Device Selection**: `OPENVINO_DEVICE = "NPU"` (`GPU`, `CPU`, `NPU`, or `AUTO`)
- **Night Mode Adaptability**: Automatic CLAHE contrast amplification triggered below `NIGHT_BRIGHTNESS_LIMIT = 75.0`
- **Confirmation Thresholds**: Log-odds hysteresis limits (`CONFIRMED_ON_THRESHOLD = 2.6`, `CONFIRMED_OFF_THRESHOLD = 0.95`)
- **Bounding Box Margins**: Dynamic ROI expansion (`BOX_MARGIN_X = 0.14`, `BOX_MARGIN_Y = 0.14`, `TOP_MARGIN = 0.20`)
