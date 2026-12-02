from pathlib import Path

# =========================================================================
# 1. MODEL & DEVICE SETTINGS (small model: YOLO26s)
# =========================================================================
MODEL_NAME = "yolo26s.pt"                        # Base YOLO model: small
MODEL_DIR = Path("yolo26s_openvino_model")       # Exported OpenVINO IR directory (a new name forces a fresh export)
MODEL_XML = MODEL_DIR / "yolo26s.xml"            # OpenVINO IR weights/graph file
OPENVINO_DEVICE = "NPU"                          # Default device: GPU / CPU / NPU / AUTO (override with -d)
INPUT_SIZE = (384, 640)                          # (height, width). 16:9 input: DL Streamer STRETCHES the frame to this size, so 640x640 distorted
                                                 # every car by 1.8x (the reason confidence was so low). Re-export the model after changing!

# COCO ids treated as vehicles: 2 car, 3 motorcycle, 5 bus (vans/ambulances), 7 truck
TARGET_CLASSES = {2, 3, 5, 7}

# =========================================================================
# 2. CONFIDENCE & DETECTION THRESHOLDS
# =========================================================================
BASE_CONF_THRESHOLD = 0.30                       # Small model, undistorted 16:9 input (was 0.18 to compensate for the 640x640 stretch)
NIGHT_CONF_THRESHOLD = 0.28                      # Used when the frame is dark (only if -c is not given)
NIGHT_BRIGHTNESS_LIMIT = 75.0                    # Mean frame brightness (0-255) that activates night mode
IOU_NMS_THRESHOLD = 0.45                         # NMS IoU (only used for non end-to-end outputs)
CONTAINMENT_THRESHOLD = 0.70                     # Reflection-removal threshold

# =========================================================================
# 3. TRACKER SETTINGS (SimpleIoUTracker)
# =========================================================================
TRACKER_IOU_MIN = 0.20
TRACKER_MAX_MISSED = 15
TRACKER_ALPHA = 0.60
TRACKER_GHOST_CONFIDENCE = 0.50

# =========================================================================
# 4. LIGHT & STROBE ANALYSIS (LightBlinkDetector)
# =========================================================================
WINDOW_SECONDS = 1.5                             # Analysis window length
GRID_SIZE = (4, 6)                               # Analysis grid (rows, cols)
TOP_MARGIN = 0.06                                # Scan this fraction of the box height ABOVE the box (YOLO often cuts off a roof light bar)
ROOF_ONLY_ANALYSIS = True                        # Analyze only the upper part of the vehicle (cuts brake lights)
ROOF_HEIGHT_RATIO = 0.30                         # Top 30% of the vehicle height = light bar zone

MIN_BOX_WIDTH_PX = 14                            # Skip microscopic vehicles
MIN_DEPTH = 0.55                                 # Required blink depth: a brake light is steady, a strobe must dim
MIN_AMPLITUDE = 0.04                             # Minimum amplitude: rejects jitter and weak reflections

# HSV color thresholds (relaxed for blown-out LEDs and weaker cameras)
RED_HSV_LO1 = (0, 55, 145)
RED_HSV_HI1 = (14, 255, 255)
RED_HSV_LO2 = (166, 55, 145)
RED_HSV_HI2 = (180, 255, 255)

BLUE_H_RANGE = (88, 138)
BLUE_S_MIN = 45
BLUE_V_MIN = 155

# Core + halo detection and white strobe
TOPHAT_THRESHOLD = 18                            # Minimum local-maximum brightness contrast (0-255)
TOPHAT_KERNEL_RATIO = 0.28                       # Top-hat window relative to the vehicle width
WHITE_STROBE_S_MAX = 55
WHITE_STROBE_V_MIN = 215
HALO_CHROMA_MIN = 14

# Probability levels
P_COUNTERPHASE = 0.92                            # Counter-phase: red/blue, blue/blue, red/white, blue/white
P_BLUE_MULTI = 0.84                              # Blue blinking in several grid cells
P_RED_ROOF_MULTI = 0.62                          # Red only on the roof: not enough alone (tail lights look like this)
P_SINGLE_BLUE = 0.65                             # One clear blue cell
P_RED_ONLY = 0.58                                # Single red cell: not enough alone
P_RED_LOWER = 0.50                               # Red low on the vehicle: no evidence
P_WHITE_STROBE = 0.76                            # Clear white strobe / single blue cell on a normal-size box
P_NO_BLINK = 0.40                                # No recognised blink pattern (negative evidence)

# Blink test
MIN_HZ = 2.0                                     # Below this = hazard lights / turn signals (about 1-1.7 Hz in the EU)
MAX_HZ = 12.0
MIN_CYCLES = 3                                   # Minimum number of rising edges in the window
MIN_DUTY = 0.10                                  # Fraction of time the lamp is ON: below = noise spikes
MAX_DUTY = 0.90                                  # above = steady light (brake light)
SPECTRAL_SHARE = 0.50                            # Share of band power the FFT peak must hold (noise rejection)
COUNTERPHASE_CORR = -0.35                        # Correlation of red vs blue regarded as counter-phase
MIN_LAMP_OBS = 6                                 # Frames the lamp blob must be seen at one place: main false-positive filter (max ~8)
CORE_V_MIN = 240                                 # A lamp needs a blown-out core (peak V); rejects reflections on neighbouring cars
UPSCALE_MIN_W = 96                               # Crops narrower than this (px) are upscaled (distant vehicles)
SMALL_BOX_W = 70                                 # Boxes narrower than this get the relaxed single-lamp rule
P_BLUE_SMALL = 0.78                              # Single blinking blue cell on a distant vehicle

# --- Runtime ---
CONFIRM_MIN_SECONDS = 0.4                        # Continuous valid blinking required before CONFIRMED
YOLO_EVERY_N_FRAMES = 1                          # 1 = detect on every frame
TRACK_MAX_MISSING_FRAMES = 10                    # Keep the track ID alive across YOLO dropouts

# =========================================================================
# 5. PIPELINE HYSTERESIS & EVIDENCE (EmergencyPipeline)
# =========================================================================
DECAY_RATE = 0.93                                # Evidence fades faster once the signal disappears
EVIDENCE_MIN = -3.0
EVIDENCE_MAX = 6.0
CONFIRMED_ON_THRESHOLD = 4.2                     # Evidence needed to enter CONFIRMED
CONFIRMED_OFF_THRESHOLD = 2.0                    # Evidence below which CONFIRMED is dropped
PRIOR_EMERGENCY_PROB = 0.05
ASSESS_EVERY_N_FRAMES = 2                        # Evaluate the blink pattern every N frames

# =========================================================================
# 6. OUTPUT & JSON SETTINGS
# =========================================================================
ENABLE_JSON_OUTPUT = True
ONLY_OUTPUT_IF_EMERGENCY = True
SAVE_JSON_TO_FILE = True
OUTPUT_JSON_PATH = Path("output_metadata.json")
