"""
Centralny plik konfiguracyjny systemu detekcji pojazdów uprzywilejowanych.
"""
from pathlib import Path

# =========================================================================
# 1. MODEL & DEVICE SETTINGS
# =========================================================================
MODEL_NAME = "yolo26s.pt"                       # Model bazowy YOLO: yolo26s.pt, yolo26s.pt
MODEL_DIR = Path("yolo26s_openvino_model")
MODEL_XML = MODEL_DIR / "yolo26s.xml"
OPENVINO_DEVICE = "NPU"                          # Domyślne urządzenie OpenVINO: GPU / CPU / NPU / AUTO
INPUT_SIZE = (640, 640)                         # Rozdzielczość wejściowa dla sieci OpenVINO

# Klucze COCO mapowane do jednolitej kategorii 'Vehicle'
# 2: car, 3: motorcycle, 5: bus (dostawcze/karetki), 7: truck
TARGET_CLASSES = {2, 3, 5, 7}

# =========================================================================
# 2. CONFIDENCE & DETECTION THRESHOLDS
# =========================================================================
BASE_CONF_THRESHOLD = 0.25                       # Złoty środek: łapie całe bryły aut z daleka bez śmieci w tle
NIGHT_CONF_THRESHOLD = 0.11
NIGHT_BRIGHTNESS_LIMIT = 75.0
IOU_NMS_THRESHOLD = 0.45
CONTAINMENT_THRESHOLD = 0.70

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
WINDOW_SECONDS = 1.3
GRID_SIZE = (4, 5)
BOX_MARGIN_X = 0.14                              # Rozszerzenie całego boxa w lewo i prawo (+14% na stronę)
BOX_MARGIN_Y = 0.14                              # Rozszerzenie całego boxa w górę i w dół (+14% na stronę)
TOP_MARGIN = 0.20                                # Dodatkowy margines w górę (dla wysokiej belki na dachu)
MIN_BOX_WIDTH_PX = 28                            # Łapie auta z rozsądnej odległości, odrzucając mikroskopijny szum

# Progi kolorów HSV (zbalansowane pod przepalone LED-y i gorsze oświetlenie)
RED_HSV_LO1 = (0, 115, 155)
RED_HSV_HI1 = (10, 255, 255)
RED_HSV_LO2 = (170, 115, 155)
RED_HSV_HI2 = (180, 255, 255)

BLUE_H_RANGE = (93, 133)
BLUE_S_MIN = 100
BLUE_V_MIN = 155

# Progi oceny prawdopodobieństwa (Probability / Confidence Level)
P_COUNTERPHASE = 0.94                            # Czerwony/niebieski lub niebieski/niebieski w naprzemiennej fazie
P_BLUE_MULTI = 0.88                              # Niebieski błyskający w kilku komórkach siatki (prawdziwa belka LED)
P_SINGLE_BLUE = 0.58                             # Pojedynczy moduł belki pozwala powoli budować pewność z daleka
P_RED_ONLY = 0.49                                # Miga tylko czerwony (kierunkowskaz / stop neutralny)
P_NO_BLINK = 0.44                                # Umiarkowane wygaszanie w przerwach między błyskami

# =========================================================================
# 5. PIPELINE HYSTERESIS & EVIDENCE (EmergencyPipeline)
# =========================================================================
DECAY_RATE = 0.975                               # Nie zabija wyniku w krótkich przerwach między błyskami stroboskopu
EVIDENCE_MIN = -2.5
EVIDENCE_MAX = 6.0
CONFIRMED_ON_THRESHOLD = 2.6                     # Złoty środek (~92% pewności)
CONFIRMED_OFF_THRESHOLD = 0.95
PRIOR_EMERGENCY_PROB = 0.05
ASSESS_EVERY_N_FRAMES = 1

# =========================================================================
# 6. OUTPUT & JSON SETTINGS
# =========================================================================
ENABLE_JSON_OUTPUT = True
ONLY_OUTPUT_IF_EMERGENCY = True
SAVE_JSON_TO_FILE = True
OUTPUT_JSON_PATH = Path("output_metadata.json")