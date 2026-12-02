"""
Centralny plik konfiguracyjny systemu detekcji pojazdów uprzywilejowanych.
"""
from pathlib import Path

# =========================================================================
# 1. MODEL & DEVICE SETTINGS
# =========================================================================
MODEL_NAME = "yolo26s.pt"                       # Model bazowy YOLO: yolo26n.pt, yolo26s.pt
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
BASE_CONF_THRESHOLD = 0.18                       # Kompensuje rozciągnięcie 16:9->640x640 w gvainference (łapie auta z daleka w dzień)
NIGHT_CONF_THRESHOLD = 0.10                      # Obniżony próg w mocnej nocy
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
WINDOW_SECONDS = 1.2                             # Szybka reakcja na pierwsze błyski w dzień i w nocy
GRID_SIZE = (4, 5)                               # Gęstsza siatka łapie mniejsze koguty z daleka w dzień
TOP_MARGIN = 0.20                                # Margines rozszerzenia ramki w górę (dla belki świetlnej)
MIN_BOX_WIDTH_PX = 24                            # Łapie pojazdy wcześniej, gdy dopiero wjeżdżają w kadr

# Progi kolorów HSV (V=145 łapie błyski w jasny dzień; S=85 nadal blokuje blade niebo i szyby)
RED_HSV_LO1 = (0, 100, 145)
RED_HSV_HI1 = (10, 255, 255)
RED_HSV_LO2 = (170, 100, 145)
RED_HSV_HI2 = (180, 255, 255)

BLUE_H_RANGE = (92, 134)                         # Zakres H niebieskiego (bez turkusu i fioletu)
BLUE_S_MIN = 85
BLUE_V_MIN = 145

# Progi oceny prawdopodobieństwa (Probability / Confidence Level)
P_COUNTERPHASE = 0.94                            # Czerwony/niebieski lub niebieski/niebieski w naprzemiennej fazie
P_BLUE_MULTI = 0.88                              # Niebieski błyskający w kilku komórkach siatki (prawdziwa belka LED)
P_SINGLE_BLUE = 0.62                             # Miga 1 niebieska komórka (w dzień z daleka często widać tylko 1 moduł belki)
P_RED_ONLY = 0.50                                # Miga tylko czerwony (kierunkowskaz / stop neutralny)
P_NO_BLINK = 0.45                                # Brak migania szybko wygasza fałszywe piki

# =========================================================================
# 5. PIPELINE HYSTERESIS & EVIDENCE (EmergencyPipeline)
# =========================================================================
DECAY_RATE = 0.985
EVIDENCE_MIN = -2.5
EVIDENCE_MAX = 6.0
CONFIRMED_ON_THRESHOLD = 2.0                     # Złoty środek (~88% pewności): szybkie wykrycie w dzień bez false positives
CONFIRMED_OFF_THRESHOLD = 0.85
PRIOR_EMERGENCY_PROB = 0.06
ASSESS_EVERY_N_FRAMES = 1                        # Analiza na każdej klatce

# =========================================================================
# 6. OUTPUT & JSON SETTINGS
# =========================================================================
ENABLE_JSON_OUTPUT = True
ONLY_OUTPUT_IF_EMERGENCY = True
SAVE_JSON_TO_FILE = True
OUTPUT_JSON_PATH = Path("output_metadata.json")