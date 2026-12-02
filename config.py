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
BASE_CONF_THRESHOLD = 0.22                       # Lekko podniesiony próg ogranicza fałszywe detekcje obiektów w tle
NIGHT_CONF_THRESHOLD = 0.12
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
WINDOW_SECONDS = 1.4                             # Nieco dłuższe okno pozwala odfiltrować pojedyncze odbicia
GRID_SIZE = (4, 5)
TOP_MARGIN = 0.20                                # Margines rozszerzenia ramki w górę (dla belki świetlnej)
MIN_BOX_WIDTH_PX = 36                            # Ignoruje bardzo dalekie auta, gdzie szum wideo imituje stroboskop

# Progi kolorów HSV (wyższe S i V odcinają odbicia nieba i zimne reflektory LED/Xenon)
RED_HSV_LO1 = (0, 130, 175)
RED_HSV_HI1 = (10, 255, 255)
RED_HSV_LO2 = (170, 130, 175)
RED_HSV_HI2 = (180, 255, 255)

BLUE_H_RANGE = (95, 132)                         # Zawężony zakres czystego niebieskiego LED
BLUE_S_MIN = 125
BLUE_V_MIN = 175

# Progi oceny prawdopodobieństwa (Probability / Confidence Level)
P_COUNTERPHASE = 0.94                            # Czerwony/niebieski lub niebieski/niebieski w naprzemiennej fazie
P_BLUE_MULTI = 0.86                              # Niebieski błyskający w kilku komórkach siatki (prawdziwa belka LED)
P_SINGLE_BLUE = 0.53                             # Pojedyncza komórka daje tylko lekki impuls (nie wyzwoli alarmu sama)
P_RED_ONLY = 0.48                                # Miga tylko czerwony (kierunkowskaz / stop - lekko ujemny wpływ)
P_NO_BLINK = 0.42                                # Brak migania wyraźnie obniża licznik dowodów

# =========================================================================
# 5. PIPELINE HYSTERESIS & EVIDENCE (EmergencyPipeline)
# =========================================================================
DECAY_RATE = 0.96                                # Szybsze zapominanie starych impulsów zapobiega kumulacji szumu
EVIDENCE_MIN = -2.5
EVIDENCE_MAX = 6.5
CONFIRMED_ON_THRESHOLD = 3.2                     # Złoty środek (~96% pewności): wymaga potwierdzonej serii błysków
CONFIRMED_OFF_THRESHOLD = 1.15
PRIOR_EMERGENCY_PROB = 0.04
ASSESS_EVERY_N_FRAMES = 1

# =========================================================================
# 6. OUTPUT & JSON SETTINGS
# =========================================================================
ENABLE_JSON_OUTPUT = True
ONLY_OUTPUT_IF_EMERGENCY = True
SAVE_JSON_TO_FILE = True
OUTPUT_JSON_PATH = Path("output_metadata.json")