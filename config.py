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
BASE_CONF_THRESHOLD = 0.28                       # Wyższy próg pewności eliminuje fałszywe detekcje w tle
NIGHT_CONF_THRESHOLD = 0.14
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
WINDOW_SECONDS = 1.4                             # Złoty środek: wystarczająco długie na 2-3 cykle błysku, szybkie w reakcji
GRID_SIZE = (4, 4)                               # Podział wycinka dachu (wiersze, kolumny)
TOP_MARGIN = 0.16                                # Margines rozszerzenia ramki w górę (dla belki świetlnej)
MIN_BOX_WIDTH_PX = 36                            # Odcina dalekie pikselowe szumy na horyzoncie

# Progi kolorów HSV (wysoka jasność V odcina niebieskie znaki drogowe i odbicia nieba)
RED_HSV_LO1 = (0, 110, 185)
RED_HSV_HI1 = (10, 255, 255)
RED_HSV_LO2 = (170, 110, 185)
RED_HSV_HI2 = (180, 255, 255)

BLUE_H_RANGE = (92, 134)                         # Zakres H niebieskiego (bez turkusu i fioletu)
BLUE_S_MIN = 90
BLUE_V_MIN = 195

# Progi oceny prawdopodobieństwa (Probability / Confidence Level)
P_COUNTERPHASE = 0.92                            # Czerwony/niebieski lub niebieski/niebieski w naprzemiennej fazie
P_BLUE_MULTI = 0.84                              # Niebieski błyskający w kilku komórkach siatki (prawdziwa belka LED)
P_SINGLE_BLUE = 0.52                             # Miga tylko 1 niebieska komórka (odblask nie przebije progu)
P_RED_ONLY = 0.50                                # Miga tylko czerwony (kierunkowskaz / stop neutralny)
P_NO_BLINK = 0.45                                # Brak migania szybko wygasza fałszywe piki

# =========================================================================
# 5. PIPELINE HYSTERESIS & EVIDENCE (EmergencyPipeline)
# =========================================================================
DECAY_RATE = 0.985                               # Umiarkowane wygaszanie dowodów po każdej klatce
EVIDENCE_MIN = -3.0
EVIDENCE_MAX = 6.0
CONFIRMED_ON_THRESHOLD = 2.6                     # Złoty środek (~93% pewności): brak false positives, szybkie potwierdzenie
CONFIRMED_OFF_THRESHOLD = 1.0                    # Podtrzymuje wykrycie podczas przejazdu pojazdu
PRIOR_EMERGENCY_PROB = 0.05
ASSESS_EVERY_N_FRAMES = 2                        # Analiza co 2. klatkę (2x wyższa wydajność bez straty czułości)

# =========================================================================
# 6. OUTPUT & JSON SETTINGS
# =========================================================================
ENABLE_JSON_OUTPUT = True
ONLY_OUTPUT_IF_EMERGENCY = True
SAVE_JSON_TO_FILE = True
OUTPUT_JSON_PATH = Path("output_metadata.json")