"""
Centralny plik konfiguracyjny systemu detekcji pojazdów uprzywilejowanych.
"""
from pathlib import Path

# =========================================================================
# 1. MODEL & DEVICE SETTINGS
# =========================================================================
MODEL_NAME = "yolo26n.pt"                       # Model bazowy YOLO: yolo26n.pt, yolo26s.pt
MODEL_DIR = Path("yolo26n_openvino_model")
MODEL_XML = MODEL_DIR / "yolo26n.xml"
OPENVINO_DEVICE = "GPU"                          # Domyślne urządzenie OpenVINO: GPU / CPU / NPU / AUTO
INPUT_SIZE = (640, 640)
OPENVINO_CACHE_DIR = Path(".ov_cache")            # Cache compiled GPU/NPU kernels for instant startup# Rozdzielczość wejściowa dla sieci OpenVINO (np. 640x640 lub 1280x1280)

# Klucze COCO mapowane do jednolitej kategorii 'Vehicle'
# 2: car, 3: motorcycle, 5: bus (dostawcze/karetki), 7: truck
TARGET_CLASSES = {2, 3, 5, 7}

# =========================================================================
# 2. CONFIDENCE & DETECTION THRESHOLDS
# =========================================================================
BASE_CONF_THRESHOLD = 0.25                       # Domyślny próg pewności detekcji (confidence level)
NIGHT_CONF_THRESHOLD = 0.12                      # Obniżony próg pewności w trudnych warunkach oświetleniowych (noc)
NIGHT_BRIGHTNESS_LIMIT = 75.0                    # Średnia jasność klatki (0-255), poniżej której aktywuje się tryb nocny (CLAHE)
IOU_NMS_THRESHOLD = 0.45                         # Próg IoU dla Non-Maximum Suppression (NMS)
CONTAINMENT_THRESHOLD = 0.70                     # Próg usuwania odbić (jeśli >70% małej ramki jest wewnątrz większego auta)

# =========================================================================
# 3. TRACKER SETTINGS (SimpleIoUTracker)
# =========================================================================
TRACKER_IOU_MIN = 0.20                           # Minimalny współczynnik IoU do skojarzenia obiektu
TRACKER_MAX_MISSED = 15                          # Liczba klatek podtrzymania widoczności po utracie detekcji
TRACKER_ALPHA = 0.60                             # Współczynnik wygładzania pozycji ramki (Exponential Smoothing)
TRACKER_GHOST_CONFIDENCE = 0.50                  # Sztuczna wartość confidence przypisywana przy podtrzymaniu zagubionej ramki

# =========================================================================
# 4. LIGHT & STROBE ANALYSIS (LightBlinkDetector)
# =========================================================================
WINDOW_SECONDS = 1.5                             # Długość okna czasowego analizy błysków (w sekundach)
GRID_SIZE = (4, 4)                               # Podział wycinka dachu (wiersze, kolumny)
TOP_MARGIN = 0.15                                # Margines rozszerzenia ramki w górę (dla belki świetlnej)
MIN_BOX_WIDTH_PX = 40                            # Minimalna szerokość ramki auta (px) do analizy stroboskopowej

TOPHAT_KERNEL_PX = 31                            # Fixed kernel size (px) for full-frame blue top-hat filter
WHITE_CORE_S_MAX = 55                            # Max saturation for overexposed white LED center
WHITE_CORE_V_MIN = 245                           # Min brightness for overexposed white LED center
ROOF_ZONE_RATIO = 0.45                           # Top 45% of expanded box counts as roof/lightbar zone
LOWER_ZONE_WEIGHT = 0.50                         # Downweight blinks detected only in lower body (taillights/indicators)

# Progi kolorów HSV
RED_HSV_LO1 = (0, 100, 190)
RED_HSV_HI1 = (10, 255, 255)
RED_HSV_LO2 = (170, 100, 190)
RED_HSV_HI2 = (180, 255, 255)

BLUE_H_RANGE = (90, 135)                         # Zakres H niebieskiego (bez turkusu krzyży aptek <90 i fioletu neonów >135)
BLUE_S_MIN = 80
BLUE_V_MIN = 200

# Progi oceny prawdopodobieństwa (Probability / Confidence Level)
P_COUNTERPHASE = 0.90                            # Czerwony/niebieski lub niebieski/niebieski w naprzemiennej fazie
P_BLUE_MULTI = 0.80                              # Niebieski błyskający w kilku komórkach siatki
P_SINGLE_BLUE = 0.505                            # Miga tylko 1 niebieska komórka
P_RED_ONLY = 0.50                                # Miga tylko czerwony (kierunkowskaz / awaryjne)
P_NO_BLINK = 0.47                                # Brak rozpoznanego wzorca migania

# =========================================================================
# 5. PIPELINE HYSTERESIS & EVIDENCE (EmergencyPipeline)
# =========================================================================
DECAY_RATE = 0.99                                # Szybkość wygasania dowodów log-odds po każdej klatce
EVIDENCE_MIN = -3.0                              # Dolny limit skumulowanych dowodów
EVIDENCE_MAX = 6.0                               # Górny limit skumulowanych dowodów
CONFIRMED_ON_THRESHOLD = 3.0                     # Próg wejścia w stan CONFIRMED (log-odds ~3.0 -> prob ~95%)
CONFIRMED_OFF_THRESHOLD = 1.0                    # Próg wyjścia ze stanu CONFIRMED
PRIOR_EMERGENCY_PROB = 0.05                      # Aprioryczne prawdopodobieństwo, że losowy pojazd jest uprzywilejowany (5%)
ASSESS_EVERY_N_FRAMES = 3                        # Ocena wzorca migania co N-tą klatkę

# =========================================================================
# 6. OUTPUT & JSON SETTINGS
# =========================================================================
ENABLE_JSON_OUTPUT = True                        # Czy generować output JSON
ONLY_OUTPUT_IF_EMERGENCY = True                  # Jeśli True i emergency_active=False, usuwa listę pojazdów (vehicles: [])
SAVE_JSON_TO_FILE = True                         # Zapis do pliku
OUTPUT_JSON_PATH = Path("output_metadata.json")   # Ścieżka pliku wyjściowego