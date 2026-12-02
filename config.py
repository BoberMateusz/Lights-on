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
INPUT_SIZE = (640, 640)                         # Rozdzielczość wejściowa dla sieci OpenVINO (np. 640x640 lub 1280x1280)

# Klucze COCO mapowane do jednolitej kategorii 'Vehicle'
# 2: car, 3: motorcycle, 5: bus (dostawcze/karetki), 7: truck
TARGET_CLASSES = {2, 3, 5, 7}

# =========================================================================
# 2. CONFIDENCE & DETECTION THRESHOLDS
# =========================================================================
BASE_CONF_THRESHOLD = 0.22                       # Domyślny próg pewności detekcji (confidence level)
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
WINDOW_SECONDS = 1.1                             # Krótsze okno czasowe analizy błysków = szybsza reakcja (w sekundach)
GRID_SIZE = (4, 6)                               # Gęstszy podział wycinka pojazdu (wiersze, kolumny)
TOP_MARGIN = 0.25                                # Większy margines w górę/dół (łapie koguty na dachu i lampy w grillu)
MIN_BOX_WIDTH_PX = 20                            # Minimalna szerokość ramki auta (px) - łapie pojazdy z większej odległości

# Progi kolorów HSV (obniżone V, żeby łapać błyski także z daleka i w jasny dzień)
RED_HSV_LO1 = (0, 100, 120)
RED_HSV_HI1 = (10, 255, 255)
RED_HSV_LO2 = (170, 100, 120)
RED_HSV_HI2 = (180, 255, 255)

BLUE_H_RANGE = (90, 135)                         # Zakres H niebieskiego (bez turkusu krzyży aptek <90 i fioletu neonów >135)
BLUE_S_MIN = 75
BLUE_V_MIN = 120

# Progi oceny prawdopodobieństwa (Probability / Confidence Level: wartości z przedziału 0.0 - 1.0)
P_COUNTERPHASE = 0.94                            # Czerwony/niebieski lub niebieski/niebieski w naprzemiennej fazie
P_BLUE_MULTI = 0.88                              # Niebieski błyskający w kilku komórkach siatki
P_SINGLE_BLUE = 0.72                             # Miga 1 niebieska komórka (np. pojazd z daleka lub zasłonięty)
P_RED_ONLY = 0.52                                # Miga tylko czerwony (lekki wzrost, kierunkowskaz nie przebije progu)
P_NO_BLINK = 0.45                                # Brak rozpoznanego wzorca migania

# =========================================================================
# 5. PIPELINE HYSTERESIS & EVIDENCE (EmergencyPipeline)
# =========================================================================
DECAY_RATE = 0.985                               # Wolniejsze wygaszanie dowodów między kolejnymi impulsami stroboskopu
EVIDENCE_MIN = -2.5                              # Dolny limit skumulowanych dowodów
EVIDENCE_MAX = 6.0                               # Górny limit skumulowanych dowodów
CONFIRMED_ON_THRESHOLD = 1.6                     # Niższy próg wejścia w stan CONFIRMED (log-odds ~1.6 -> prob ~83%)
CONFIRMED_OFF_THRESHOLD = 0.6                    # Próg wyjścia ze stanu CONFIRMED (utrzymuje alarm między błyskami)
PRIOR_EMERGENCY_PROB = 0.08                      # Wyższe aprioryczne prawdopodobieństwo (szybszy start akumulacji)
ASSESS_EVERY_N_FRAMES = 1                        # Ocena wzorca migania na każdej klatce (było co 3)

# =========================================================================
# 6. OUTPUT & JSON SETTINGS
# =========================================================================
ENABLE_JSON_OUTPUT = True                        # Czy generować output JSON
ONLY_OUTPUT_IF_EMERGENCY = True                  # Jeśli True i emergency_active=False, usuwa listę pojazdów (vehicles: [])
SAVE_JSON_TO_FILE = True                         # Zapis do pliku
OUTPUT_JSON_PATH = Path("output_metadata.json")   # Ścieżka pliku wyjściowego