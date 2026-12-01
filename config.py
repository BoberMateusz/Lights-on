from pathlib import Path

# =========================================================================
# 1. MODEL & DEVICE SETTINGS
# =========================================================================
MODEL_NAME = "yolo26m.pt"                       # Model bazowy YOLO: wersja Medium
MODEL_DIR = Path("yolo26m_openvino_model")       # Katalog z przekonwertowanym modelem OpenVINO dla wersji M
MODEL_XML = MODEL_DIR / "yolo26m.xml"            # Plik wag OpenVINO XML dla Medium
OPENVINO_DEVICE = "GPU"                          # Domyślne urządzenie OpenVINO: GPU / CPU / NPU / AUTO
INPUT_SIZE = (640, 640)                          # Rozdzielczość wejściowa dla sieci OpenVINO

# Klucze COCO mapowane do jednolitej kategorii 'Vehicle'
# 2: car, 3: motorcycle, 5: bus (dostawcze/karetki), 7: truck
TARGET_CLASSES = {2, 3, 5, 7}

# =========================================================================
# 2. CONFIDENCE & DETECTION THRESHOLDS
# =========================================================================
BASE_CONF_THRESHOLD = 0.45                       # Domyślny próg pewności detekcji
NIGHT_CONF_THRESHOLD = 0.12                      # Obniżony próg pewności w nocy
NIGHT_BRIGHTNESS_LIMIT = 75.0                    # Średnia jasność klatki (0-255) aktywująca tryb nocny
IOU_NMS_THRESHOLD = 0.45                         # Próg IoU dla NMS
CONTAINMENT_THRESHOLD = 0.70                     # Próg usuwania odbić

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
WINDOW_SECONDS = 1.2                             # Nieco krótsze okno = szybsza reakcja
GRID_SIZE = (4, 6)                               # Lżejsza siatka (mniej obliczeń, szybciej)
TOP_MARGIN = 0.15                                # Margines nad autem
ROOF_ONLY_ANALYSIS = True                        # ANALIZUJEMY TYLKO GÓRNĄ CZĘŚĆ AUTA (odcina stop/hamulec na dole!)
ROOF_HEIGHT_RATIO = 0.45                         # Górne 45% wysokości auta to strefa kogutów/belek

MIN_BOX_WIDTH_PX = 32                            # Pomijamy mikroskopijne auta z daleka
MIN_DEPTH = 0.55                                 # WYMAGANA GŁĘBOKOŚĆ MIGANIA: światło stopu świeci ciągle (~0.1), kogut musi przygasać!
MIN_AMPLITUDE = 0.04                             # Wyższy próg amplitudy odrzuca drgania i słabe odblaski

# Progi kolorów HSV (złagodzone pod przepalone LED-y i gorsze kamery)
RED_HSV_LO1 = (0, 55, 145)
RED_HSV_HI1 = (14, 255, 255)
RED_HSV_LO2 = (166, 55, 145)
RED_HSV_HI2 = (180, 255, 255)

BLUE_H_RANGE = (88, 138)                         # Rozszerzony zakres H niebieskiego
BLUE_S_MIN = 45                                  # Obniżone S dla przepalonych środków LED
BLUE_V_MIN = 155                                 # Obniżone V dla słabszych kamer

# Parametry detekcji rdzenia + aureoli (Core + Halo) oraz białego stroboskopu (USA)
TOPHAT_THRESHOLD = 18                            # Minimalny kontrast lokalnego maksimum jasności (0-255)
TOPHAT_KERNEL_RATIO = 0.28                       # Rozmiar okna Top-Hat względem szerokości auta
WHITE_STROBE_S_MAX = 55                          # Maksymalne nasycenie dla białego stroboskopu (wig-wag / USA)
WHITE_STROBE_V_MIN = 215                         # Minimalna jasność dla białego stroboskopu
HALO_CHROMA_MIN = 14                             # Minimalna różnica Cr/Cb od neutralnego 128 w aureoli

# Progi oceny prawdopodobieństwa (Probability / Confidence Level)
P_COUNTERPHASE = 0.92                            # Przeciwfaza: Czerwony/Niebieski, Niebieski/Niebieski, Czerwony/Biały, Niebieski/Biały
P_BLUE_MULTI = 0.84                              # Niebieski błyskający w kilku komórkach siatki
P_RED_ROOF_MULTI = 0.80                          # Czerwony (lub czerwono-biały) migający na górze auta (wzorzec USA!)
P_SINGLE_BLUE = 0.65                             # Miga 1 wyraźna niebieska komórka (np. z daleka)
P_RED_ONLY = 0.72                                # Miga czerwony w górnej strefie auta (belka/podszybie USA)
P_RED_LOWER = 0.50                               # Czerwony tylko na dole auta (kierunkowskaz / awaryjne -> brak dowodu)
P_WHITE_STROBE = 0.76                            # Wyraźny biały stroboskop (np. wig-wag w USA)
P_NO_BLINK = 0.47                                # Brak rozpoznanego wzorca migania

# =========================================================================
# 5. PIPELINE HYSTERESIS & EVIDENCE (EmergencyPipeline)
# =========================================================================
DECAY_RATE = 0.93                                # Szybciej gasną dowody, jeśli sygnał zaniknie
EVIDENCE_MIN = -3.0                              # Dolny limit skumulowanych dowodów
EVIDENCE_MAX = 6.0                               # Górny limit skumulowanych dowodów
CONFIRMED_ON_THRESHOLD = 5.2                     # Lekko obniżony próg wejścia w stan CONFIRMED (szybsza reakcja)
CONFIRMED_OFF_THRESHOLD = 2.2                    # Próg wyjścia ze stanu CONFIRMED
PRIOR_EMERGENCY_PROB = 0.05                      # Aprioryczne prawdopodobieństwo (5%)
ASSESS_EVERY_N_FRAMES = 3                        # Ocena wzorca migania co N-tą klatkę

# =========================================================================
# 6. OUTPUT & JSON SETTINGS
# =========================================================================
ENABLE_JSON_OUTPUT = True
ONLY_OUTPUT_IF_EMERGENCY = True
SAVE_JSON_TO_FILE = True
OUTPUT_JSON_PATH = Path("output_metadata.json")