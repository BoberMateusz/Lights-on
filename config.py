from pathlib import Path

# =========================================================================
# 1. MODEL & DEVICE SETTINGS
# =========================================================================
MODEL_NAME = "yolo26s.pt"                       # Model bazowy YOLO: wersja Medium
MODEL_DIR = Path("yolo26s_openvino_model")       # Katalog z przekonwertowanym modelem OpenVINO dla wersji M
MODEL_XML = MODEL_DIR / "yolo26s.xml"            # Plik wag OpenVINO XML dla Medium
OPENVINO_DEVICE = "NPU"                          # Domyślne urządzenie OpenVINO: GPU / CPU / NPU / AUTO
INPUT_SIZE = (736, 1280)                         # (height, width) of the network input; larger = better for distant cars. Delete the old *_openvino_model folder after changing!

# Klucze COCO mapowane do jednolitej kategorii 'Vehicle'
# 2: car, 3: motorcycle, 5: bus (dostawcze/karetki), 7: truck
TARGET_CLASSES = {2, 3, 5, 7}

# =========================================================================
# 2. CONFIDENCE & DETECTION THRESHOLDS
# =========================================================================
BASE_CONF_THRESHOLD = 0.45                       # Domyślny próg pewności detekcji
NIGHT_CONF_THRESHOLD = 0.20                      # Obniżony próg pewności w nocy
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
WINDOW_SECONDS = 1.5                             # Nieco krótsze okno = szybsza reakcja
GRID_SIZE = (4, 6)                               # Lżejsza siatka (mniej obliczeń, szybciej)
TOP_MARGIN = 0.15                                # Margines nad autem
ROOF_ONLY_ANALYSIS = True                        # ANALIZUJEMY TYLKO GÓRNĄ CZĘŚĆ AUTA (odcina stop/hamulec na dole!)
ROOF_HEIGHT_RATIO = 1.00                         # Górne 45% wysokości auta to strefa kogutów/belek

MIN_BOX_WIDTH_PX = 14                            # Pomijamy mikroskopijne auta z daleka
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

# Probability levels (Probability / Confidence Level)
P_COUNTERPHASE = 0.92                            # Przeciwfaza: Czerwony/Niebieski, Niebieski/Niebieski, Czerwony/Biały, Niebieski/Biały
P_BLUE_MULTI = 0.84                              # Niebieski błyskający w kilku komórkach siatki
P_RED_ROOF_MULTI = 0.62                          # Czerwony (lub czerwono-biały) migający na górze auta (wzorzec USA!)
P_SINGLE_BLUE = 0.65                             # Miga 1 wyraźna niebieska komórka (np. z daleka)
P_RED_ONLY = 0.58                                # Miga czerwony w górnej strefie auta (belka/podszybie USA)
P_RED_LOWER = 0.50                               # Czerwony tylko na dole auta (kierunkowskaz / awaryjne -> brak dowodu)
P_WHITE_STROBE = 0.76                            # Wyraźny biały stroboskop (np. wig-wag w USA)
P_NO_BLINK = 0.40                                # Brak rozpoznanego wzorca migania


# --- New blink-test parameters (all of them are now really passed to LightBlinkDetector) ---
MIN_HZ = 2.0                                     # Below this = hazard lights / turn signals (about 1-1.7 Hz in the EU)
MAX_HZ = 12.0
MIN_CYCLES = 3                                   # Minimum number of rising edges in the window
MIN_DUTY = 0.10                                  # Fraction of time the lamp is ON: below = noise spikes
MAX_DUTY = 0.90                                  # above = steady light (brake light)
SPECTRAL_SHARE = 0.50                            # Share of band power the FFT peak must hold (noise rejection)
COUNTERPHASE_CORR = -0.35                        # Correlation of red vs blue signals regarded as counter-phase
MIN_LAMP_OBS = 6                                 # Minimum number of frames in which the lamp blob must be seen
UPSCALE_MIN_W = 96                               # Crops narrower than this (px) are upscaled (distant vehicles)
SMALL_BOX_W = 70                                 # Boxes narrower than this get the relaxed single-lamp rule
P_BLUE_SMALL = 0.78                              # Single blinking blue cell on a distant vehicle

# --- Runtime ---
CONFIRM_MIN_SECONDS = 0.4                        # Continuous valid blinking required before CONFIRMED
YOLO_EVERY_N_FRAMES = 1                          # 1 = detect on every frame (GPU has the headroom)
TRACK_MAX_MISSING_FRAMES = 8                     # Keep the track ID alive across YOLO dropouts

# =========================================================================
# 5. PIPELINE HYSTERESIS & EVIDENCE (EmergencyPipeline)
# =========================================================================
DECAY_RATE = 0.93                               # Szybciej gasną dowody, jeśli sygnał zaniknie
EVIDENCE_MIN = -3.0                              # Dolny limit skumulowanych dowodów
EVIDENCE_MAX = 6.0                               # Górny limit skumulowanych dowodów
CONFIRMED_ON_THRESHOLD = 4.2                     # Lekko obniżony próg wejścia w stan CONFIRMED (szybsza reakcja)
CONFIRMED_OFF_THRESHOLD = 2.0                    # Próg wyjścia ze stanu CONFIRMED
PRIOR_EMERGENCY_PROB = 0.05                      # Aprioryczne prawdopodobieństwo (5%)
ASSESS_EVERY_N_FRAMES = 2                        # Ocena wzorca migania co N-tą klatkę

# =========================================================================
# 6. OUTPUT & JSON SETTINGS
# =========================================================================
ENABLE_JSON_OUTPUT = True
ONLY_OUTPUT_IF_EMERGENCY = True
SAVE_JSON_TO_FILE = True
OUTPUT_JSON_PATH = Path("output_metadata.json")