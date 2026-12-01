"""
Analizator świateł (bez pamięci): observe() - jedna klatka, assess() - ocena okna czasowego.
Stan aut i decyzja są w pipeline.py (Vehicle, EmergencyPipeline).

Uruchomienie:
    python light_detector.py video/clip-01.mp4            # zaznaczasz auto, tracker je śledzi
    python light_detector.py video/clip-01.mp4 --yolo yolo26n_openvino_model   # auta z YOLO
    python light_detector.py video/clip-01.mp4 --full     # cała klatka, gęstsza siatka
    dodatkowo: --save wynik.mp4  (zapis podglądu do pliku)
               --team              (detektor zespołu z detect_video.py, OpenVINO na GPU)
               --device intel:gpu  (YOLO na zintegrowanej grafice)
               --realtime          (odtwarzanie w tempie nagrania)
               --yolo-every 2      (YOLO co 2. klatkę - prawie 2x szybciej)
Klawisze: q - wyjście, spacja - pauza, m - maski kolorów, g - siatka komórek,
          n - kolejna klatka w pauzie,
          r - zaznacz auto ponownie (np. gdy tracker je zgubi)
Najlepszy tracker (CSRT) wymaga: pip install opencv-contrib-python
"""
import argparse
import time

import cv2
import numpy as np

from pipeline import EmergencyPipeline


class LightBlinkDetector:
    def __init__(self, fps=30.0, window_seconds=1.5, grid=(4, 4),
                 v_min=190, s_min=100,
                 min_lit=0.02, min_amp=0.03, min_hz=1.0, max_hz=8.0,
                 min_blob_area=6, min_depth=0.5,
                 min_history_s=0.8, min_box_w=40, p_red_only=0.5, p_single=0.6, top_margin=0.15, blue_h=(85, 135), min_cycles=2):
        """
        min_history_s - po ilu sekundach historii zaczynamy decydować (wcześniej 1.5 s)
        p_red_only    - ocena, gdy miga TYLKO czerwony. Domyślnie 0.5 = brak dowodu,
                        bo w Europie sygnały uprzywilejowane są niebieskie, a migający
                        czerwono-pomarańczowy to zwykle kierunkowskaz albo awaryjne
                        (pomarańcz w nocy przepala się do czerwonego). Dla USA podnieś.
        p_single      - ocena, gdy miga tylko JEDNA niebieska komórka. Belka/lampy
                        radiowozu prawie zawsze zajmują kilka komórek (lewa/prawa
                        lampa), a pojedyncza migocząca plamka to często latarnia
                        w tle - słabszy dowód, auto potwierdza się wolniej
        min_box_w     - minimalna szerokość boxa (px); mniejsze auta są za małe,
                        żeby wiarygodnie ocenić światła - nie liczymy ich wcale
        min_cycles    - ile co najmniej zapaleń musi być w oknie, żeby uznać miganie
        top_margin    - o jaką część wysokości boxa rozszerzyć go w górę
                        (detektor aut często ucina belkę na dachu)
        min_depth     - minimalna głębokość migania (max-min)/max: lampa, która miga,
                        prawie gaśnie (~1.0); stałe światło z drganiem boxa ~0.1
        min_blob_area - minimalne pole (px) plamy światła, mniejsze = szum
        grid     - (wiersze, kolumny) siatki, na którą dzielimy box
        v_min    - minimalna jasność piksela (V w HSV), żeby uznać go za światło
        s_min    - minimalne nasycenie (S), żeby uznać go za kolorowy
        min_lit  - ułamek pikseli komórki, od którego komórka "ma światło"
        min_amp  - minimalna zmiana sygnału komórki w oknie, poniżej = szum
        """
        self.fps = fps
        self.buffer_size = max(4, int(fps * window_seconds))
        self.grid = grid
        self.v_min, self.s_min = v_min, s_min
        self.min_lit, self.min_amp = min_lit, min_amp
        self.min_hz, self.max_hz = min_hz, max_hz
        self.min_blob_area = min_blob_area
        self.min_depth = min_depth
        self.min_history = max(4, int(fps * min_history_s))
        self.top_margin = top_margin
        self.min_box_w = min_box_w
        self.p_red_only = p_red_only
        self.p_single = p_single
        self.blue_h = blue_h
        self.min_cycles = min_cycles
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    # ---------------------------------------------------------------- 1 klatka
    def masks(self, bgr):
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        lo_s, lo_v = self.s_min, self.v_min
        red = (cv2.inRange(hsv, (0, lo_s, lo_v), (10, 255, 255)) |
               cv2.inRange(hsv, (170, lo_s, lo_v), (180, 255, 255)))
        # 85..135: w nocy środek niebieskiej lampy często wychodzi turkusowy (H ~85-95)
        blue = cv2.inRange(hsv, (self.blue_h[0], lo_s, lo_v), (self.blue_h[1], 255, 255))
        return red, blue

    def _cells(self, mask):
        """Ułamek świecących pikseli w każdej komórce -> tablica (wiersze, kolumny).
        INTER_AREA przy zmniejszaniu uśrednia wszystkie piksele wpadające do komórki."""
        rows, cols = self.grid
        return cv2.resize((mask > 0).astype(np.float32), (cols, rows),
                          interpolation=cv2.INTER_AREA)

    def _blobs(self, mask):
        """Plamy światła w masce -> lista (x1, y1, x2, y2) w układzie wycinka.
        Domknięcie morfologiczne skleja segmenty jednej lampy LED w jedną plamę."""
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
        n, _, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
        out = []
        for k in range(1, n):                       # 0 = tło
            x, y, w, h, area = stats[k]
            if area >= self.min_blob_area:
                out.append((int(x), int(y), int(x + w), int(y + h)))
        return out

    @staticmethod
    def _crop(frame, box):
        H, W = frame.shape[:2]
        if box is None:
            return frame, (0, 0, W, H)
        x1, y1, x2, y2 = map(int, box)
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        return frame[y1:y2, x1:x2], (x1, y1, x2, y2)

    # ---------------------------------------------------------------- w czasie
    @staticmethod
    def _neighborhood(S):
        """Suma każdej komórki z 8 sąsiadami, dla każdej klatki. S: (czas, wiersze, kolumny)."""
        P = np.pad(S, ((0, 0), (1, 1), (1, 1)))
        rows, cols = S.shape[1:]
        return sum(P[:, di:di + rows, dj:dj + cols]
                   for di in range(3) for dj in range(3))

    def _blink_hz(self, sig):
        sig = np.asarray(sig)
        lo, hi = sig.min(), sig.max()
        amp = hi - lo
        if amp < self.min_amp or amp / (hi + 1e-9) < self.min_depth:
            return 0.0
        on_t, off_t = lo + 0.6 * amp, lo + 0.3 * amp      # histereza
        state, rising = sig[0] > on_t, 0
        for v in sig[1:]:
            if not state and v > on_t:
                state, rising = True, rising + 1
            elif state and v < off_t:
                state = False
        if rising < self.min_cycles:       # jedno zapalenie to jeszcze nie miganie
            return 0.0
        return rising / (len(sig) / self.fps)

    def observe(self, frame, box):
        """JEDNA klatka, bez pamięci.
        box - (x1, y1, x2, y2) auta albo None = cała klatka.
        Zwraca dict albo None (box za mały):
          r, b   - ułamek świecących pikseli w komórkach siatki (wiersze, kolumny)
          blobs  - plamy światła [(x1, y1, x2, y2, 'r'/'b')] znormalizowane 0..1 do boxa
          box    - analizowany box (z marginesem w górę, przycięty do klatki)"""
        if box is not None and box[2] - box[0] < self.min_box_w:
            return None
        if box is not None and self.top_margin:
            x1, y1, x2, y2 = box
            box = (x1, y1 - self.top_margin * (y2 - y1), x2, y2)
        crop, box = self._crop(frame, box)
        rows, cols = self.grid
        if crop.shape[0] < rows or crop.shape[1] < cols:
            return None
        bw, bh = box[2] - box[0], box[3] - box[1]
        red, blue = self.masks(crop)
        blobs = [(x1 / bw, y1 / bh, x2 / bw, y2 / bh, key)
                 for key, mask in (("r", red), ("b", blue))
                 if cv2.countNonZero(mask)           # pusta maska -> nie szukamy plam
                 for x1, y1, x2, y2 in self._blobs(mask)]
        return {"r": self._cells(red), "b": self._cells(blue), "blobs": blobs, "box": box}

    def assess(self, r_hist, b_hist, blob_hist, box):
        """Ocena okna czasowego. Historia przychodzi z zewnątrz (z obiektu auta).
        box - analizowany box z ostatniej obserwacji (obs["box"]).
        Zwraca (p, lamps, blink_cells):
          p           - 0.5 za mało historii / 0.47 nie miga / p_single miga 1 komórka /
                        0.75 miga niebieski w kilku komórkach /
                        0.9 czerwony i niebieski w przeciwfazie / p_red_only miga tylko czerwony
          lamps       - boxy migających lamp [(x1, y1, x2, y2, 'r'/'b', Hz)]
          blink_cells - migające komórki [(wiersz, kol, 'r'/'b', Hz)]"""
        if len(r_hist) < self.min_history:
            return 0.5, [], []
        rows, cols = self.grid
        # (czas, wiersze, kolumny); z bufora pierścieniowego przychodzi gotowa tablica
        R = r_hist if isinstance(r_hist, np.ndarray) else np.stack(r_hist)
        B = b_hist if isinstance(b_hist, np.ndarray) else np.stack(b_hist)
        blink_cells, best = [], {"r": None, "b": None}
        for key, S in (("r", R), ("b", B)):
            N = self._neighborhood(S)
            amps = np.ptp(S, axis=0)                       # amplituda każdej komórki
            for i, j in zip(*np.where(amps >= self.min_amp)):
                hz = self._blink_hz(S[:, i, j])
                # drugi warunek: suma z sąsiadami też musi migać - odrzuca stałe
                # światło, które tylko przesuwa się między komórkami przy drganiu boxa
                if (self.min_hz <= hz <= self.max_hz and
                        self.min_hz <= self._blink_hz(N[:, i, j]) <= self.max_hz):
                    blink_cells.append((int(i), int(j), key, round(hz, 1)))
                    if best[key] is None or amps[i, j] > np.ptp(best[key]):
                        best[key] = S[:, i, j]
        if not blink_cells:
            return 0.47, [], []                            # słaby dowód "przeciw"

        corr = 0.0
        sr, sb = best["r"], best["b"]
        if sr is not None and sb is not None and np.std(sr) > 0 and np.std(sb) > 0:
            corr = float(np.corrcoef(sr, sb)[0, 1])
        if corr < -0.3:
            p = 0.9                                        # czerwony i niebieski naprzemiennie
        elif sum(k == "b" for _, _, k, _ in blink_cells) >= 2:
            p = 0.75                                       # miga niebieski w kilku miejscach
        elif any(k == "b" for _, _, k, _ in blink_cells):
            p = self.p_single                              # miga jedna niebieska komórka
        else:
            p = self.p_red_only                            # miga tylko czerwony

        # stabilne boxy lamp: plamy z całego okna, które leżały w migających komórkach
        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1
        lamps = []
        for i, j, key, hz in blink_cells:
            sel = [b for fb in blob_hist for b in fb if b[4] == key
                   and min(rows - 1, int((b[1] + b[3]) / 2 * rows)) == i
                   and min(cols - 1, int((b[0] + b[2]) / 2 * cols)) == j]
            if sel:
                lamps.append((int(x1 + min(b[0] for b in sel) * bw),
                              int(y1 + min(b[1] for b in sel) * bh),
                              int(x1 + max(b[2] for b in sel) * bw),
                              int(y1 + max(b[3] for b in sel) * bh), key, hz))
        return p, lamps, blink_cells


# =========================================================================
# Podgląd
# =========================================================================
def draw_vehicle(frame, v, grid=None):
    """Rysuje auto (czerwone = CONFIRMED), jego p i boxy migających lamp.
    grid - jeśli podany, rysuje też siatkę komórek (debug)."""
    color = (0, 0, 255) if v.state == "CONFIRMED" else (0, 200, 0)
    x1, y1, x2, y2 = map(int, v.box)
    if grid is not None and v.analyzed_box is not None:
        ax1, ay1, ax2, ay2 = v.analyzed_box
        rows, cols = grid
        cw, ch = (ax2 - ax1) / cols, (ay2 - ay1) / rows
        hot = {(i, j): k for i, j, k, _ in v.blink_cells}
        for i in range(rows):
            for j in range(cols):
                c = {"r": (0, 0, 255), "b": (255, 0, 0)}.get(hot.get((i, j)), (80, 80, 80))
                cv2.rectangle(frame, (int(ax1 + j * cw), int(ay1 + i * ch)),
                              (int(ax1 + (j + 1) * cw), int(ay1 + (i + 1) * ch)), c, 1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    label = ("UPRZYWILEJOWANY " if v.state == "CONFIRMED" else "") + \
            f"#{v.track_id} p={v.probability:.2f}"
    cv2.putText(frame, label, (x1, max(15, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    for lx1, ly1, lx2, ly2, k, hz in v.lamps:
        col = (0, 0, 255) if k == "r" else (255, 0, 0)
        cv2.rectangle(frame, (lx1 - 2, ly1 - 2), (lx2 + 2, ly2 + 2), col, 2)
        cv2.putText(frame, f"{hz}Hz", (lx1, ly2 + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)


class IouTracker:
    """Prosty tracker: łączy boxy z kolejnych klatek po największym IoU.
    Wystarcza, bo auta przesuwają się między klatkami o kilka pikseli."""

    def __init__(self, iou_min=0.3, max_missing=10, smooth=0.5):
        """smooth - wygładzanie boxa (0 = bez, 0.5 = pół nowego, pół starego).
        Detektor bez wygładzania "drga" o kilka pikseli, a drgający box zmienia ilość
        kolorowych pikseli w komórkach - to wyglądało jak miganie."""
        self.iou_min, self.max_missing, self.smooth = iou_min, max_missing, smooth
        self.tracks = {}          # id -> [box, ile klatek niewidziany]
        self.next_id = 1

    @staticmethod
    def iou(a, b):
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / union if union > 0 else 0.0

    def update(self, boxes):
        """boxes: [(x1, y1, x2, y2)] -> {id: box}"""
        pairs = sorted(((self.iou(t[0], b), tid, bi)
                        for tid, t in self.tracks.items() for bi, b in enumerate(boxes)),
                       reverse=True)
        used_t, used_b, out = set(), set(), {}
        for score, tid, bi in pairs:                  # zachłannie: najlepsze dopasowania
            if score < self.iou_min:
                break
            if tid in used_t or bi in used_b:
                continue
            used_t.add(tid); used_b.add(bi)
            old, new, a = self.tracks[tid][0], boxes[bi], self.smooth
            box = tuple(a * o + (1 - a) * n for o, n in zip(old, new))
            self.tracks[tid] = [box, 0]
            out[tid] = box
        for bi, b in enumerate(boxes):                # nowe auta
            if bi not in used_b:
                self.tracks[self.next_id] = [b, 0]
                out[self.next_id] = b
                self.next_id += 1
        for tid in list(self.tracks):                 # starzenie niedopasowanych
            if tid not in out:
                self.tracks[tid][1] += 1
                if self.tracks[tid][1] > self.max_missing:
                    del self.tracks[tid]
        return out


def team_boxes(result, team, iou_tracker, frame_shape):
    """Wynik detektora zespołu (detect_video.VehicleDetector) -> {track_id: box}.

    1. Pomijamy boxy "dryfujące": tracker zespołu przez 15 klatek trzyma stary box
       auta, którego detektor już nie widzi. Taki box stoi w miejscu, a obraz pod nim
       się przesuwa - kolorowe światła z tła przechodzą przez komórki i wygląda to
       jak miganie.
    2. Pomijamy maskę własnego auta (kamera samochodowa): szeroki box przy dolnej
       krawędzi kadru. Na masce odbijają się światła radiowozu przed nami.
    3. ID nadaje nasz IouTracker bez względu na klasę. Tracker zespołu łączy tylko
       boxy tej samej klasy, a YOLO często zmienia klasę vana (car/bus/truck) -
       każda zmiana to nowe ID i utrata historii migania.
    """
    H, W = frame_shape[:2]
    if isinstance(result, dict):                       # wersja z maina
        dets = [d for d in result["vehicles"]
                if team.tracker.tracks.get(d.get("track_id"), {}).get("missed", 0) == 0]
    else:                                              # starsza wersja: lista detekcji
        dets = result
    boxes = [d["bbox"] for d in dets
             if not (d["bbox"][3] >= 0.97 * H and d["bbox"][2] - d["bbox"][0] >= 0.4 * W)]
    return iou_tracker.update(boxes)


def create_tracker():
    """CSRT jest najdokładniejszy, ale wymaga opencv-contrib-python.
    MIL jest w zwykłym opencv-python - słabszy, ale zawsze dostępny."""
    for name in ("TrackerCSRT_create", "TrackerKCF_create", "TrackerMIL_create"):
        for mod in (cv2, getattr(cv2, "legacy", None)):
            if mod is not None and hasattr(mod, name):
                print(f"Tracker: {name}")
                return getattr(mod, name)()
    raise SystemExit("Brak trackerów w OpenCV - zainstaluj opencv-contrib-python")


def select_and_track(frame):
    x, y, w, h = cv2.selectROI("zaznacz auto (Enter)", frame)
    cv2.destroyWindow("zaznacz auto (Enter)")
    if w == 0 or h == 0:
        return None
    tracker = create_tracker()
    tracker.init(frame, (x, y, w, h))
    return tracker


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--full", action="store_true", help="cała klatka zamiast zaznaczenia")
    ap.add_argument("--yolo", metavar="MODEL", help="auta z YOLO + tracking, np. yolo26n_openvino_model")
    ap.add_argument("--grid", type=int, nargs=2, default=None, metavar=("WIERSZE", "KOLUMNY"))
    ap.add_argument("--team", action="store_true",
                    help="auta z detektora zespołu (detect_video.VehicleDetector, OpenVINO na GPU,"
                         " z własnym trackerem) - najszybsza opcja")
    ap.add_argument("--device", default=None,
                    help="--team: GPU / CPU / NPU (domyślnie GPU);"
                         " --yolo: intel:gpu / intel:npu / intel:cpu")
    ap.add_argument("--realtime", action="store_true",
                    help="odtwarzaj w tempie nagrania (domyślnie: tak szybko, jak się da)")
    ap.add_argument("--yolo-every", type=int, default=1, metavar="N",
                    help="YOLO co N-tą klatkę (światła i tak analizowane w każdej)")
    ap.add_argument("--save", metavar="PLIK.mp4", help="zapisz podgląd do pliku")
    ap.add_argument("--no-window", action="store_true", help="bez okna (np. tylko --save)")
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("Nie da się odczytać wideo")

    tracker, track_id, model, team = None, 0, None, None
    if a.full:
        grid = tuple(a.grid) if a.grid else (8, 8)
    elif a.team:
        from detect_video import VehicleDetector, ensure_openvino_model
        team = VehicleDetector(ensure_openvino_model(), device=a.device or "GPU")
        # wygładzanie słabsze, bo detektor zespołu już wygładza boxy
        iou_tracker = IouTracker(max_missing=int(fps / 3), smooth=0.3)
        grid = tuple(a.grid) if a.grid else (4, 4)
    elif a.yolo:
        from ultralytics import YOLO
        model = YOLO(a.yolo, task="detect")
        grid = tuple(a.grid) if a.grid else (4, 4)
    else:
        grid = tuple(a.grid) if a.grid else (4, 4)
        tracker = select_and_track(frame)

    writer = None
    if a.save:
        h, w = frame.shape[:2]
        writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    det = LightBlinkDetector(fps=fps, grid=grid)
    pipeline = EmergencyPipeline(det, fps=fps)
    paused, show_m, show_grid = False, False, False
    frame_no, yolo_boxes = 0, {}
    t_yolo = t_light = fps_view = 0.0
    t_prev = time.perf_counter()
    while ok:
        t_start = time.perf_counter()
        vis = frame.copy()

        # ---- skąd biorą się boxy aut: {track_id: box}
        boxes, lost = {}, False
        if team is not None:
            if frame_no % a.yolo_every == 0:
                t0 = time.perf_counter()
                # kopia: detektor zespołu rysuje swoje ramki na klatce, którą dostaje,
                # a te kolorowe ramki zepsułyby analizę kolorów świateł
                _, result = team.process_frame(frame.copy())
                yolo_boxes = team_boxes(result, team, iou_tracker, frame.shape)
                t_yolo = 0.9 * t_yolo + 0.1 * (time.perf_counter() - t0)
            boxes = dict(yolo_boxes)
        elif model is not None:
            if frame_no % a.yolo_every == 0:       # w pozostałych klatkach: ostatnie boxy
                t0 = time.perf_counter()
                r = model.track(frame, persist=True, classes=[2, 3, 5, 7],  # car, moto, bus, truck
                                conf=0.25, verbose=False, device=a.device)[0]
                yolo_boxes = {}
                if r.boxes.id is not None:
                    for b, tid in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.id.int().tolist()):
                        yolo_boxes[tid] = tuple(b)
                t_yolo = 0.9 * t_yolo + 0.1 * (time.perf_counter() - t0)
            boxes = dict(yolo_boxes)
        elif tracker is not None:
            found, (x, y, w, h) = tracker.update(frame)
            if found:
                boxes[track_id] = (x, y, x + w, y + h)   # NOWA pozycja auta w tej klatce
            else:
                lost = True
        elif a.full:
            boxes[0] = None

        # ---- analiza świateł + decyzja dla każdego auta
        t0 = time.perf_counter()
        vehicles = pipeline.process(frame, list(boxes.items()))
        t_light = 0.9 * t_light + 0.1 * (time.perf_counter() - t0)
        for v in vehicles:
            if v.last_seen == pipeline.frame_idx - 1:      # rysuj tylko auta z tej klatki
                draw_vehicle(vis, v, grid if show_grid else None)
        now = time.perf_counter()
        fps_view = 0.9 * fps_view + 0.1 / max(1e-6, now - t_prev) if fps_view else 1 / max(1e-6, now - t_prev)
        t_prev = now
        cv2.putText(vis, f"FPS {fps_view:.0f} | detektor {1000 * t_yolo:.0f} ms | swiatla {1000 * t_light:.1f} ms",
                    (10, vis.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        if lost:
            cv2.putText(vis, "Auto zgubione - wcisnij r, zeby zaznaczyc ponownie",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        if writer is not None:
            writer.write(vis)

        key = 255
        if not a.no_window:
            cv2.imshow("light detector", vis)
            if show_m:
                red, blue = det.masks(frame)
                m = np.zeros_like(frame)
                m[red > 0], m[blue > 0] = (0, 0, 255), (255, 0, 0)
                cv2.imshow("maski", m)
            # czekamy tylko tyle, ile zostało do czasu następnej klatki - przetwarzanie
            # też zajmuje czas, więc stałe 1000/fps ms spowalniało odtwarzanie
            elapsed_ms = 1000 * (time.perf_counter() - t_start)
            wait = max(1, int(1000 / fps - elapsed_ms)) if a.realtime else 1
            key = cv2.waitKey(0 if paused else wait) & 0xFF
        if key == ord("q"):
            break
        elif key == ord(" "):
            paused = not paused
        elif key == ord("m"):
            show_m = not show_m
            if not show_m:
                cv2.destroyWindow("maski")
        elif key == ord("g"):
            show_grid = not show_grid
        elif key == ord("r") and tracker is not None:
            tracker = select_and_track(frame)
            track_id += 1           # nowe auto = nowy obiekt Vehicle, czysta historia
        if not paused or key == ord("n"):
            ok, frame = cap.read()
            frame_no += 1

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
