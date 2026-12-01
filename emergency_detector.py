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
               --fast              (offline: bez zegara kamery, każda klatka, tak szybko, jak się da)
               --yolo-every 2      (detektor aut co 2. klatkę na stałe; domyślnie
                                    sam dobiera co ile klatek, żeby nadążyć za filmem)
Klawisze: q - wyjście, spacja - pauza, m - maski kolorów, g - siatka komórek,
          n - kolejna klatka w pauzie,
          r - zaznacz auto ponownie (np. gdy tracker je zgubi)
Najlepszy tracker (CSRT) wymaga: pip install opencv-contrib-python
"""
import argparse
import sys
import time
import config
from collections import deque

import cv2
import numpy as np

from pipeline import EmergencyPipeline


class LightBlinkDetector:
    def __init__(self, fps=30.0, window_seconds=1.5, grid=(6, 6),
                 v_min=150, s_min=70, red_h=14,
                 min_lit=0.02, min_amp=0.03, min_hz=1.0, max_hz=8.0,
                 min_blob_area=4, min_depth=0.5,
                 min_history_s=0.5, min_box_w=32,
                 p_red_only=0.50, p_single=0.505,
                 top_margin=0.25, blue_h=(90, 135), min_cycles=2,
                 s_min_blue=80, v_min_blue=200,
                 p_blue_multi=0.80, tophat=20, tophat_px=config.TOPHAT_KERNEL_PX):
        self.fps = fps
        self.buffer_size = max(4, int(fps * window_seconds))
        self.grid = grid
        self.v_min, self.s_min = v_min, s_min
        self.red_h = red_h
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
        self.s_min_blue, self.v_min_blue = s_min_blue, v_min_blue
        self.p_blue_multi = p_blue_multi
        self.tophat = tophat
        self.tophat_px = tophat_px | 1
        self.min_cycles = min_cycles
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._halo_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self._tophat_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (self.tophat_px, self.tophat_px))
    # ---------------------------------------------------------------- 1 klatka
    def masks(self, bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

        red = (
            cv2.inRange(hsv, (0, self.s_min, self.v_min), (self.red_h, 255, 255)) |
            cv2.inRange(hsv, (180 - self.red_h, self.s_min, self.v_min), (180, 255, 255))
        )

        blue = cv2.inRange(
            hsv,
            (self.blue_h[0], self.s_min_blue, self.v_min_blue),
            (self.blue_h[1], 255, 255),
        )

        if self.tophat and cv2.countNonZero(blue):
            th = cv2.morphologyEx(hsv[:, :, 2], cv2.MORPH_TOPHAT, self._tophat_kernel)
            blue &= (th >= self.tophat).astype(np.uint8) * 255

        # Recover overexposed white LED centers touching a verified blue strobe halo
        if cv2.countNonZero(blue):
            white_core = (
                (hsv[:, :, 1] <= config.WHITE_CORE_S_MAX) &
                (hsv[:, :, 2] >= config.WHITE_CORE_V_MIN)
            ).astype(np.uint8) * 255
            if cv2.countNonZero(white_core):
                blue_halo = cv2.dilate(blue, self._halo_kernel, iterations=1)
                blue = cv2.bitwise_or(blue, cv2.bitwise_and(white_core, blue_halo))

        return red, blue

    def prepare_frame(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Computes red and blue masks once per frame for fast ROI slicing."""
        return self.masks(frame)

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

    def _blink_hz(self, sig: np.ndarray, timestamps: np.ndarray | None = None) -> float:
        sig = np.asarray(sig)
        lo, hi = sig.min(), sig.max()
        amp = hi - lo
        if amp < self.min_amp or amp / (hi + 1e-9) < self.min_depth:
            return 0.0
        on_t, off_t = lo + 0.6 * amp, lo + 0.3 * amp
        state, rising = sig[0] > on_t, 0
        for v in sig[1:]:
            if not state and v > on_t:
                state, rising = True, rising + 1
            elif state and v < off_t:
                state = False
        if rising < self.min_cycles:
            return 0.0

        if timestamps is not None and len(timestamps) >= 2:
            duration = float(timestamps[-1] - timestamps[0])
            if duration <= 1e-3:
                return 0.0
        else:
            duration = len(sig) / self.fps

        return rising / duration

    def observe(self, frame, box, precomputed_masks: tuple[np.ndarray, np.ndarray] | None = None):
        if box is not None and box[2] - box[0] < self.min_box_w:
            return None
        if box is not None and self.top_margin:
            x1, y1, x2, y2 = box
            box = (x1, y1 - self.top_margin * (y2 - y1), x2, y2)

        _, box = self._crop(frame, box)
        x1, y1, x2, y2 = box
        rows, cols = self.grid
        if (y2 - y1) < rows or (x2 - x1) < cols:
            return None

        bw, bh = x2 - x1, y2 - y1
        if precomputed_masks is not None:
            red = precomputed_masks[0][y1:y2, x1:x2]
            blue = precomputed_masks[1][y1:y2, x1:x2]
        else:
            red, blue = self.masks(frame[y1:y2, x1:x2])

        blobs = [
            (bx1 / bw, by1 / bh, bx2 / bw, by2 / bh, key)
            for key, mask in (("r", red), ("b", blue))
            if cv2.countNonZero(mask)
            for bx1, by1, bx2, by2 in self._blobs(mask)
        ]
        return {"r": self._cells(red), "b": self._cells(blue), "blobs": blobs, "box": box}

    def assess(self, r_hist, b_hist, blob_hist, box, timestamps=None):
        if len(r_hist) < self.min_history:
            return 0.5, [], []

        ts_arr = np.asarray(timestamps, dtype=np.float64) if timestamps is not None else None
        R = r_hist if isinstance(r_hist, np.ndarray) else np.stack(r_hist)
        B = b_hist if isinstance(b_hist, np.ndarray) else np.stack(b_hist)
        rows, cols = self.grid

        blink_cells, best = [], {"r": None, "b": None}
        blue_sigs = []

        for key, S in (("r", R), ("b", B)):
            N = self._neighborhood(S)
            amps = np.ptp(S, axis=0)
            for i, j in zip(*np.where(amps >= self.min_amp)):
                hz = self._blink_hz(S[:, i, j], ts_arr)
                if (
                    self.min_hz <= hz <= self.max_hz
                    and self.min_hz <= self._blink_hz(N[:, i, j], ts_arr) <= self.max_hz
                ):
                    blink_cells.append((int(i), int(j), key, round(hz, 1)))
                    if key == "b":
                        blue_sigs.append(S[:, i, j])
                    if best[key] is None or amps[i, j] > np.ptp(best[key]):
                        best[key] = S[:, i, j]

        if not blink_cells:
            return 0.47, [], []

        corr = 0.0
        sr, sb = best["r"], best["b"]
        if sr is not None and sb is not None and np.std(sr) > 0 and np.std(sb) > 0:
            corr = float(np.corrcoef(sr, sb)[0, 1])
        # przeciwfaza między niebieskimi komórkami: w wielu krajach (np. PL, DE)
        # służby mają tylko niebieskie lampy, migające naprzemiennie lewa/prawa
        corr_bb = 0.0
        sig = [x for x in blue_sigs if np.std(x) > 0]
        if len(sig) >= 2:
            C = np.corrcoef(np.stack(sig))
            corr_bb = float(C[np.triu_indices(len(sig), 1)].min())
        if corr < -0.3 or corr_bb < -0.3:
            p = 0.9                                        # lampy migają naprzemiennie
        elif len(blue_sigs) >= 2:
            p = self.p_blue_multi                          # miga niebieski w kilku miejscach
        elif any(k == "b" for _, _, k, _ in blink_cells):
            p = self.p_single                              # miga jedna niebieska komórka
        else:
            p = self.p_red_only                            # miga tylko czerwony


        # --- Weryfikacja stabilności położenia fizycznych blobów
        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1

        lamps = []

        # Maksymalne przesunięcie środka lampy w układzie
        # znormalizowanego boxa pojazdu.
        # 0.045 = 4.5% szerokości/wysokości boxa.
        max_center_shift = 0.045

        for i, j, key, hz in blink_cells:

            # Zbieramy osobno bloby z każdej klatki.
            candidates = []

            for frame_idx, frame_blobs in enumerate(blob_hist):
                for b in frame_blobs:
                    if b[4] != key:
                        continue

                    cx = (b[0] + b[2]) / 2
                    cy = (b[1] + b[3]) / 2

                    cell_i = min(rows - 1, int(cy * rows))
                    cell_j = min(cols - 1, int(cx * cols))

                    if cell_i == i and cell_j == j:
                        candidates.append(
                            (frame_idx, b, cx, cy)
                        )

            if not candidates:
                continue

            # Szukamy grupy blobów pojawiających się
            # w podobnym miejscu w kolejnych klatkach.
            best_group = []

            for seed in candidates:
                group = []
                used_frames = set()

                for candidate in candidates:
                    frame_idx, b, cx, cy = candidate

                    if frame_idx in used_frames:
                        continue

                    distance = (
                        (cx - seed[2]) ** 2 +
                        (cy - seed[3]) ** 2
                    ) ** 0.5

                    if distance <= max_center_shift:
                        group.append(candidate)
                        used_frames.add(frame_idx)

                if len(group) > len(best_group):
                    best_group = group

            # Jednorazowa plama lub niestabilne odbicie
            # nie wystarcza do uznania lampy.
            if len(best_group) < 2:
                continue

            # Box stabilnej plamy światła.
            selected = [item[1] for item in best_group]

            lx1 = min(b[0] for b in selected)
            ly1 = min(b[1] for b in selected)
            lx2 = max(b[2] for b in selected)
            ly2 = max(b[3] for b in selected)

            lamps.append((
                int(x1 + lx1 * bw),
                int(y1 + ly1 * bh),
                int(x1 + lx2 * bw),
                int(y1 + ly2 * bh),
                key,
                hz
            ))

        # Jeśli nie ma stabilnego fizycznego źródła światła,
        # nie traktujemy samego migania komórek jako mocnego dowodu.
        if not lamps:
            p = 0.47

        if lamps and bh > 0:
            # Downweight flashes that appear exclusively in the lower body (taillights/turn signals)
            has_roof_lamp = any(
                ((ly1 + ly2) * 0.5 - y1) / bh <= config.ROOF_ZONE_RATIO for _, ly1, _, ly2, _, _ in lamps)
            if not has_roof_lamp and p > 0.5:
                p = 0.5 + (p - 0.5) * config.LOWER_ZONE_WEIGHT

        return p, lamps, blink_cells


# =========================================================================
# Podgląd
# =========================================================================
def draw_vehicle(frame, v, grid=None):
    """Rysuje auto (czerwone = CONFIRMED), pewność (confidence) i boxy migających lamp.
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
    # pewność w % i słownie (bez polskich znaków - putText ich nie obsługuje)
    label = ("UPRZYWILEJOWANY " if v.state == "CONFIRMED" else "") + \
            f"#{v.track_id} {100 * v.confidence:.0f}% ({v.confidence_level})"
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

    def __init__(self, iou_min=0.25, max_missing=10, smooth=0.35):
        self.iou_min = iou_min
        self.max_missing = max_missing
        self.smooth = smooth
        # tid -> {"box": (x1, y1, x2, y2), "missed": int, "vel": (vx, vy)}
        self.tracks: dict[int, dict] = {}
        self.next_id = 1

    @staticmethod
    def iou(a, b):
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / union if union > 0 else 0.0

    def update(self, boxes):
        predicted = {}
        for tid, t in self.tracks.items():
            bx1, by1, bx2, by2 = t["box"]
            vx, vy = t["vel"]
            predicted[tid] = (bx1 + vx, by1 + vy, bx2 + vx, by2 + vy)

        pairs = sorted(
            ((self.iou(pbox, b), tid, bi) for tid, pbox in predicted.items() for bi, b in enumerate(boxes)),
            reverse=True,
        )
        used_t, used_b, out = set(), set(), {}

        for score, tid, bi in pairs:
            if score < self.iou_min:
                break
            if tid in used_t or bi in used_b:
                continue
            used_t.add(tid)
            used_b.add(bi)

            pbox = predicted[tid]
            new_box = boxes[bi]
            a = self.smooth
            smoothed = tuple(a * o + (1.0 - a) * n for o, n in zip(pbox, new_box))

            old_box = self.tracks[tid]["box"]
            old_vx, old_vy = self.tracks[tid]["vel"]
            inst_vx = ((smoothed[0] + smoothed[2]) - (old_box[0] + old_box[2])) * 0.5
            inst_vy = ((smoothed[1] + smoothed[3]) - (old_box[1] + old_box[3])) * 0.5
            new_vel = (0.5 * old_vx + 0.5 * inst_vx, 0.5 * old_vy + 0.5 * inst_vy)

            self.tracks[tid] = {"box": smoothed, "missed": 0, "vel": new_vel}
            out[tid] = smoothed

        for bi, b in enumerate(boxes):
            if bi not in used_b:
                self.tracks[self.next_id] = {"box": b, "missed": 0, "vel": (0.0, 0.0)}
                out[self.next_id] = b
                self.next_id += 1

        for tid in list(self.tracks):
            if tid not in out:
                self.tracks[tid]["missed"] += 1
                if self.tracks[tid]["missed"] > self.max_missing:
                    del self.tracks[tid]

        return out


def filter_and_track_detections(detections: list[dict], iou_tracker: IouTracker, frame_shape: tuple) -> dict[int, tuple]:
    """Filters ego-vehicle hood boxes and assigns class-agnostic track IDs."""
    H, W = frame_shape[:2]
    boxes = []
    for d in detections:
        x1, y1, x2, y2 = map(float, d["bbox"][:4])
        if not _own_car(x1, y1, x2, y2, W, H):
            boxes.append((x1, y1, x2, y2))
    return iou_tracker.update(boxes)

def _own_car(x1, y1, x2, y2, W, H):
    """Box własnego auta (maska, deska rozdzielcza widoczna w kadrze), a nie pojazd na drodze:
    - cały box w dolnej ćwierci kadru (prawdziwe auto tak blisko sięgałoby wyżej), albo
    - box szeroki i dochodzący do samego dołu kadru."""
    return y1 >= 0.75 * H or (y2 >= 0.93 * H and x2 - x1 >= 0.4 * W)


def team_boxes(result, team, iou_tracker, frame_shape):
    """Konwertuje wynik VehicleDetector na {track_id: box}.

    Obsługiwane formaty:
    - dict z kluczem 'vehicles' i detekcjami zawierającymi 'bbox'
    - lista słowników z kluczem 'bbox'
    - tablica NumPy Nx4 lub NxM, gdzie pierwsze 4 kolumny to x1,y1,x2,y2

    ID nadaje własny IouTracker.
    """
    H, W = frame_shape[:2]
    boxes = []

    # Wariant: słownik zwrócony przez nowszą wersję detektora
    if isinstance(result, dict):
        dets = result.get("vehicles", [])

        for d in dets:
            if not isinstance(d, dict):
                continue

            # Pomijamy boxy, których tracker zespołu nie widział w tej klatce
            track_id = d.get("track_id")
            tracks = getattr(getattr(team, "tracker", None), "tracks", {})
            if track_id is not None and isinstance(tracks, dict):
                track = tracks.get(track_id)
                if track is not None:
                    missed = track.get("missed", 0) if isinstance(track, dict) else 0
                    if missed != 0:
                        continue

            bbox = d.get("bbox")
            if bbox is None or len(bbox) < 4:
                continue

            x1, y1, x2, y2 = map(float, bbox[:4])
            if not _own_car(x1, y1, x2, y2, W, H):
                boxes.append((x1, y1, x2, y2))

    # Wariant: tablica NumPy lub lista detekcji
    else:
        if isinstance(result, np.ndarray):
            arr = result
        else:
            try:
                arr = np.asarray(result)
            except (TypeError, ValueError):
                arr = np.empty((0, 0))

        if arr.size == 0:
            dets = []
        elif arr.ndim == 1:
            dets = [arr]
        elif arr.ndim == 2:
            dets = list(arr)
        else:
            raise ValueError(
                f"Nieobsługiwany kształt wyniku team.process_frame(): {arr.shape}"
            )

        for d in dets:
            if isinstance(d, dict):
                bbox = d.get("bbox")
                if bbox is None or len(bbox) < 4:
                    continue
                x1, y1, x2, y2 = map(float, bbox[:4])

            else:
                d = np.asarray(d).reshape(-1)
                if len(d) < 4:
                    continue

                # Zakładamy format [x1, y1, x2, y2, ...]
                x1, y1, x2, y2 = map(float, d[:4])

            if not _own_car(x1, y1, x2, y2, W, H):
                boxes.append((x1, y1, x2, y2))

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
    ap.add_argument("--fast", action="store_true",
                    help="nie czekaj między klatkami - tak szybko, jak się da"
                         " (domyślnie: tempo nagrania)")
    ap.add_argument("--yolo-every", type=int, default=0, metavar="N",
                    help="detektor aut co N-tą klatkę (światła i tak w każdej)."
                         " Domyślnie 0 = automatycznie: co klatkę, jeśli nadążamy"
                         " za tempem nagrania, a co 2, 3... klatki, jeśli nie")
    ap.add_argument("--max-every", type=int, default=4, metavar="N",
                    help="tryb automatyczny: najrzadziej co N klatek (domyślnie 4)")
    ap.add_argument("--buffer", type=int, default=4, metavar="N",
                    help="ile klatek może czekać w kolejce kamery, zanim zaczniemy je"
                         " gubić (domyślnie 4 = maks. ~130 ms opóźnienia przy 30 FPS)")
    ap.add_argument("--save", metavar="PLIK.mp4", help="zapisz podgląd do pliku")
    ap.add_argument("--no-window", action="store_true", help="bez okna (np. tylko --save)")
    a = ap.parse_args()

    if sys.platform == "win32":
        # Windows domyślnie "tyka" co ~15.6 ms, więc waitKey(1)/sleep potrafią spać
        # kilkanaście ms zamiast 1. timeBeginPeriod(1) = zegar co 1 ms (do końca programu).
        try:
            import ctypes
            ctypes.windll.winmm.timeBeginPeriod(1)
        except Exception:
            pass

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
        grid = tuple(a.grid) if a.grid else (6, 6)
    elif a.yolo:
        from ultralytics import YOLO
        model = YOLO(a.yolo, task="detect")
        grid = tuple(a.grid) if a.grid else (6, 6)
    else:
        grid = tuple(a.grid) if a.grid else (6, 6)
        tracker = select_and_track(frame)

    writer = None
    if a.save:
        h, w = frame.shape[:2]
        writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    det = LightBlinkDetector(fps=fps, grid=grid)
    pipeline = EmergencyPipeline(det, fps=fps)
    paused, show_m, show_grid = False, False, False
    frame_no, yolo_boxes = 0, {}
    # co ile klatek detektor aut: stała (--yolo-every N) albo dobierana na bieżąco
    auto_every = a.yolo_every <= 0
    every, since_det = (1 if auto_every else a.yolo_every), 10 ** 9
    t_rest = 0.0                       # czas klatki BEZ detektora i bez czekania (EMA)
    t_read = 0.0                       # czas dekodowania klatki
    t_yolo = t_light = 0.0
    # ---- symulacja kamery (czas rzeczywisty)
    # Klatka nr k "przychodzi z kamery" w chwili t_clock + k / fps - niezależnie od nas.
    # Jeśli nie nadążamy, kamera nie czeka: stare klatki przepadają (pominięte).
    # --fast: bez zegara, każda klatka tak szybko, jak się da (przetwarzanie offline).
    realtime = not a.fast
    t_clock = time.perf_counter()
    dropped, done_ts, latency = 0, deque(), 0.0
    while ok:
        t_start = time.perf_counter()
        since_det += 1
        run_det = since_det >= every
        if run_det:
            since_det = 0
        t_det_now = 0.0
        vis = frame.copy()

        # ---- skąd biorą się boxy aut: {track_id: box}
        boxes, lost = {}, False
        if team is not None:
            if run_det:
                t0 = time.perf_counter()
                # kopia: detektor zespołu rysuje swoje ramki na klatce, którą dostaje,
                # a te kolorowe ramki zepsułyby analizę kolorów świateł
                _, result, _ = team.process_frame(frame.copy())   # (klatka, stats, detekcje)

                yolo_boxes = team_boxes(result, team, iou_tracker, frame.shape)
                t_det_now = time.perf_counter() - t0
                t_yolo = 0.9 * t_yolo + 0.1 * t_det_now if t_yolo else t_det_now
            boxes = dict(yolo_boxes)
        elif model is not None:
            if run_det:                              # w pozostałych klatkach: ostatnie boxy
                t0 = time.perf_counter()
                r = model.track(frame, persist=True, classes=[2, 3, 5, 7],  # car, moto, bus, truck
                                conf=0.25, verbose=False, device=a.device)[0]
                yolo_boxes = {}
                if r.boxes.id is not None:
                    for b, tid in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.id.int().tolist()):
                        yolo_boxes[tid] = tuple(b)
                t_det_now = time.perf_counter() - t0
                t_yolo = 0.9 * t_yolo + 0.1 * t_det_now if t_yolo else t_det_now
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
        # ---- pasek stanu. FPS = klatki przetworzone w ostatniej sekundzie / czas
        # (średnia z czasów, nie z chwilowych FPS - ta druga zawyża wynik)
        now = time.perf_counter()
        done_ts.append(now)
        while now - done_ts[0] > 1.0:
            done_ts.popleft()
        fps_done = (len(done_ts) - 1) / (done_ts[-1] - done_ts[0]) if len(done_ts) > 1 else 0.0
        # opóźnienie: od chwili, gdy klatka "przyszła z kamery", do gotowego wyniku
        if realtime:
            lat_now = now - (t_clock + frame_no / fps)
            latency = 0.9 * latency + 0.1 * lat_now if latency else lat_now
        total = frame_no + 1
        line1 = (f"FPS {fps_done:.0f}/{fps:.0f} | pominiete {dropped} ({100 * dropped / total:.0f}%)"
                 + (f" | opoznienie {1000 * latency:.0f} ms" if realtime else " | --fast"))
        line2 = (f"detektor {1000 * t_yolo:.0f} ms co {every} kl.{' (auto)' if auto_every else ''}"
                 f" | swiatla {1000 * t_light:.1f} ms")
        for i, txt in enumerate((line2, line1)):
            cv2.putText(vis, txt, (10, vis.shape[0] - 10 - 16 * i),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        if lost:
            cv2.putText(vis, "Auto zgubione - wcisnij r, zeby zaznaczyc ponownie",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        if writer is not None:
            writer.write(vis)

        t_wait0 = time.perf_counter()     # koniec pracy nad klatką (dalej: okno + czekanie)
        key = 255
        if not a.no_window:
            cv2.imshow("light detector", vis)
            if show_m:
                red, blue = det.masks(frame)
                m = np.zeros_like(frame)
                m[red > 0], m[blue > 0] = (0, 0, 255), (255, 0, 0)
                cv2.imshow("maski", m)
            # czekamy do chwili, gdy kamera "da" następną klatkę
            if realtime:
                wait = max(1, int(1000 * (t_clock + (frame_no + 1) / fps - time.perf_counter())))
            else:
                wait = 1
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
        if paused or key == ord("r"):
            # pauza / ręczne zaznaczanie to nie przetwarzanie: przesuwamy zegar tak,
            # żeby następna klatka była "w kamerze" właśnie teraz (bez gubienia klatek)
            t_clock = time.perf_counter() - (frame_no + 1) / fps
        elif realtime and a.no_window:
            # bez okna nie ma waitKey - czekamy na następną klatkę zwykłym sleep
            time.sleep(max(0.0, t_clock + (frame_no + 1) / fps - time.perf_counter()))
        # ---- adaptacja: czy nadążamy za tempem nagrania?
        # Koszt klatki przy detektorze co N klatek ~ t_yolo / N + t_rest.
        # Zwiększamy N, gdy się nie mieścimy w 1/fps; zmniejszamy dopiero, gdy
        # mniejsze N zmieści się z zapasem 15% (histereza - bez skakania 1-2-1-2)
        rest_now = (t_wait0 - t_start) - t_det_now + t_read
        t_rest = 0.9 * t_rest + 0.1 * rest_now if t_rest else rest_now
        if auto_every and run_det and not paused:
            budget = 1.0 / fps
            if t_yolo / every + t_rest > budget and every < a.max_every:
                every += 1
            elif every > 1 and t_yolo / (every - 1) + t_rest < 0.85 * budget:
                every -= 1

        if not paused or key == ord("n"):
            t0 = time.perf_counter()
            if realtime and not paused:
                # która klatka jest TERAZ w kamerze? Kolejka mieści a.buffer klatek:
                # chwilowe spóźnienie (np. klatka z detektorem) odrabiamy na następnych,
                # a gubimy dopiero to, co się w kolejce nie zmieściło
                due = int((time.perf_counter() - t_clock) * fps)
                skip = max(0, due - a.buffer - (frame_no + 1))
                for _ in range(skip):
                    cap.grab()                     # pomijamy bez dekodowania do obrazu
                if skip:
                    dropped += skip
                    frame_no += skip
                    pipeline.hold(skip)            # historia świateł: oś czasu bez dziur
                    if auto_every and every < a.max_every:
                        every += 1                 # gubimy klatki = detektor rzadziej
            ok, frame = cap.read()
            t_read = time.perf_counter() - t0
            frame_no += 1

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
