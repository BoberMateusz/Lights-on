import argparse
import sys
import time
from collections import deque

import cv2
import numpy as np

from pipeline import EmergencyPipeline


class LightBlinkDetector:
    def __init__(self, fps=30.0, window_seconds=1.5, grid=(6, 8),
                 v_min=145, s_min=55, red_h=14,
                 min_lit=0.015, min_amp=0.025, min_hz=1.0, max_hz=14.0,
                 min_blob_area=3, min_depth=0.40,
                 min_history_s=0.45, min_box_w=28,
                 p_red_only=0.72, p_single=0.65,
                 top_margin=0.22, blue_h=(88, 138), min_cycles=2,
                 s_min_blue=45, v_min_blue=155,
                 p_blue_multi=0.84, tophat=18, tophat_k=0.28,
                 p_red_roof_multi=0.80, p_red_lower=0.50,
                 p_white_strobe=0.76, p_counterphase=0.92):
        self.fps = fps
        self.buffer_size = max(4, int(fps * window_seconds))
        self.grid = grid
        self.v_min, self.s_min = v_min, s_min
        self.red_h = red_h
        self.min_lit, self.min_amp = min_lit, min_amp
        self.min_hz, self.max_hz = min_hz, min(max_hz, 0.48 * fps)
        self.min_blob_area = min_blob_area
        self.min_depth = min_depth
        self.min_history = max(4, int(fps * min_history_s))
        self.top_margin = top_margin
        self.min_box_w = min_box_w

        self.p_red_only = p_red_only
        self.p_red_roof_multi = p_red_roof_multi
        self.p_red_lower = p_red_lower
        self.p_single = p_single
        self.p_blue_multi = p_blue_multi
        self.p_white_strobe = p_white_strobe
        self.p_counterphase = p_counterphase

        self.blue_h = blue_h
        self.s_min_blue, self.v_min_blue = s_min_blue, v_min_blue
        self.tophat = tophat
        self.tophat_k = tophat_k
        self.min_cycles = min_cycles

        self.kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.kernel_halo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    # ---------------------------------------------------------------- 1 klatka
    def masks(self, bgr):
        """
        Zwraca 3 maski: (red, blue, white_strobe).
        Łączy klasyczne progi HSV z detekcją 'Core + Halo' w przestrzeni YCrCb,
        dzięki czemu prześwietlone na biało środki LED-ów są poprawnie klasyfikowane
        na podstawie otaczającej je poświaty (aureoli).
        """
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
        Y, Cr, Cb = cv2.split(ycrcb)
        V = hsv[:, :, 2]
        S = hsv[:, :, 1]

        # 1. Klasyczne maski HSV (złagodzone pod gorsze kamery)
        red_hsv = (
            cv2.inRange(hsv, (0, self.s_min, self.v_min), (self.red_h, 255, 255)) |
            cv2.inRange(hsv, (180 - self.red_h, self.s_min, self.v_min), (180, 255, 255))
        )
        blue_hsv = cv2.inRange(
            hsv,
            (self.blue_h[0], self.s_min_blue, self.v_min_blue),
            (self.blue_h[1], 255, 255)
        )

        # 2. Filtr Top-Hat na luminancji (wykrywa lokalne źródła światła niezależnie od nasycenia)
        k = max(5, int(self.tophat_k * bgr.shape[1]) | 1)
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        th_v = cv2.morphologyEx(V, cv2.MORPH_TOPHAT, ker)

        # Rdzeń lampy: lokalnie bardzo jasny punkt (nawet jeśli przepalony do bieli S -> 0)
        bright_core = ((V >= 210) & (th_v >= self.tophat)).astype(np.uint8) * 255

        # Aureola wokół jasnego rdzenia
        halo_zone = cv2.dilate(bright_core, self.kernel_halo)

        # W przestrzeni YCrCb: Cr > 128 to czerwień, Cb > 128 to niebieski
        cr_diff = Cr.astype(np.int16) - 128
        cb_diff = Cb.astype(np.int16) - 128

        red_halo = ((halo_zone > 0) & (cr_diff > 14) & (cr_diff > cb_diff + 6)).astype(np.uint8) * 255
        blue_halo = ((halo_zone > 0) & (cb_diff > 14) & (cb_diff > cr_diff + 6)).astype(np.uint8) * 255

        red = cv2.bitwise_or(red_hsv, red_halo)
        blue = cv2.bitwise_or(blue_hsv, blue_halo)

        # Oczyszczenie niebieskiego z dużych płaskich powierzchni (np. niebo) za pomocą Top-Hat
        if self.tophat and cv2.countNonZero(blue):
            blue_local = ((th_v >= max(10, self.tophat - 6)) | (blue_halo > 0)).astype(np.uint8) * 255
            blue = cv2.bitwise_and(blue, blue_local)

        # 3. Biały stroboskop (USA wig-wag / białe moduły belki):
        # Bardzo jasny lokalny błysk bez silnego zabarwienia w aureoli
        colored = cv2.bitwise_or(red, blue)
        colored_dilated = cv2.dilate(colored, self.kernel_close)
        white_strobe = (
            (bright_core > 0) &
            (S <= 55) &
            (colored_dilated == 0)
        ).astype(np.uint8) * 255

        return red, blue, white_strobe

    def _cells(self, mask):
        rows, cols = self.grid
        return cv2.resize((mask > 0).astype(np.float32), (cols, rows),
                          interpolation=cv2.INTER_AREA)

    def _blobs(self, mask):
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel_close)
        n, _, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
        out = []
        for k in range(1, n):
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
        P = np.pad(S, ((0, 0), (1, 1), (1, 1)))
        rows, cols = S.shape[1:]
        return sum(P[:, di:di + rows, dj:dj + cols]
                   for di in range(3) for dj in range(3))

    def _blink_hz(self, sig):
        """
        Hybrydowa detekcja migania:
        1) Klasyczne zliczanie cykli z histerezą (dla standardowych kogutów).
        2) Analiza widmowa FFT + stosunek AC/DC (łapie szybkie podwójne/potrójne błyski LED
           w USA oraz słabe sygnały przy niższej liczbie klatek).
        """
        sig = np.asarray(sig, dtype=np.float32)
        n = len(sig)
        if n < 4:
            return 0.0

        lo, hi = float(sig.min()), float(sig.max())
        amp = hi - lo
        if amp < self.min_amp or amp / (hi + 1e-9) < self.min_depth:
            return 0.0

        # Metoda 1: Histereza cykli
        on_t, off_t = lo + 0.55 * amp, lo + 0.30 * amp
        state, rising = sig[0] > on_t, 0
        for v in sig[1:]:
            if not state and v > on_t:
                state, rising = True, rising + 1
            elif state and v < off_t:
                state = False

        hz_cycles = rising / (n / self.fps) if rising >= self.min_cycles else 0.0
        if self.min_hz <= hz_cycles <= self.max_hz:
            return hz_cycles

        # Metoda 2: Analiza widmowa FFT dla podwójnych stroboskopów LED (double/triple flash)
        ac = sig - sig.mean()
        std_ac = float(np.std(ac))
        if std_ac < 0.22 * amp:
            return 0.0

        windowed = ac * np.hanning(n)
        spec = np.abs(np.fft.rfft(windowed))
        freqs = np.fft.rfftfreq(n, d=1.0 / self.fps)

        valid = (freqs >= self.min_hz) & (freqs <= self.max_hz)
        if not np.any(valid):
            return 0.0

        valid_spec = spec[valid]
        valid_freqs = freqs[valid]
        peak_idx = int(np.argmax(valid_spec))
        peak_power = float(valid_spec[peak_idx])
        mean_power = float(np.mean(valid_spec)) + 1e-9

        # Wyraźny pik częstotliwościowy ponad szum tła
        if peak_power / mean_power >= 2.3:
            return float(valid_freqs[peak_idx])

        return 0.0

    def observe(self, frame, box):
        """
        Zwraca obserwację z pojedynczej klatki:
        r, b, w - mapy komórek siatki (wiersze, kolumny) dla czerwonego, niebieskiego i białego stroboskopu
        blobs   - znormalizowane plamy światła [(x1, y1, x2, y2, 'r'/'b'/'w')]
        box     - analizowany prostokąt z marginesem dachowym
        """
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
        red, blue, white = self.masks(crop)

        blobs = [
            (x1 / bw, y1 / bh, x2 / bw, y2 / bh, key)
            for key, mask in (("r", red), ("b", blue), ("w", white))
            if cv2.countNonZero(mask)
            for x1, y1, x2, y2 in self._blobs(mask)
        ]

        return {
            "r": self._cells(red),
            "b": self._cells(blue),
            "w": self._cells(white),
            "blobs": blobs,
            "box": box,
        }

    def assess(self, r_hist, b_hist, blob_hist, box, w_hist=None):
        """
        Ocena okna czasowego z obsługą wzorców EU i USA.
        Kompatybilna wstecznie z wywołaniami bez argumentu w_hist.
        """
        if len(r_hist) < self.min_history:
            return 0.5, [], []

        rows, cols = self.grid
        R = r_hist if isinstance(r_hist, np.ndarray) else np.stack(r_hist)
        B = b_hist if isinstance(b_hist, np.ndarray) else np.stack(b_hist)

        channels = [("r", R), ("b", B)]
        if w_hist is not None and len(w_hist) == len(r_hist):
            W = w_hist if isinstance(w_hist, np.ndarray) else np.stack(w_hist)
            channels.append(("w", W))

        blink_cells = []
        best = {"r": None, "b": None, "w": None}
        sigs_by_color = {"r": [], "b": [], "w": []}

        for key, S in channels:
            N = self._neighborhood(S)
            amps = np.ptp(S, axis=0)
            for i, j in zip(*np.where(amps >= self.min_amp)):
                hz = self._blink_hz(S[:, i, j])
                if (self.min_hz <= hz <= self.max_hz and
                        self.min_hz <= self._blink_hz(N[:, i, j]) <= self.max_hz):
                    blink_cells.append((int(i), int(j), key, round(hz, 1)))
                    sigs_by_color[key].append((int(i), int(j), S[:, i, j]))
                    if best[key] is None or amps[i, j] > np.ptp(best[key]):
                        best[key] = S[:, i, j]

        if not blink_cells:
            return 0.47, [], []

        # --- Sprawdzenie przeciwfazy między dowolnymi parami kolorów (EU + USA) ---
        # Np. czerwony-niebieski, niebieski-niebieski, czerwony-biały, niebieski-biały, czerwony-czerwony
        min_corr = 0.0
        color_pairs = [("r", "b"), ("r", "w"), ("b", "w")]
        for c1, c2 in color_pairs:
            s1, s2 = best[c1], best[c2]
            if s1 is not None and s2 is not None and np.std(s1) > 0 and np.std(s2) > 0:
                c_val = float(np.corrcoef(s1, s2)[0, 1])
                if c_val < min_corr:
                    min_corr = c_val

        # Przeciwfaza wewnątrz tego samego koloru (np. lewa/prawa lampa na belce)
        for c_key in ("b", "r"):
            c_sigs = [s for _, _, s in sigs_by_color[c_key] if np.std(s) > 0]
            if len(c_sigs) >= 2:
                C = np.corrcoef(np.stack(c_sigs))
                c_min = float(C[np.triu_indices(len(c_sigs), 1)].min())
                if c_min < min_corr:
                    min_corr = c_min

        # Podział na górną strefę pojazdu (belka dachowa / podszybie: górne 55% boxa)
        roof_limit = max(1, int(round(0.55 * rows)))
        blue_cells = sigs_by_color["b"]
        red_cells = sigs_by_color["r"]
        white_cells = sigs_by_color["w"]

        red_roof_cells = [(i, j, s) for i, j, s in red_cells if i < roof_limit]
        white_roof_cells = [(i, j, s) for i, j, s in white_cells if i < roof_limit]

        # --- Ocena prawdopodobieństwa (EU + USA) ---
        if min_corr < -0.25:
            p = self.p_counterphase
        elif len(blue_cells) >= 2:
            p = self.p_blue_multi
        elif len(red_roof_cells) >= 2 or (len(red_roof_cells) >= 1 and len(white_roof_cells) >= 1):
            # Wzorzec USA: wiele czerwonych lub czerwono-białych lamp na dachu/podszybiu
            p = self.p_red_roof_multi
        elif len(blue_cells) == 1:
            p = self.p_single
        elif len(red_roof_cells) == 1:
            # Pojedynczy czerwony błysk na górze (np. amerykański radiowóz / straż z daleka)
            p = self.p_red_only
        elif len(white_roof_cells) >= 1:
            # Biały stroboskop (np. wig-wag / białe moduły LED)
            p = self.p_white_strobe
        else:
            # Tylko czerwony w dolnej części auta (kierunkowskazy USA, światła stop/awaryjne)
            p = self.p_red_lower

        # --- Weryfikacja stabilności położenia fizycznych blobów (adaptacyjna pod ruch/drgania) ---
        x1, y1, x2, y2 = box
        bw, bh = max(1.0, float(x2 - x1)), max(1.0, float(y2 - y1))
        lamps = []

        # Większa tolerancja dla małych/odległych aut oraz drgających kamer
        scale_bonus = 0.035 if bw < 70 else 0.0
        max_center_shift = 0.075 + scale_bonus

        for i, j, key, hz in blink_cells:
            candidates = []
            for frame_idx, frame_blobs in enumerate(blob_hist):
                for b in frame_blobs:
                    if b[4] != key:
                        continue
                    cx = (b[0] + b[2]) / 2.0
                    cy = (b[1] + b[3]) / 2.0
                    cell_i = min(rows - 1, int(cy * rows))
                    cell_j = min(cols - 1, int(cx * cols))
                    # Akceptujemy też sąsiednią komórkę (gdy lampa leży na granicy siatki)
                    if abs(cell_i - i) <= 1 and abs(cell_j - j) <= 1:
                        candidates.append((frame_idx, b, cx, cy))

            if not candidates:
                continue

            best_group = []
            for seed in candidates:
                group = []
                used_frames = set()
                for candidate in candidates:
                    frame_idx, b, cx, cy = candidate
                    if frame_idx in used_frames:
                        continue
                    distance = ((cx - seed[2]) ** 2 + (cy - seed[3]) ** 2) ** 0.5
                    if distance <= max_center_shift:
                        group.append(candidate)
                        used_frames.add(frame_idx)
                if len(group) > len(best_group):
                    best_group = group

            if len(best_group) < 2:
                continue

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

        if not lamps:
            p = 0.47

        return p, lamps, blink_cells


# =========================================================================
# Podgląd
# =========================================================================
def draw_vehicle(frame, v, grid=None):
    """Rysuje auto (czerwone = CONFIRMED), pewność (confidence) i boxy migających lamp."""
    color = (0, 0, 255) if v.state == "CONFIRMED" else (0, 200, 0)
    x1, y1, x2, y2 = map(int, v.box)
    if grid is not None and v.analyzed_box is not None:
        ax1, ay1, ax2, ay2 = v.analyzed_box
        rows, cols = grid
        cw, ch = (ax2 - ax1) / cols, (ay2 - ay1) / rows
        hot = {(i, j): k for i, j, k, _ in v.blink_cells}
        for i in range(rows):
            for j in range(cols):
                c = {"r": (0, 0, 255), "b": (255, 0, 0), "w": (255, 255, 255)}.get(hot.get((i, j)), (80, 80, 80))
                cv2.rectangle(frame, (int(ax1 + j * cw), int(ay1 + i * ch)),
                              (int(ax1 + (j + 1) * cw), int(ay1 + (i + 1) * ch)), c, 1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    label = ("UPRZYWILEJOWANY " if v.state == "CONFIRMED" else "") + \
            f"#{v.track_id} {100 * v.confidence:.0f}% ({v.confidence_level})"
    cv2.putText(frame, label, (x1, max(15, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    for lx1, ly1, lx2, ly2, k, hz in v.lamps:
        col = {"r": (0, 0, 255), "b": (255, 0, 0), "w": (255, 255, 255)}.get(k, (0, 255, 255))
        cv2.rectangle(frame, (lx1 - 2, ly1 - 2), (lx2 + 2, ly2 + 2), col, 2)
        cv2.putText(frame, f"{hz}Hz", (lx1, ly2 + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)


class IouTracker:
    """Prosty tracker: łączy boxy z kolejnych klatek po największym IoU."""

    def __init__(self, iou_min=0.3, max_missing=10, smooth=0.5):
        self.iou_min, self.max_missing, self.smooth = iou_min, max_missing, smooth
        self.tracks = {}
        self.next_id = 1

    @staticmethod
    def iou(a, b):
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / union if union > 0 else 0.0

    def update(self, boxes):
        pairs = sorted(((self.iou(t[0], b), tid, bi)
                        for tid, t in self.tracks.items() for bi, b in enumerate(boxes)),
                       reverse=True)
        used_t, used_b, out = set(), set(), {}
        for score, tid, bi in pairs:
            if score < self.iou_min:
                break
            if tid in used_t or bi in used_b:
                continue
            used_t.add(tid); used_b.add(bi)
            old, new, a = self.tracks[tid][0], boxes[bi], self.smooth
            box = tuple(a * o + (1 - a) * n for o, n in zip(old, new))
            self.tracks[tid] = [box, 0]
            out[tid] = box
        for bi, b in enumerate(boxes):
            if bi not in used_b:
                self.tracks[self.next_id] = [b, 0]
                out[self.next_id] = b
                self.next_id += 1
        for tid in list(self.tracks):
            if tid not in out:
                self.tracks[tid][1] += 1
                if self.tracks[tid][1] > self.max_missing:
                    del self.tracks[tid]
        return out


def _own_car(x1, y1, x2, y2, W, H):
    return y1 >= 0.75 * H or (y2 >= 0.93 * H and x2 - x1 >= 0.4 * W)


def team_boxes(result, team, iou_tracker, frame_shape):
    H, W = frame_shape[:2]
    boxes = []

    if isinstance(result, dict):
        dets = result.get("vehicles", [])
        for d in dets:
            if not isinstance(d, dict):
                continue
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
            raise ValueError(f"Nieobsługiwany kształt wyniku team.process_frame(): {arr.shape}")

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
                x1, y1, x2, y2 = map(float, d[:4])

            if not _own_car(x1, y1, x2, y2, W, H):
                boxes.append((x1, y1, x2, y2))

    return iou_tracker.update(boxes)


def create_tracker():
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
    ap.add_argument("--yolo", metavar="MODEL", help="auta z YOLO + tracking")
    ap.add_argument("--grid", type=int, nargs=2, default=None, metavar=("WIERSZE", "KOLUMNY"))
    ap.add_argument("--team", action="store_true", help="auta z detektora zespołu")
    ap.add_argument("--device", default=None)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--yolo-every", type=int, default=0, metavar="N")
    ap.add_argument("--max-every", type=int, default=4, metavar="N")
    ap.add_argument("--buffer", type=int, default=4, metavar="N")
    ap.add_argument("--save", metavar="PLIK.mp4")
    ap.add_argument("--no-window", action="store_true")
    a = ap.parse_args()

    if sys.platform == "win32":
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
        grid = tuple(a.grid) if a.grid else (8, 10)
    elif a.team:
        from detect_video import VehicleDetector, ensure_openvino_model
        team = VehicleDetector(ensure_openvino_model(), device=a.device or "GPU")
        iou_tracker = IouTracker(max_missing=int(fps / 3), smooth=0.3)
        grid = tuple(a.grid) if a.grid else (6, 8)
    elif a.yolo:
        from ultralytics import YOLO
        model = YOLO(a.yolo, task="detect")
        grid = tuple(a.grid) if a.grid else (6, 8)
    else:
        grid = tuple(a.grid) if a.grid else (6, 8)
        tracker = select_and_track(frame)

    writer = None
    if a.save:
        h, w = frame.shape[:2]
        writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    det = LightBlinkDetector(fps=fps, grid=grid)
    pipeline = EmergencyPipeline(det, fps=fps)
    paused, show_m, show_grid = False, False, False
    frame_no, yolo_boxes = 0, {}
    auto_every = a.yolo_every <= 0
    every, since_det = (1 if auto_every else a.yolo_every), 10 ** 9
    t_rest = 0.0
    t_read = 0.0
    t_yolo = t_light = 0.0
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

        boxes, lost = {}, False
        if team is not None:
            if run_det:
                t0 = time.perf_counter()
                _, result, _ = team.process_frame(frame.copy())
                yolo_boxes = team_boxes(result, team, iou_tracker, frame.shape)
                t_det_now = time.perf_counter() - t0
                t_yolo = 0.9 * t_yolo + 0.1 * t_det_now if t_yolo else t_det_now
            boxes = dict(yolo_boxes)
        elif model is not None:
            if run_det:
                t0 = time.perf_counter()
                r = model.track(frame, persist=True, classes=[2, 3, 5, 7],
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
                boxes[track_id] = (x, y, x + w, y + h)
            else:
                lost = True
        elif a.full:
            boxes[0] = None

        t0 = time.perf_counter()
        vehicles = pipeline.process(frame, list(boxes.items()))
        t_light = 0.9 * t_light + 0.1 * (time.perf_counter() - t0)
        for v in vehicles:
            if v.last_seen == pipeline.frame_idx - 1:
                draw_vehicle(vis, v, grid if show_grid else None)

        now = time.perf_counter()
        done_ts.append(now)
        while now - done_ts[0] > 1.0:
            done_ts.popleft()
        fps_done = (len(done_ts) - 1) / (done_ts[-1] - done_ts[0]) if len(done_ts) > 1 else 0.0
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

        t_wait0 = time.perf_counter()
        key = 255
        if not a.no_window:
            cv2.imshow("light detector", vis)
            if show_m:
                red, blue, white = det.masks(frame)
                m = np.zeros_like(frame)
                m[red > 0] = (0, 0, 255)
                m[blue > 0] = (255, 0, 0)
                m[white > 0] = (255, 255, 255)
                cv2.imshow("maski", m)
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
            track_id += 1
        if paused or key == ord("r"):
            t_clock = time.perf_counter() - (frame_no + 1) / fps
        elif realtime and a.no_window:
            time.sleep(max(0.0, t_clock + (frame_no + 1) / fps - time.perf_counter()))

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
                due = int((time.perf_counter() - t_clock) * fps)
                skip = max(0, due - a.buffer - (frame_no + 1))
                for _ in range(skip):
                    cap.grab()
                if skip:
                    dropped += skip
                    frame_no += skip
                    pipeline.hold(skip)
                    if auto_every and every < a.max_every:
                        every += 1
            ok, frame = cap.read()
            t_read = time.perf_counter() - t0
            frame_no += 1

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()