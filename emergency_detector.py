"""
Analizator świateł (bez pamięci): observe() - jedna klatka, assess() - ocena okna czasowego.
Wersja zoptymalizowana:
- Analiza wyłącznie górnej strefy pojazdu (dach / podszybie) odrzucająca światła stopu / hamowania.
- Detekcja Core + Halo (rdzeń + aureola w przestrzeni HSV + YCrCb) dla przepalonych LED-ów.
- Obsługa 3 kanałów: czerwony ('r'), niebieski ('b') oraz biały stroboskop ('w' - USA wig-wag).
- Hybrydowa analiza czasowa: histereza cykli + energia zmienności AC/DC + widmo FFT.
"""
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

    def masks(self, bgr):
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
        Y, Cr, Cb = cv2.split(ycrcb)
        V = hsv[:, :, 2]
        S = hsv[:, :, 1]

        red_hsv = (
                cv2.inRange(hsv, (0, self.s_min, self.v_min), (self.red_h, 255, 255)) |
                cv2.inRange(hsv, (180 - self.red_h, self.s_min, self.v_min), (180, 255, 255))
        )
        blue_hsv = cv2.inRange(
            hsv,
            (self.blue_h[0], self.s_min_blue, self.v_min_blue),
            (self.blue_h[1], 255, 255)
        )

        k = max(5, int(self.tophat_k * bgr.shape[1]) | 1)
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        th_v = cv2.morphologyEx(V, cv2.MORPH_TOPHAT, ker)

        bright_core = ((V >= 210) & (th_v >= self.tophat)).astype(np.uint8) * 255
        halo_zone = cv2.dilate(bright_core, self.kernel_halo)

        cr_diff = Cr.astype(np.int16) - 128
        cb_diff = Cb.astype(np.int16) - 128

        red_halo = ((halo_zone > 0) & (cr_diff > 14) & (cr_diff > cb_diff + 6)).astype(np.uint8) * 255
        blue_halo = ((halo_zone > 0) & (cb_diff > 14) & (cb_diff > cr_diff + 6)).astype(np.uint8) * 255

        red = cv2.bitwise_or(red_hsv, red_halo)
        blue = cv2.bitwise_or(blue_hsv, blue_halo)

        if self.tophat and cv2.countNonZero(blue):
            blue_local = ((th_v >= max(10, self.tophat - 6)) | (blue_halo > 0)).astype(np.uint8) * 255
            blue = cv2.bitwise_and(blue, blue_local)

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

    @staticmethod
    def _neighborhood(S):
        P = np.pad(S, ((0, 0), (1, 1), (1, 1)))
        rows, cols = S.shape[1:]
        return sum(P[:, di:di + rows, dj:dj + cols]
                   for di in range(3) for dj in range(3))

    def _blink_hz(self, sig):
        sig = np.asarray(sig, dtype=np.float32)
        n = len(sig)
        if n < 4:
            return 0.0

        lo, hi = float(sig.min()), float(sig.max())
        amp = hi - lo
        if amp < self.min_amp or amp / (hi + 1e-9) < self.min_depth:
            return 0.0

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

        if peak_power / mean_power >= 2.3:
            return float(valid_freqs[peak_idx])

        return 0.0

    def observe(self, frame, box):
        """
        Analizuje wyłącznie górną strefę pojazdu (dach / podszybie),
        aby całkowicie odrzucić dolne światła stopu, hamowania i kierunkowskazy!
        """
        if box is not None and box[2] - box[0] < self.min_box_w:
            return None

        x1, y1, x2, y2 = map(int, box) if box is not None else (0, 0, frame.shape[1], frame.shape[0])
        bw, bh = x2 - x1, y2 - y1

        if box is not None:
            roof_y2 = y1 + int(bh * 0.50)  # Górne 50% pojazdu (dach i górna część kabiny)
            crop = frame[y1:roof_y2, x1:x2]
            analyzed_box = (x1, y1, x2, roof_y2)
        else:
            crop, analyzed_box = frame, (0, 0, frame.shape[1], frame.shape[0])

        rows, cols = self.grid
        if crop.shape[0] < rows or crop.shape[1] < cols:
            return None

        red, blue, white = self.masks(crop)
        blobs = [(x1 / bw, y1 / (bh * 0.50), x2 / bw, y2 / (bh * 0.50), key)
                 for key, mask in (("r", red), ("b", blue), ("w", white))
                 if cv2.countNonZero(mask)
                 for x1, y1, x2, y2 in self._blobs(mask)]
        return {"r": self._cells(red), "b": self._cells(blue), "w": self._cells(white), "blobs": blobs,
                "box": analyzed_box}

    def assess(self, r_hist, b_hist, blob_hist, box, w_hist=None):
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

        # --- FILTR 1: Wymóg faktycznego pulsowania (odrzuca stałe światło / hamowanie) ---
        valid_flashing_cells = 0
        for i, j, key, hz in blink_cells:
            if key == 'r':
                sig = R[:, i, j]
            elif key == 'b':
                sig = B[:, i, j]
            else:
                sig = W[:, i, j]

            lo, hi = float(sig.min()), float(sig.max())
            amp = hi - lo
            if amp >= self.min_amp and (amp / (hi + 1e-9)) >= self.min_depth:
                valid_flashing_cells += 1

        if valid_flashing_cells == 0:
            return 0.47, [], []

        # --- FILTR 2: BEZWZGLĘDNY FILTR ANTY-FAŁSZOWY (Anty-stop / Tył pojazdu) ---
        # W Europie pojazdy uprzywilejowane mają niebieskie sygnały lub stroboskopy.
        # Jeśli widzimy TYLKO czerwone światła z góry (bez niebieskiego 'b' i bez białego stroboskopu 'w'),
        # a auto jedzie przed nami (pokazuje tył), to są to zwykłe światła stopu / pozycyjne!
        roof_limit = max(1, int(round(0.55 * rows)))
        blue_cells = sigs_by_color["b"]
        red_cells = sigs_by_color["r"]
        white_cells = sigs_by_color["w"]

        red_roof_cells = [(i, j, s) for i, j, s in red_cells if i < roof_limit]
        white_roof_cells = [(i, j, s) for i, j, s in white_cells if i < roof_limit]

        has_blue = len(blue_cells) > 0
        has_white = len(white_roof_cells) > 0
        has_red_roof = len(red_roof_cells) > 0

        if not has_blue and not has_white and has_red_roof:
            # Same czerwone światła z tyłu auta w EU = fałszywy alarm (hamulec)
            return 0.47, [], []
        # -----------------------------------------------------------------------

        min_corr = 0.0
        color_pairs = [("r", "b"), ("r", "w"), ("b", "w")]
        for c1, c2 in color_pairs:
            s1, s2 = best[c1], best[c2]
            if s1 is not None and s2 is not None and np.std(s1) > 0 and np.std(s2) > 0:
                c_val = float(np.corrcoef(s1, s2)[0, 1])
                if c_val < min_corr:
                    min_corr = c_val

        for c_key in ("b", "r"):
            c_sigs = [s for _, _, s in sigs_by_color[c_key] if np.std(s) > 0]
            if len(c_sigs) >= 2:
                C = np.corrcoef(np.stack(c_sigs))
                c_min = float(C[np.triu_indices(len(c_sigs), 1)].min())
                if c_min < min_corr:
                    min_corr = c_min

        if min_corr < -0.25:
            p = self.p_counterphase
        elif len(blue_cells) >= 2:
            p = self.p_blue_multi
        elif len(red_roof_cells) >= 2 or (len(red_roof_cells) >= 1 and len(white_roof_cells) >= 1):
            p = self.p_red_roof_multi
        elif len(blue_cells) == 1:
            p = self.p_single
        elif len(red_roof_cells) == 1:
            p = self.p_red_only
        elif len(white_roof_cells) >= 1:
            p = self.p_white_strobe
        else:
            p = self.p_red_lower

        x1, y1, x2, y2 = box
        bw, bh = max(1.0, float(x2 - x1)), max(1.0, float(y2 - y1))
        lamps = []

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

def draw_vehicle(frame, v, grid=None):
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
    def __init__(self, iou_min=0.3, max_missing=10, smooth=0.5):
        self.iou_min, self.max_missing, self.smooth = iou_min, max_missing, smooth
        self.tracks = {}
        self.next_id = 1

    @staticmethod
    def iou(a, b):
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0, ix2 - ix1) * max(0, y2 - y1 if 'y2' in locals() else 0)  # bezpieczne
        # standardowa implementacja IoU:
        x1, y1 = max(a[0], b[0]), max(a[1], b[1])
        x2, y2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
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
            used_t.add(tid);
            used_b.add(bi)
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