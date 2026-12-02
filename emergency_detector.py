"""
Light analyzer (stateless): observe() = one frame, assess() = evaluation of the time window.
Vehicle state and the final decision live in pipeline.py (Vehicle, EmergencyPipeline).
"""
import argparse
import sys
import time
from collections import deque

import cv2
import numpy as np

from pipeline import EmergencyPipeline


class LightBlinkDetector:
    def __init__(self, fps=30.0, window_seconds=1.5, grid=(4, 6),
                 v_min=145, s_min=55, red_h=14,
                 min_amp=0.04, min_hz=2.0, max_hz=12.0,
                 min_blob_area=3, min_depth=0.55,
                 min_history_s=0.40, min_box_w=14,
                 p_red_only=0.58, p_single=0.65,
                 top_margin=0.06, blue_h=(88, 138), min_cycles=3,
                 s_min_blue=45, v_min_blue=155,
                 p_blue_multi=0.84, tophat=18, tophat_k=0.28,
                 p_red_roof_multi=0.62, p_red_lower=0.50,
                 p_white_strobe=0.76, p_counterphase=0.92,
                 p_blue_small=0.78, p_no_blink=0.40,
                 roof_ratio=0.38, upscale_min_w=96, small_box_w=70,
                 min_duty=0.10, max_duty=0.90, spectral_share=0.5,
                 counterphase_corr=-0.35, min_lamp_obs=3, core_v_min=240):
        self.fps = fps
        self.buffer_size = max(4, int(fps * window_seconds))
        self.grid = grid
        self.v_min, self.s_min = v_min, s_min
        self.red_h = red_h
        self.min_amp = min_amp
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
        self.p_blue_small = p_blue_small
        self.p_no_blink = p_no_blink

        self.blue_h = blue_h
        self.s_min_blue, self.v_min_blue = s_min_blue, v_min_blue
        self.tophat = tophat
        self.tophat_k = tophat_k
        self.min_cycles = min_cycles

        self.roof_ratio = roof_ratio
        self.upscale_min_w = upscale_min_w
        self.small_box_w = small_box_w
        self.min_duty, self.max_duty = min_duty, max_duty
        self.spectral_share = spectral_share
        self.counterphase_corr = counterphase_corr
        self.min_lamp_obs = min_lamp_obs
        self.core_v_min = core_v_min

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

        bright_core = ((V >= 200) & (th_v >= self.tophat)).astype(np.uint8) * 255
        halo_zone = cv2.dilate(bright_core, self.kernel_halo)

        cr_diff = Cr.astype(np.int16) - 128
        cb_diff = Cb.astype(np.int16) - 128

        red_halo = ((halo_zone > 0) & (cr_diff > 12) & (cr_diff > cb_diff + 4)).astype(np.uint8) * 255
        blue_halo = ((halo_zone > 0) & (cb_diff > 12) & (cb_diff > cr_diff + 4)).astype(np.uint8) * 255

        red = cv2.bitwise_or(red_hsv, red_halo)
        blue = cv2.bitwise_or(blue_hsv, blue_halo)

        colored = cv2.bitwise_or(red, blue)
        colored_dilated = cv2.dilate(colored, self.kernel_close)
        white_strobe = (
            (bright_core > 0) &
            (S <= 60) &
            (colored_dilated == 0)
        ).astype(np.uint8) * 255

        return red, blue, white_strobe

    def _cells(self, mask):
        rows, cols = self.grid
        return cv2.resize((mask > 0).astype(np.float32), (cols, rows),
                          interpolation=cv2.INTER_AREA)

    def _blobs(self, mask, min_area, v_chan):
        """Light blobs of a mask: (x1, y1, x2, y2, core) where core = peak brightness (V)
        inside the blob. A real LED lamp has a blown-out core (V ~ 255); reflections of
        the flashes on car bodies and windows are dimmer."""
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel_close)
        n, _, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
        out = []
        for k in range(1, n):
            x, y, w, h, area = stats[k]
            if area >= min_area:
                core = float(v_chan[y:y + h, x:x + w].max())
                out.append((int(x), int(y), int(x + w), int(y + h), core))
        return out

    @staticmethod
    def _neighborhood(S):
        P = np.pad(S, ((0, 0), (1, 1), (1, 1)))
        rows, cols = S.shape[1:]
        return sum(P[:, di:di + rows, dj:dj + cols]
                   for di in range(3) for dj in range(3))

    def _blink_hz(self, sig):
        """Returns the blink frequency, or 0.0 if the signal is not a real periodic blink."""
        sig = np.asarray(sig, dtype=np.float32)
        n = len(sig)
        if n < 4:
            return 0.0

        lo, hi = float(sig.min()), float(sig.max())
        amp = hi - lo
        if amp < self.min_amp or amp / (hi + 1e-9) < self.min_depth:
            return 0.0

        # A real strobe is ON only part of the time. Always-on (brake light) or
        # almost-always-off (noise spikes) signals are rejected here.
        duty = float(np.mean(sig > lo + 0.5 * amp))
        if not (self.min_duty <= duty <= self.max_duty):
            return 0.0

        # 1) Edge counting with hysteresis; frequency from the median period.
        on_t, off_t = lo + 0.50 * amp, lo + 0.25 * amp
        state = sig[0] > on_t
        edges = []
        for i in range(1, n):
            v = sig[i]
            if not state and v > on_t:
                state = True
                edges.append(i)
            elif state and v < off_t:
                state = False
        if len(edges) >= self.min_cycles:
            periods = np.diff(edges) / self.fps
            hz = 1.0 / float(np.median(periods))
            if self.min_hz <= hz <= self.max_hz:
                return hz

        # 2) Strict spectral fallback (for double-flash patterns): the dominant peak
        #    must hold most of the in-band power, otherwise white noise passes.
        ac = sig - sig.mean()
        spec = np.abs(np.fft.rfft(ac * np.hanning(n))) ** 2
        freqs = np.fft.rfftfreq(n, d=1.0 / self.fps)
        valid = (freqs >= self.min_hz) & (freqs <= self.max_hz)
        if valid.sum() < 3:
            return 0.0
        vs, vf = spec[valid], freqs[valid]
        k = int(np.argmax(vs))
        share = float(vs[max(0, k - 1):k + 2].sum() / (vs.sum() + 1e-9))
        if share >= self.spectral_share and vs[k] > 0.5 * spec[1:].max():
            return float(vf[k])
        return 0.0

    def observe(self, frame, box):
        """Analyzes only the roof zone of the vehicle; upscales small (distant) vehicles."""
        H, W = frame.shape[:2]
        scale = 1.0
        if box is None:
            crop, analyzed_box = frame, (0, 0, W, H)
        else:
            x1, y1, x2, y2 = map(int, box)
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
            bw, bh = x2 - x1, y2 - y1
            if bw < self.min_box_w or bh < 4:
                return None
            # Scan from slightly above the box (YOLO often cuts off a roof light bar)
            # down to roof_ratio of the box height.
            y_top = max(0, y1 - int(self.top_margin * bh))
            scan_y2 = y1 + max(2, int(bh * self.roof_ratio))
            crop = frame[y_top:scan_y2, x1:x2]
            analyzed_box = (x1, y_top, x2, scan_y2)
            scale = 1.0
            if bw < self.upscale_min_w:
                scale = self.upscale_min_w / float(bw)
                crop = cv2.resize(crop, None, fx=scale, fy=scale,
                                  interpolation=cv2.INTER_CUBIC)

        rows, cols = self.grid
        if crop.shape[0] < rows or crop.shape[1] < cols:
            return None

        red, blue, white = self.masks(crop)
        ch, cw = crop.shape[:2]
        min_area = max(self.min_blob_area, int(self.min_blob_area * scale * scale))
        v_chan = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[:, :, 2]
        blobs = [(bx1 / cw, by1 / ch, bx2 / cw, by2 / ch, key, core)
                 for key, mask in (("r", red), ("b", blue), ("w", white))
                 if cv2.countNonZero(mask)
                 for bx1, by1, bx2, by2, core in self._blobs(mask, min_area, v_chan)]
        return {"r": self._cells(red), "b": self._cells(blue), "w": self._cells(white),
                "blobs": blobs, "box": analyzed_box}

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
            return self.p_no_blink, [], []

        n_blue = len(sigs_by_color["b"])
        n_red = len(sigs_by_color["r"])
        n_white = len(sigs_by_color["w"])

        # Counter-phase only between DIFFERENT colors (red vs blue, ...).
        min_corr = 0.0
        for c1, c2 in (("r", "b"), ("r", "w"), ("b", "w")):
            s1, s2 = best[c1], best[c2]
            if s1 is not None and s2 is not None and np.std(s1) > 0 and np.std(s2) > 0:
                min_corr = min(min_corr, float(np.corrcoef(s1, s2)[0, 1]))

        x1, y1, x2, y2 = box
        bw, bh = max(1.0, float(x2 - x1)), max(1.0, float(y2 - y1))
        small = bw < self.small_box_w

        if min_corr < self.counterphase_corr:
            p = self.p_counterphase
        elif n_blue >= 2 or n_white >= 2:
            p = self.p_blue_multi
        elif n_blue == 1 or n_white >= 1:
            # A distant vehicle only has room for a single lamp cell.
            p = self.p_blue_small if small else self.p_white_strobe
        elif n_red >= 2:
            p = self.p_red_roof_multi    # red only: tail/brake lights look like this
        elif n_red == 1:
            p = self.p_red_only
        else:
            p = self.p_red_lower

        lamps = []
        scale_bonus = 0.035 if bw < 70 else 0.0
        max_center_shift = 0.08 + scale_bonus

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

            if len(best_group) < self.min_lamp_obs:
                continue

            selected = [item[1] for item in best_group]
            # Reflections / glow on neighbouring cars have no blown-out core: not a lamp.
            if float(np.median([b[5] for b in selected])) < self.core_v_min:
                continue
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
            p = self.p_no_blink

        return p, lamps, blink_cells




def analyzer_from_config(cfg, fps, grid):
    """Builds the LightBlinkDetector with ALL thresholds taken from config.py."""
    return LightBlinkDetector(
        fps=fps, window_seconds=cfg.WINDOW_SECONDS, grid=tuple(grid),
        top_margin=cfg.TOP_MARGIN, min_box_w=cfg.MIN_BOX_WIDTH_PX,
        s_min=cfg.RED_HSV_LO1[1], v_min=cfg.RED_HSV_LO1[2], red_h=cfg.RED_HSV_HI1[0],
        blue_h=cfg.BLUE_H_RANGE, s_min_blue=cfg.BLUE_S_MIN, v_min_blue=cfg.BLUE_V_MIN,
        tophat=cfg.TOPHAT_THRESHOLD, tophat_k=cfg.TOPHAT_KERNEL_RATIO,
        min_amp=cfg.MIN_AMPLITUDE, min_depth=cfg.MIN_DEPTH,
        min_hz=cfg.MIN_HZ, max_hz=cfg.MAX_HZ, min_cycles=cfg.MIN_CYCLES,
        min_duty=cfg.MIN_DUTY, max_duty=cfg.MAX_DUTY,
        spectral_share=cfg.SPECTRAL_SHARE, counterphase_corr=cfg.COUNTERPHASE_CORR,
        min_lamp_obs=cfg.MIN_LAMP_OBS, roof_ratio=cfg.ROOF_HEIGHT_RATIO,
        upscale_min_w=cfg.UPSCALE_MIN_W, small_box_w=cfg.SMALL_BOX_W,
        p_blue_small=cfg.P_BLUE_SMALL, p_no_blink=cfg.P_NO_BLINK,
        p_red_only=cfg.P_RED_ONLY, p_red_roof_multi=cfg.P_RED_ROOF_MULTI,
        p_red_lower=cfg.P_RED_LOWER, p_single=cfg.P_SINGLE_BLUE,
        p_blue_multi=cfg.P_BLUE_MULTI, p_white_strobe=cfg.P_WHITE_STROBE,
        p_counterphase=cfg.P_COUNTERPHASE, core_v_min=cfg.CORE_V_MIN,
    )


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
    label = ("EMERGENCY " if v.state == "CONFIRMED" else "") + \
            f"#{v.track_id} {100 * v.confidence:.0f}% ({v.confidence_level})"
    cv2.putText(frame, label, (x1, max(15, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    for lx1, ly1, lx2, ly2, k, hz in v.lamps:
        col = (0, 0, 255) if k == "r" else (255, 0, 0)
        cv2.rectangle(frame, (lx1 - 2, ly1 - 2), (lx2 + 2, ly2 + 2), col, 2)
        cv2.putText(frame, f"{hz}Hz", (lx1, ly2 + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)

    if v.state == "CONFIRMED" and v.lamps:
        mx1 = min(l[0] for l in v.lamps)
        my1 = min(l[1] for l in v.lamps)
        mx2 = max(l[2] for l in v.lamps)
        my2 = max(l[3] for l in v.lamps)
        cv2.rectangle(frame, (mx1 - 4, my1 - 4), (mx2 + 4, my2 + 4), (0, 255, 255), 2)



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
                red, blue, white = det.masks(frame)
                m = np.zeros_like(frame)
                m[red > 0], m[blue > 0], m[white > 0] = (0, 0, 255), (255, 0, 0), (255, 255, 255)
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
