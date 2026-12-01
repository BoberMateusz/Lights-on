"""
Light analyzer (EU & US): blink analysis of the roof zone of a vehicle.
"""
import cv2
import numpy as np


class LightBlinkDetector:
    def __init__(self, fps=30.0, window_seconds=1.5, grid=(4, 6),
                 v_min=145, s_min=55, red_h=14,
                 min_amp=0.04, min_hz=2.0, max_hz=12.0,
                 min_blob_area=3, min_depth=0.55,
                 min_history_s=0.40, min_box_w=14,
                 p_red_only=0.58, p_single=0.65,
                 top_margin=0.0, blue_h=(88, 138), min_cycles=3,
                 s_min_blue=45, v_min_blue=155,
                 p_blue_multi=0.84, tophat=18, tophat_k=0.28,
                 p_red_roof_multi=0.62, p_red_lower=0.50,
                 p_white_strobe=0.76, p_counterphase=0.92,
                 p_blue_small=0.78, p_no_blink=0.40,
                 roof_ratio=0.38, upscale_min_w=96, small_box_w=70,
                 min_duty=0.10, max_duty=0.90, spectral_share=0.5,
                 counterphase_corr=-0.35, min_lamp_obs=3):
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

    def _blobs(self, mask, min_area):
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel_close)
        n, _, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
        out = []
        for k in range(1, n):
            x, y, w, h, area = stats[k]
            if area >= min_area:
                out.append((int(x), int(y), int(x + w), int(y + h)))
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
            # A real strobe is regular: random flicker has widely varying periods.
            regular = float(np.std(periods) / (np.mean(periods) + 1e-9)) <= 0.45
            if regular and self.min_hz <= hz <= self.max_hz:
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
            scan_y2 = y1 + max(2, int(bh * self.roof_ratio))
            crop = frame[y1:scan_y2, x1:x2]
            analyzed_box = (x1, y1, x2, scan_y2)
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
        blobs = [(bx1 / cw, by1 / ch, bx2 / cw, by2 / ch, key)
                 for key, mask in (("r", red), ("b", blue), ("w", white))
                 if cv2.countNonZero(mask)
                 for bx1, by1, bx2, by2 in self._blobs(mask, min_area)]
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
    label = ("EMERGENCY " if v.state == "CONFIRMED" else "") + \
            f"#{v.track_id} {100 * v.confidence:.0f}% ({v.confidence_level})"
    cv2.putText(frame, label, (x1, max(15, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    for lx1, ly1, lx2, ly2, k, hz in v.lamps:
        col = {"r": (0, 0, 255), "b": (255, 0, 0), "w": (255, 255, 255)}.get(k, (0, 255, 255))
        cv2.rectangle(frame, (lx1 - 2, ly1 - 2), (lx2 + 2, ly2 + 2), col, 2)
        cv2.putText(frame, f"{hz}Hz", (lx1, ly2 + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)


class IouTracker:
    def __init__(self, iou_min=0.3, max_missing=0, smooth=0.3):
        self.iou_min, self.max_missing, self.smooth = iou_min, max_missing, smooth
        self.tracks = {}
        self.next_id = 1

    @staticmethod
    def iou(a, b):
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
            used_t.add(tid)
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
    return y1 >= 0.78 * H or (y2 >= 0.93 * H and x2 - x1 >= 0.35 * W)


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