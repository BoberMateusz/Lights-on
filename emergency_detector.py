"""
Analizator świateł (High-Sensitivity) - zwiększona czułość na sygnały US/EU.
"""
import cv2
import numpy as np


class LightBlinkDetector:
    def __init__(
        self,
        fps=30.0,
        window_seconds=1.5,
        grid=(6, 6),
        v_min=170,
        s_min=40,
        min_lit=0.015,
        min_amp=0.025,       # Obniżona amplituda (wyłapuje słabsze stroboskopy w dzień)
        min_hz=1.0,          # Przywrócony próg od 1.0 Hz
        max_hz=8.5,
        min_blob_area=2,
        min_depth=0.35,      # Łagodniejsza głębokość wygaszania
        min_history_s=0.3,
        min_box_w=25,
        p_red_only=0.55,
        p_single=0.65,
        top_margin=0.20,
        blue_h=(75, 155),
        min_cycles=2,
        s_min_blue=50,
        v_min_blue=170,
        p_blue_multi=0.85,
        tophat=12,
        tophat_k=0.3,
    ):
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
        self.s_min_blue, self.v_min_blue = s_min_blue, v_min_blue
        self.p_blue_multi = p_blue_multi
        self.tophat = tophat
        self.tophat_k = tophat_k
        self.min_cycles = min_cycles
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def masks(self, bgr):
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        red = cv2.inRange(hsv, (0, 45, 120), (16, 255, 255)) | cv2.inRange(
            hsv, (160, 45, 120), (180, 255, 255)
        )
        blue = cv2.inRange(
            hsv,
            (self.blue_h[0], self.s_min_blue, self.v_min_blue),
            (self.blue_h[1], 255, 255),
        )

        white_bright = cv2.inRange(hsv, (0, 0, 210), (180, 60, 255))
        tophat_val = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, self.kernel)
        white_strobe = cv2.bitwise_and(
            white_bright, (tophat_val > 20).astype(np.uint8) * 255
        )

        if self.tophat and cv2.countNonZero(blue):
            k = max(5, int(self.tophat_k * bgr.shape[1]) | 1)
            ker = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
            th = cv2.morphologyEx(hsv[:, :, 2], cv2.MORPH_TOPHAT, ker)
            blue &= (th >= self.tophat).astype(np.uint8) * 255

        return red, blue, white_strobe

    def _cells(self, mask):
        rows, cols = self.grid
        return cv2.resize(
            (mask > 0).astype(np.float32), (cols, rows), interpolation=cv2.INTER_AREA
        )

    def _blobs(self, mask):
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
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
        return sum(
            P[:, di : di + rows, dj : dj + cols]
            for di in range(3)
            for dj in range(3)
        )

    def _blink_hz(self, sig):
        sig = np.asarray(sig)
        lo, hi = sig.min(), sig.max()
        amp = hi - lo

        if amp < self.min_amp or amp / (hi + 1e-9) < self.min_depth:
            return 0.0

        # Łagodniejszy filtr skoku jasności
        diffs = np.abs(np.diff(sig))
        if diffs.max() < 0.04:
            return 0.0

        # Duty cycle: odrzucamy stałe światła (> 75% czasu włączone)
        on_ratio = np.mean(sig > (lo + 0.35 * amp))
        if on_ratio > 0.75:
            return 0.0

        on_t, off_t = lo + 0.5 * amp, lo + 0.3 * amp
        state, rising = sig[0] > on_t, 0
        for v in sig[1:]:
            if not state and v > on_t:
                state, rising = True, rising + 1
            elif state and v < off_t:
                state = False

        if rising < self.min_cycles:
            return 0.0
        return rising / (len(sig) / self.fps)

    def observe(self, frame, box):
        if box is not None and box[2] - box[0] < self.min_box_w:
            return None

        if box is not None and self.top_margin:
            x1, y1, x2, y2 = box
            h = y2 - y1
            y1_margin = max(0, int(y1 - self.top_margin * h))
            box = (x1, y1_margin, x2, y2)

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

    def assess(self, r_hist, b_hist, arg3, arg4=None, arg5=None):
        if arg5 is not None:
            w_hist = arg3
            blob_hist = arg4
            box = arg5
        else:
            w_hist = np.zeros_like(r_hist)
            blob_hist = arg3
            box = arg4

        if len(r_hist) < self.min_history:
            return 0.5, [], []

        rows, cols = self.grid
        R = r_hist if isinstance(r_hist, np.ndarray) else np.stack(r_hist)
        B = b_hist if isinstance(b_hist, np.ndarray) else np.stack(b_hist)
        W = w_hist if isinstance(w_hist, np.ndarray) else np.stack(w_hist)

        blink_cells, best = [], {"r": None, "b": None, "w": None}
        blue_sigs, red_sigs, white_sigs = [], [], []

        for key, S in (("r", R), ("b", B), ("w", W)):
            N = self._neighborhood(S)
            amps = np.ptp(S, axis=0)
            for i, j in zip(*np.where(amps >= self.min_amp)):
                hz = self._blink_hz(S[:, i, j])
                if (
                    self.min_hz <= hz <= self.max_hz
                    and self.min_hz <= self._blink_hz(N[:, i, j]) <= self.max_hz
                ):
                    blink_cells.append((int(i), int(j), key, round(hz, 1)))
                    if key == "b":
                        blue_sigs.append(S[:, i, j])
                    elif key == "r":
                        red_sigs.append(S[:, i, j])
                    elif key == "w":
                        white_sigs.append(S[:, i, j])

                    if best[key] is None or amps[i, j] > np.ptp(best[key]):
                        best[key] = S[:, i, j]

        if not blink_cells:
            return 0.47, [], []

        is_symmetric = False
        if len(blink_cells) >= 2:
            cols_found = [c[1] for c in blink_cells]
            if min(cols_found) <= 1 and max(cols_found) >= (cols - 2):
                is_symmetric = True

        corr_rb = 0.0
        if best["r"] is not None and best["b"] is not None:
            if np.std(best["r"]) > 0 and np.std(best["b"]) > 0:
                corr_rb = float(np.corrcoef(best["r"], best["b"])[0, 1])

        corr_rr = 0.0
        if len(red_sigs) >= 2:
            sig_r = [x for x in red_sigs if np.std(x) > 0]
            if len(sig_r) >= 2:
                C_r = np.corrcoef(np.stack(sig_r))
                corr_rr = float(C_r[np.triu_indices(len(sig_r), 1)].min())

        corr_bb = 0.0
        if len(blue_sigs) >= 2:
            sig_b = [x for x in blue_sigs if np.std(x) > 0]
            if len(sig_b) >= 2:
                C_b = np.corrcoef(np.stack(sig_b))
                corr_bb = float(C_b[np.triu_indices(len(sig_b), 1)].min())

        # Elastyczna drabinka ocen (p)
        if corr_rb < -0.20 or corr_bb < -0.20 or corr_rr < -0.20:
            p = 0.92
        elif len(blue_sigs) >= 1:
            p = 0.85 if len(blue_sigs) >= 2 or is_symmetric else 0.75
        elif len(red_sigs) >= 1 and len(white_sigs) >= 1:
            p = 0.85 if is_symmetric else 0.72
        elif len(red_sigs) >= 1:
            p = 0.80 if is_symmetric or len(red_sigs) >= 2 else 0.65
        elif len(white_sigs) >= 1:
            p = 0.75 if is_symmetric else 0.60
        else:
            p = 0.47

        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1
        lamps = []
        for i, j, key, hz in blink_cells:
            sel = [
                b
                for fb in blob_hist
                for b in fb
                if b[4] == key
                and min(rows - 1, int((b[1] + b[3]) / 2 * rows)) == i
                and min(cols - 1, int((b[0] + b[2]) / 2 * cols)) == j
            ]
            if sel:
                lamps.append(
                    (
                        int(x1 + min(b[0] for b in sel) * bw),
                        int(y1 + min(b[1] for b in sel) * bh),
                        int(x1 + max(b[2] for b in sel) * bw),
                        int(y1 + max(b[3] for b in sel) * bh),
                        key,
                        hz,
                    )
                )
        return p, lamps, blink_cells


class IouTracker:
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
        pairs = sorted(
            (
                (self.iou(t[0], b), tid, bi)
                for tid, t in self.tracks.items()
                for bi, b in enumerate(boxes)
            ),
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
                c = {
                    "r": (0, 0, 255),
                    "b": (255, 0, 0),
                    "w": (255, 255, 255),
                }.get(hot.get((i, j)), (80, 80, 80))
                cv2.rectangle(
                    frame,
                    (int(ax1 + j * cw), int(ay1 + i * ch)),
                    (int(ax1 + (j + 1) * cw), int(ay1 + (i + 1) * ch)),
                    c,
                    1,
                )
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    label = (
        ("UPRZYWILEJOWANY " if v.state == "CONFIRMED" else "")
        + f"#{v.track_id} {100 * v.confidence:.0f}% ({v.confidence_level})"
    )
    cv2.putText(
        frame, label, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1
    )
    for lx1, ly1, lx2, ly2, k, hz in v.lamps:
        col = (
            (0, 0, 255)
            if k == "r"
            else ((255, 0, 0) if k == "b" else (255, 255, 255))
        )
        cv2.rectangle(frame, (lx1 - 2, ly1 - 2), (lx2 + 2, ly2 + 2), col, 2)
        cv2.putText(
            frame,
            f"{hz}Hz",
            (lx1, ly2 + 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            col,
            1,
        )


def team_boxes(result, team, iou_tracker, frame_shape):
    H, W = frame_shape[:2]
    if isinstance(result, dict):
        dets = [
            d
            for d in result["vehicles"]
            if team.tracker.tracks.get(d.get("track_id"), {}).get("missed", 0) == 0
        ]
    else:
        dets = result
    boxes = [
        d["bbox"]
        for d in dets
        if not (
            d["bbox"][3] >= 0.97 * H and d["bbox"][2] - d["bbox"][0] >= 0.4 * W
        )
    ]
    return iou_tracker.update(boxes)