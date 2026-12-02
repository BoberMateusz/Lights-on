"""
Analizator świateł (bez pamięci): observe() - jedna klatka, assess() - ocena okna czasowego.
Stan aut i decyzja są w pipeline.py (Vehicle, EmergencyPipeline).
"""
import argparse
import sys
import time
from collections import deque

import cv2
import numpy as np

import config
from pipeline import EmergencyPipeline


class LightBlinkDetector:
    def __init__(self, fps=30.0, window_seconds=1.5, grid=(6, 6),
                 v_min=150, s_min=70, red_h=14,
                 min_lit=0.02, min_amp=0.03, min_hz=1.0, max_hz=8.0,
                 min_blob_area=4, min_depth=0.5,
                 min_history_s=0.5, min_box_w=32,
                 p_red_only=0.50, p_single=0.58,
                 top_margin=0.20, blue_h=(93, 133), min_cycles=2,
                 s_min_blue=100, v_min_blue=155,
                 p_blue_multi=0.88, tophat=20, tophat_k=0.3):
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
        self.tophat_k = tophat_k
        self.min_cycles = min_cycles
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    # ---------------------------------------------------------------- 1 klatka
    def masks(self, bgr):
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

        red = (
            cv2.inRange(hsv, (0, self.s_min, self.v_min), (self.red_h, 255, 255)) |
            cv2.inRange(hsv, (180 - self.red_h, self.s_min, self.v_min), (180, 255, 255))
        )

        blue = cv2.inRange(
            hsv,
            (self.blue_h[0], self.s_min_blue, self.v_min_blue),
            (self.blue_h[1], 255, 255)
        )

        # Filtr lokalnego maksimum jasności dla niebieskich lamp
        if self.tophat and cv2.countNonZero(blue):
            k = max(5, int(self.tophat_k * bgr.shape[1]) | 1)
            ker = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
            th = cv2.morphologyEx(hsv[:, :, 2], cv2.MORPH_TOPHAT, ker)
            blue &= (th >= self.tophat).astype(np.uint8) * 255

        return red, blue

    def _cells(self, mask):
        rows, cols = self.grid
        return cv2.resize((mask > 0).astype(np.float32), (cols, rows),
                          interpolation=cv2.INTER_AREA)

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

    # ---------------------------------------------------------------- w czasie
    @staticmethod
    def _neighborhood(S):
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
        on_t, off_t = lo + 0.6 * amp, lo + 0.3 * amp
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
            box = (x1, y1 - self.top_margin * (y2 - y1), x2, y2)
        crop, box = self._crop(frame, box)
        rows, cols = self.grid
        if crop.shape[0] < rows or crop.shape[1] < cols:
            return None
        bw, bh = box[2] - box[0], box[3] - box[1]
        red, blue = self.masks(crop)
        blobs = [(x1 / bw, y1 / bh, x2 / bw, y2 / bh, key)
                 for key, mask in (("r", red), ("b", blue))
                 if cv2.countNonZero(mask)
                 for x1, y1, x2, y2 in self._blobs(mask)]
        return {"r": self._cells(red), "b": self._cells(blue), "blobs": blobs, "box": box}

    def assess(self, r_hist, b_hist, blob_hist, box):
        if len(r_hist) < self.min_history:
            return 0.5, [], []
        rows, cols = self.grid
        R = r_hist if isinstance(r_hist, np.ndarray) else np.stack(r_hist)
        B = b_hist if isinstance(b_hist, np.ndarray) else np.stack(b_hist)
        blink_cells, best = [], {"r": None, "b": None}
        blue_sigs = []
        for key, S in (("r", R), ("b", B)):
            N = self._neighborhood(S)
            amps = np.ptp(S, axis=0)
            for i, j in zip(*np.where(amps >= self.min_amp)):
                hz = self._blink_hz(S[:, i, j])
                if (self.min_hz <= hz <= self.max_hz and
                        self.min_hz <= self._blink_hz(N[:, i, j]) <= self.max_hz):
                    blink_cells.append((int(i), int(j), key, round(hz, 1)))
                    if key == "b":
                        blue_sigs.append(S[:, i, j])
                    if best[key] is None or amps[i, j] > np.ptp(best[key]):
                        best[key] = S[:, i, j]
        if not blink_cells:
            return config.P_NO_BLINK, [], []

        corr = 0.0
        sr, sb = best["r"], best["b"]
        if sr is not None and sb is not None and np.std(sr) > 0 and np.std(sb) > 0:
            corr = float(np.corrcoef(sr, sb)[0, 1])

        corr_bb = 0.0
        sig = [x for x in blue_sigs if np.std(x) > 0]
        if len(sig) >= 2:
            C = np.corrcoef(np.stack(sig))
            corr_bb = float(C[np.triu_indices(len(sig), 1)].min())

        if corr < -0.3 or corr_bb < -0.3:
            p = config.P_COUNTERPHASE
        elif len(blue_sigs) >= 2:
            p = self.p_blue_multi
        elif any(k == "b" for _, _, k, _ in blink_cells):
            p = self.p_single
        else:
            p = self.p_red_only

        # --- Weryfikacja stabilności położenia fizycznych blobów
        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1
        lamps = []
        max_center_shift = 0.045

        for i, j, key, hz in blink_cells:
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
            p = config.P_NO_BLINK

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
                c = {"r": (0, 0, 255), "b": (255, 0, 0)}.get(hot.get((i, j)), (80, 80, 80))
                cv2.rectangle(frame, (int(ax1 + j * cw), int(ay1 + i * ch)),
                              (int(ax1 + (j + 1) * cw), int(ay1 + (i + 1) * ch)), c, 1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    label = ("UPRZYWILEJOWANY " if v.state == "CONFIRMED" else "") + \
            f"#{v.track_id} {100 * v.confidence:.0f}% ({v.confidence_level})"
    cv2.putText(frame, label, (x1, max(15, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    if v.state == "CONFIRMED" and v.lamps and getattr(v, "yellow_box", None) is not None:
        mx1, my1, mx2, my2 = map(int, v.yellow_box)
        cv2.rectangle(frame, (mx1 - 4, my1 - 4), (mx2 + 4, my2 + 4), (0, 255, 255), 2)

    for lx1, ly1, lx2, ly2, k, hz in v.lamps:
        col = (0, 0, 255) if k == "r" else (255, 0, 0)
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


def _expand_box(box, W, H):
    """Rozszerza cały bounding box auta zgodnie z BOX_MARGIN_X i BOX_MARGIN_Y w config.py."""
    mx = getattr(config, "BOX_MARGIN_X", 0.14)
    my = getattr(config, "BOX_MARGIN_Y", 0.14)
    x1, y1, x2, y2 = box
    px = (x2 - x1) * mx
    py = (y2 - y1) * my
    return (
        max(0.0, x1 - px),
        max(0.0, y1 - py),
        min(float(W), x2 + px),
        min(float(H), y2 + py),
    )


def _own_car(x1, y1, x2, y2, W, H):
    """Box własnego auta (maska, deska rozdzielcza widoczna w kadrze)."""
    return y1 >= 0.75 * H or (y2 >= 0.93 * H and x2 - x1 >= 0.4 * W)


def team_boxes(result, team, iou_tracker, frame_shape):
    """Konwertuje wynik VehicleDetector na {track_id: box} i powiększa boxy aut."""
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
                boxes.append(_expand_box((x1, y1, x2, y2), W, H))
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
                boxes.append(_expand_box((x1, y1, x2, y2), W, H))

    return iou_tracker.update(boxes)