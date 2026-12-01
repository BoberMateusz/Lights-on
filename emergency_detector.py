import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from pipeline import EmergencyPipeline


class LightBlinkDetector:
    def __init__(self, fps=30.0, window_seconds=1.5, grid=(4, 4),
                 v_min=190, s_min=100,
                 min_lit=0.02, min_amp=0.03, min_hz=1.0, max_hz=8.0,
                 min_blob_area=6, min_depth=0.5,
                 min_history_s=0.8, min_box_w=40, p_red_only=0.5, p_single=0.6,
                 top_margin=0.15, blue_h=(85, 135), min_cycles=2):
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

    def masks(self, bgr):
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        lo_s, lo_v = self.s_min, self.v_min
        red = (cv2.inRange(hsv, (0, lo_s, lo_v), (10, 255, 255)) |
               cv2.inRange(hsv, (170, lo_s, lo_v), (180, 255, 255)))
        blue = cv2.inRange(hsv, (self.blue_h[0], lo_s, lo_v), (self.blue_h[1], 255, 255))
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
        for key, S in (("r", R), ("b", B)):
            N = self._neighborhood(S)
            amps = np.ptp(S, axis=0)
            for i, j in zip(*np.where(amps >= self.min_amp)):
                hz = self._blink_hz(S[:, i, j])
                if (self.min_hz <= hz <= self.max_hz and
                        self.min_hz <= self._blink_hz(N[:, i, j]) <= self.max_hz):
                    blink_cells.append((int(i), int(j), key, round(hz, 1)))
                    if best[key] is None or amps[i, j] > np.ptp(best[key]):
                        best[key] = S[:, i, j]
        if not blink_cells:
            return 0.47, [], []

        corr = 0.0
        sr, sb = best["r"], best["b"]
        if sr is not None and sb is not None and np.std(sr) > 0 and np.std(sb) > 0:
            corr = float(np.corrcoef(sr, sb)[0, 1])
        if corr < -0.3:
            p = 0.9
        elif sum(k == "b" for _, _, k, _ in blink_cells) >= 2:
            p = 0.75
        elif any(k == "b" for _, _, k, _ in blink_cells):
            p = self.p_single
        else:
            p = self.p_red_only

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


def team_boxes(result, team, iou_tracker, frame_shape):
    H, W = frame_shape[:2]
    if isinstance(result, dict):
        dets = [d for d in result["vehicles"]
                if team.tracker.tracks.get(d.get("track_id"), {}).get("missed", 0) == 0]
    else:
        dets = result
    boxes = [d["bbox"] for d in dets
             if not (d["bbox"][3] >= 0.97 * H and d["bbox"][2] - d["bbox"][0] >= 0.4 * W)]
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


def build_frame_json(frame_idx: int, vehicles: list) -> dict:
    """Buduje obiekt JSON dla pojedynczej klatki zgodnie ze specyfikacją hackathonu."""
    active_vehicles = []
    for v in vehicles:
        if v.last_seen != frame_idx - 1 or v.state != "CONFIRMED":
            continue
        x1, y1, x2, y2 = map(int, v.box)
        entry: dict = {
            "confidence": round(float(v.probability), 4),
            "box_2d": [x1, y1, x2, y2],
        }
        if v.lamps:
            lx1 = min(l[0] for l in v.lamps)
            ly1 = min(l[1] for l in v.lamps)
            lx2 = max(l[2] for l in v.lamps)
            ly2 = max(l[3] for l in v.lamps)
            entry["lightbar_box_2d"] = [int(lx1), int(ly1), int(lx2), int(ly2)]
        active_vehicles.append(entry)

    return {
        "frame": frame_idx - 1,
        "emergency_active": len(active_vehicles) > 0,
        "vehicles": active_vehicles,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--full", action="store_true", help="cała klatka zamiast zaznaczenia")
    ap.add_argument("--yolo", metavar="MODEL", help="auta z YOLO + tracking, np. yolo26n_openvino_model")
    ap.add_argument("--grid", type=int, nargs=2, default=None, metavar=("WIERSZE", "KOLUMNY"))
    ap.add_argument("--team", action="store_true",
                    help="auta z detektora zespołu (detect_video.VehicleDetector, OpenVINO)")
    ap.add_argument("-c", "--conf", type=float, default=0.40,
                    help="próg pewności detekcji YOLO (domyślnie: 0.40)")
    ap.add_argument("-d", "--device", default=None,
                    help="--team: GPU / CPU / NPU (domyślnie GPU); --yolo: intel:gpu / intel:npu / intel:cpu")
    ap.add_argument("--realtime", action="store_true",
                    help="odtwarzaj w tempie nagrania (domyślnie: tak szybko, jak się da)")
    ap.add_argument("--yolo-every", type=int, default=1, metavar="N",
                    help="YOLO co N-tą klatkę (światła i tak analizowane w każdej)")
    ap.add_argument("-o", "--save", metavar="PLIK.mp4", help="zapisz podgląd do pliku")
    ap.add_argument("--json", metavar="PLIK.json", default=None,
                    help="zapisz metadane JSON dla każdej klatki (domyślnie: <wideo>_emergency.json)")
    ap.add_argument("--no-window", action="store_true", help="bez okna (np. tylko --save)")
    a = ap.parse_args()

    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")) or sys.platform in ("win32", "darwin")
    show_window = (not a.no_window) and has_display
    if not a.no_window and not has_display:
        print("Uwaga: Brak ekranu (DISPLAY) — uruchamiam w trybie bez okna (--no-window).")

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
        team = VehicleDetector(
            ensure_openvino_model(),
            device=a.device or "GPU",
            conf_threshold=a.conf,
        )
        iou_tracker = IouTracker(max_missing=int(fps / 3), smooth=0.3)
        grid = tuple(a.grid) if a.grid else (4, 4)
    elif a.yolo:
        from ultralytics import YOLO
        model = YOLO(a.yolo, task="detect")
        grid = tuple(a.grid) if a.grid else (4, 4)
    else:
        grid = tuple(a.grid) if a.grid else (4, 4)
        if not show_window:
            raise SystemExit("Tryb ręcznego zaznaczania wymaga ekranu. Użyj --team lub --yolo.")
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
    json_records: list[dict] = []

    while ok:
        t_start = time.perf_counter()
        vis = frame.copy()

        boxes, lost = {}, False
        if team is not None:
            if frame_no % a.yolo_every == 0:
                t0 = time.perf_counter()
                _, result = team.process_frame(frame.copy())
                yolo_boxes = team_boxes(result, team, iou_tracker, frame.shape)
                t_yolo = 0.9 * t_yolo + 0.1 * (time.perf_counter() - t0)
            boxes = dict(yolo_boxes)
        elif model is not None:
            if frame_no % a.yolo_every == 0:
                t0 = time.perf_counter()
                r = model.track(frame, persist=True, classes=[2, 3, 5, 7],
                                conf=a.conf, verbose=False, device=a.device)[0]
                yolo_boxes = {}
                if r.boxes.id is not None:
                    for b, tid in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.id.int().tolist()):
                        yolo_boxes[tid] = tuple(b)
                t_yolo = 0.9 * t_yolo + 0.1 * (time.perf_counter() - t0)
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

        if not paused:
            json_records.append(build_frame_json(pipeline.frame_idx, vehicles))

        for v in vehicles:
            if v.last_seen == pipeline.frame_idx - 1:
                draw_vehicle(vis, v, grid if show_grid else None)

        now = time.perf_counter()
        fps_view = 0.9 * fps_view + 0.1 / max(1e-6, now - t_prev) if fps_view else 1 / max(1e-6, now - t_prev)
        t_prev = now
        cv2.putText(vis, f"FPS {fps_view:.0f} | conf {a.conf:.2f} | detektor {1000 * t_yolo:.0f} ms | swiatla {1000 * t_light:.1f} ms",
                    (10, vis.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        if lost:
            cv2.putText(vis, "Auto zgubione - wcisnij r, zeby zaznaczyc ponownie",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        if writer is not None:
            writer.write(vis)

        key = 255
        if show_window:
            cv2.imshow("light detector", vis)
            if show_m:
                red, blue = det.masks(frame)
                m = np.zeros_like(frame)
                m[red > 0], m[blue > 0] = (0, 0, 255), (255, 0, 0)
                cv2.imshow("maski", m)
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
            track_id += 1
        if not paused or key == ord("n"):
            ok, frame = cap.read()
            frame_no += 1

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()

    json_out = Path(a.json) if a.json else Path(a.video).with_name(f"{Path(a.video).stem}_emergency.json")
    json_out.write_text(json.dumps(json_records, indent=2), encoding="utf-8")
    print(f"Zapisano metadane JSON ({len(json_records)} klatek): {json_out}")


if __name__ == "__main__":
    main()