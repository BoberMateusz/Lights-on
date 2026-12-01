import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import openvino as ov

import config
from analytics import TrafficAnalytics
from emergency_detector import LightBlinkDetector
from pipeline import EmergencyPipeline

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


def suppress_nested_reflections(
    boxes: list[tuple[int, int, int, int, float, int]],
    containment_threshold: float = config.CONTAINMENT_THRESHOLD,
) -> list[tuple[int, int, int, int, float, int]]:
    """Usuwa ramki odbić (mniejsze ramki w większości zawarte wewnątrz większej ramki innego auta)."""
    if len(boxes) <= 1:
        return boxes

    sorted_boxes = sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    keep = []

    for box_a in sorted_boxes:
        ax1, ay1, ax2, ay2, score_a, cid_a = box_a
        area_a = (ax2 - ax1) * (ay2 - ay1)
        should_keep = True

        for box_b in keep:
            bx1, by1, bx2, by2, _, _ = box_b

            ix1, iy1 = max(ax1, bx1), max(ay1, by1)
            ix2, iy2 = min(ax2, bx2), min(ay2, by2)
            inter_w, inter_h = max(0, ix2 - ix1), max(0, iy2 - iy1)
            inter_area = inter_w * inter_h

            if inter_area > 0 and area_a > 0:
                containment_ratio = inter_area / float(area_a)
                if containment_ratio >= containment_threshold:
                    should_keep = False
                    break

        if should_keep:
            keep.append(box_a)

    return keep


class SimpleIoUTracker:
    """Stabilny tracker IoU łączący obiekty w kategorię Vehicle z wygładzaniem pozycji."""

    def __init__(
        self,
        iou_threshold: float = config.TRACKER_IOU_MIN,
        max_missed: int = config.TRACKER_MAX_MISSED,
        alpha: float = config.TRACKER_ALPHA,
    ):
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self.alpha = alpha
        self.next_id = 1
        self.tracks: dict[int, dict] = {}

    @staticmethod
    def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
        x1, y1 = max(a[0], b[0]), max(a[1], b[1])
        x2, y2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        if inter == 0:
            return 0.0
        area_a = (a[2] - a[0]) * (a[3] - a[1])
        area_b = (b[2] - b[0]) * (b[3] - b[1])
        return inter / max(1e-6, float(area_a + area_b - inter))

    def update(self, detections: list[dict]) -> list[dict]:
        unmatched_tracks = set(self.tracks.keys())
        updated_detections = []

        for det in detections:
            best_tid = None
            best_score = self.iou_threshold
            for tid in unmatched_tracks:
                score = self._iou(self.tracks[tid]["bbox"], det["bbox"])
                if score > best_score:
                    best_score = score
                    best_tid = tid

            if best_tid is not None:
                old_box = self.tracks[best_tid]["bbox"]
                new_box = det["bbox"]
                smoothed_box = (
                    int(self.alpha * new_box[0] + (1 - self.alpha) * old_box[0]),
                    int(self.alpha * new_box[1] + (1 - self.alpha) * old_box[1]),
                    int(self.alpha * new_box[2] + (1 - self.alpha) * old_box[2]),
                    int(self.alpha * new_box[3] + (1 - self.alpha) * old_box[3]),
                )
                self.tracks[best_tid]["bbox"] = smoothed_box
                self.tracks[best_tid]["missed"] = 0
                det["bbox"] = smoothed_box
                det["track_id"] = best_tid
                unmatched_tracks.remove(best_tid)
                updated_detections.append(det)
            else:
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = {"bbox": det["bbox"], "class_id": det["class_id"], "missed": 0}
                det["track_id"] = tid
                updated_detections.append(det)

        for tid in list(unmatched_tracks):
            self.tracks[tid]["missed"] += 1
            if self.tracks[tid]["missed"] <= self.max_missed:
                updated_detections.append(
                    {
                        "class_id": self.tracks[tid]["class_id"],
                        "class_name": "Vehicle",
                        "bbox": self.tracks[tid]["bbox"],
                        "confidence": config.TRACKER_GHOST_CONFIDENCE,
                        "track_id": tid,
                    }
                )
            else:
                del self.tracks[tid]

        return updated_detections


def ensure_openvino_model() -> Path:
    if config.MODEL_XML.exists():
        return config.MODEL_XML

    print(f"Pierwsze uruchamianie: pobieranie i konwersja modelu {config.MODEL_NAME} do OpenVINO...")
    from ultralytics import YOLO

    model = YOLO(config.MODEL_NAME)
    model.export(format="openvino", imgsz=config.INPUT_SIZE[0], half=True)
    return config.MODEL_XML


class VehicleDetector:
    """Kompiluje model OpenVINO i przetwarza klatki z obsługą adaptacyjnego trybu nocnego."""

    def __init__(
        self,
        model_path: Path,
        device: str = config.OPENVINO_DEVICE,
        conf_threshold: float = config.BASE_CONF_THRESHOLD,
        iou_threshold: float = config.IOU_NMS_THRESHOLD,
    ):
        self.device = device
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.input_size = config.INPUT_SIZE
        self.tracker = SimpleIoUTracker()
        self.analytics = TrafficAnalytics()
        self.current_active_conf = conf_threshold

        core = ov.Core()
        available = core.available_devices
        if device == "GPU" and "GPU" not in available:
            print("Uwaga: Nie wykryto Intel GPU, przełączam na CPU.")
            self.device = "CPU"

        print(f"Kompilacja modelu na urządzeniu: {self.device}...")
        model = core.read_model(model=str(model_path))
        self.compiled_model = core.compile_model(model=model, device_name=self.device)
        self.infer_request = self.compiled_model.create_infer_request()
        self.output_layer = self.compiled_model.output(0)

        self._cached_shape: tuple[int, int] | None = None
        self._scale: float = 1.0
        self._new_size: tuple[int, int] = config.INPUT_SIZE
        self._pad_offsets: tuple[int, int, int, int] = (0, 0, 0, 0)

    def _enhance_night_frame(self, frame: np.ndarray) -> np.ndarray:
        """Korekcja CLAHE w przestrzeni LAB poprawiająca widoczność konturów w nocy."""
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        enhanced_lab = cv2.merge((cl, a, b))
        return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)

    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        orig_h, orig_w = frame.shape[:2]

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean_brightness = np.mean(gray)

        if mean_brightness < config.NIGHT_BRIGHTNESS_LIMIT:
            working_frame = self._enhance_night_frame(frame)
            self.current_active_conf = config.NIGHT_CONF_THRESHOLD
        else:
            working_frame = frame
            self.current_active_conf = self.conf_threshold

        if self._cached_shape != (orig_h, orig_w):
            target_h, target_w = self.input_size
            scale = min(target_h / orig_h, target_w / orig_w)
            new_w, new_h = int(round(orig_w * scale)), int(round(orig_h * scale))
            dw = (target_w - new_w) / 2.0
            dh = (target_h - new_h) / 2.0
            top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
            left, right = int(round(dw - 0.1)), int(round(dw + 0.1))

            self._cached_shape = (orig_h, orig_w)
            self._scale = scale
            self._new_size = (new_w, new_h)
            self._pad_offsets = (top, bottom, left, right)

        top, bottom, left, right = self._pad_offsets
        resized = cv2.resize(working_frame, self._new_size, interpolation=cv2.INTER_LINEAR)
        padded = cv2.copyMakeBorder(
            resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        return np.expand_dims(rgb.transpose(2, 0, 1), axis=0).astype(np.float32) / 255.0

    def process_frame(self, frame: np.ndarray) -> tuple[np.ndarray, dict]:
        orig_h, orig_w = frame.shape[:2]
        input_tensor = self._preprocess(frame)
        top, _, left, _ = self._pad_offsets
        scale = self._scale

        self.infer_request.infer({0: input_tensor})
        raw_output = self.infer_request.get_tensor(self.output_layer).data
        preds = np.squeeze(raw_output)
        if preds.ndim == 1:
            preds = np.expand_dims(preds, axis=0)

        candidates: list[tuple[int, int, int, int, float, int]] = []

        if preds.shape[1] == 6:
            for row in preds:
                x1_pad, y1_pad, x2_pad, y2_pad, score, cid_float = row[:6]
                cid = int(round(float(cid_float)))
                conf = float(score)
                if cid not in config.TARGET_CLASSES or conf < self.current_active_conf:
                    continue

                x1 = int(max(0, round((float(x1_pad) - left) / scale)))
                y1 = int(max(0, round((float(y1_pad) - top) / scale)))
                x2 = int(min(orig_w, round((float(x2_pad) - left) / scale)))
                y2 = int(min(orig_h, round((float(y2_pad) - top) / scale)))
                if x2 > x1 and y2 > y1:
                    candidates.append((x1, y1, x2, y2, conf, cid))
        else:
            if preds.shape[0] < preds.shape[1]:
                preds = preds.T

            class_ids = list(config.TARGET_CLASSES)
            class_cols = [4 + cid for cid in class_ids]
            target_scores = preds[:, class_cols]

            best_col_idx = np.argmax(target_scores, axis=1)
            best_scores = target_scores[np.arange(len(preds)), best_col_idx]

            mask = best_scores >= self.current_active_conf
            filtered_preds = preds[mask]
            filtered_scores = best_scores[mask]
            filtered_cols = best_col_idx[mask]

            boxes_xywh: list[tuple[int, int, int, int]] = []
            confidences: list[float] = []
            raw_candidates: list[tuple[int, int, int, int, float, int]] = []

            for pred, score, col_i in zip(filtered_preds, filtered_scores, filtered_cols):
                cx, cy, bw, bh = pred[:4]
                cid = class_ids[int(col_i)]
                conf = float(score)

                x1 = int(max(0, round((float(cx) - float(bw) / 2.0 - left) / scale)))
                y1 = int(max(0, round((float(cy) - float(bh) / 2.0 - top) / scale)))
                x2 = int(min(orig_w, round((float(cx) + float(bw) / 2.0 - left) / scale)))
                y2 = int(min(orig_h, round((float(cy) + float(bh) / 2.0 - top) / scale)))

                if x2 > x1 and y2 > y1:
                    boxes_xywh.append((x1, y1, x2 - x1, y2 - y1))
                    confidences.append(conf)
                    raw_candidates.append((x1, y1, x2, y2, conf, cid))

            if raw_candidates:
                indices = cv2.dnn.NMSBoxes(
                    boxes_xywh, confidences, self.current_active_conf, self.iou_threshold
                )
                for idx in np.asarray(indices).reshape(-1).tolist():
                    candidates.append(raw_candidates[int(idx)])

        candidates = suppress_nested_reflections(candidates)

        raw_detections: list[dict] = []
        for x1, y1, x2, y2, conf, cid in candidates:
            raw_detections.append(
                {
                    "class_id": cid,
                    "class_name": "Vehicle",
                    "bbox": (x1, y1, x2, y2),
                    "confidence": conf,
                }
            )

        tracked = self.tracker.update(raw_detections)
        stats = self.analytics.update(tracked)

        return frame, stats


def build_minimal_json(frame_id: int, pipeline) -> dict:
    """Generuje zwięzłą strukturę JSON zawierającą WYŁĄCZNIE pojazdy uprzywilejowane."""
    emergency_vehicles = []
    global_emergency_active = False

    for v in pipeline.vehicles.values():
        if v.last_seen == pipeline.frame_idx - 1 and v.state == "CONFIRMED":
            global_emergency_active = True
            emergency_vehicles.append(
                {
                    "track_id": int(v.track_id),
                    "confidence": round(float(v.confidence), 4),
                    "bbox": [int(x) for x in v.box],
                }
            )

    return {
        "frame_id": int(frame_id),
        "emergency_active": bool(global_emergency_active),
        "vehicles": emergency_vehicles,
    }


def main():
    parser = argparse.ArgumentParser(description="Detekcja pojazdów uprzywilejowanych z obsługą sygnałów US/EU.")
    parser.add_argument("source", type=str, help="Ścieżka do pliku wideo lub '0' dla kamery")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Opcjonalny zapis wideo .mp4")
    parser.add_argument("-c", "--conf", type=float, default=config.BASE_CONF_THRESHOLD, help="Próg pewności")
    parser.add_argument("-d", "--device", type=str, default=config.OPENVINO_DEVICE, help="Urządzenie: GPU, CPU, NPU, AUTO")
    parser.add_argument("--no-show", action="store_true", help="Nie wyświetlaj okna podglądu")
    args = parser.parse_args()

    is_webcam = args.source.isdigit()
    source: int | str = int(args.source) if is_webcam else args.source

    if not is_webcam:
        video_path = Path(args.source)
        if not video_path.is_file() or video_path.suffix.lower() not in ALLOWED_VIDEO_EXTENSIONS:
            print(f"Błąd: Nieprawidłowy plik wideo: {args.source}", file=sys.stderr)
            sys.exit(1)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Błąd: Nie udało się otworzyć źródła wideo: {args.source}", file=sys.stderr)
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    model_path = ensure_openvino_model()
    detector = VehicleDetector(model_path=model_path, device=args.device, conf_threshold=args.conf)

    det = LightBlinkDetector(fps=fps, grid=config.GRID_SIZE)
    pipeline = EmergencyPipeline(det, fps=fps)

    writer: cv2.VideoWriter | None = None
    if args.output:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(args.output), fourcc, fps, (w, h))

    prev_time = time.perf_counter()
    smooth_fps = 0.0
    frame_idx = 0

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1
            annotated, stats = detector.process_frame(frame)

            detections = [(v["track_id"], v["bbox"]) for v in stats["vehicles"]]
            pipeline.process(frame, detections)

            json_payload = build_minimal_json(frame_idx, pipeline)
            print(json.dumps(json_payload))

            now = time.perf_counter()
            inst_fps = 1.0 / max(1e-6, now - prev_time)
            smooth_fps = inst_fps if smooth_fps == 0.0 else (0.9 * smooth_fps + 0.1 * inst_fps)
            prev_time = now

            hud = (
                f"Device: {detector.device} | FPS: {smooth_fps:.1f} | "
                f"Uprzywilejowane: {len(pipeline.confirmed())}"
            )
            cv2.rectangle(annotated, (10, 10), (500, 44), (20, 20, 20), -1)
            cv2.putText(annotated, hud, (18, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 180), 2)

            if writer is not None:
                writer.write(annotated)

            if not args.no_show:
                cv2.imshow("Detekcja pojazdów (OpenVINO)", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()