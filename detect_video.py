import argparse
import sys
import time
from pathlib import Path
from typing import TypedDict

import cv2
import numpy as np
import openvino as ov

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
MODEL_DIR = Path("yolo26n_openvino_model")
MODEL_XML = MODEL_DIR / "yolo26n.xml"


class ClassStyle(TypedDict):
    name: str
    cv_label: str
    color: tuple[int, int, int]
    text_color: tuple[int, int, int]


# Wybrane klasy ze zbioru COCO: car (2), motorcycle (3), truck (7)
TARGET_CLASSES: dict[int, ClassStyle] = {
    2: {"name": "Samochód (car)", "cv_label": "Samochod", "color": (0, 220, 0), "text_color": (0, 0, 0)},
    3: {"name": "Motocykl (motorcycle)", "cv_label": "Motocykl", "color": (255, 130, 0), "text_color": (255, 255, 255)},
    7: {"name": "Ciężarówka (truck)", "cv_label": "Ciezarowka", "color": (0, 210, 255), "text_color": (0, 0, 0)},
}


def ensure_openvino_model() -> Path:
    """Zwraca ścieżkę do modelu OpenVINO IR (.xml/.bin); eksportuje go, jeśli nie istnieje."""
    if MODEL_XML.exists():
        return MODEL_XML

    print("Pierwsze uruchamianie: pobieranie i konwersja modelu do formatu OpenVINO...")
    from ultralytics import YOLO

    model = YOLO("yolo26n.pt")
    model.export(format="openvino", imgsz=640, half=True)
    return MODEL_XML


class VehicleDetector:
    """Kompiluje model OpenVINO raz przy starcie i przetwarza kolejne klatki wideo."""

    def __init__(self, model_path: Path, device: str = "GPU", conf_threshold: float = 0.40, iou_threshold: float = 0.50):
        self.device = device
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.input_size = (640, 640)

        core = ov.Core()
        available = core.available_devices
        if device == "GPU" and "GPU" not in available:
            print("Uwaga: Nie wykryto Intel GPU, przełączam na CPU.")
            self.device = "CPU"

        print(f"Kompilacja modelu YOLO26n na urządzeniu: {self.device}...")
        model = core.read_model(model=str(model_path))
        self.compiled_model = core.compile_model(model=model, device_name=self.device)
        self.infer_request = self.compiled_model.create_infer_request()
        self.output_layer = self.compiled_model.output(0)

        # Cache parametrów letterbox (stałe dla całego pliku MP4)
        self._cached_shape: tuple[int, int] | None = None
        self._scale: float = 1.0
        self._new_size: tuple[int, int] = (640, 640)
        self._pad_offsets: tuple[int, int, int, int] = (0, 0, 0, 0)  # top, bottom, left, right

    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        orig_h, orig_w = frame.shape[:2]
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
        resized = cv2.resize(frame, self._new_size, interpolation=cv2.INTER_LINEAR)
        padded = cv2.copyMakeBorder(
            resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        return np.expand_dims(rgb.transpose(2, 0, 1), axis=0).astype(np.float32) / 255.0

    def process_frame(self, frame: np.ndarray) -> tuple[np.ndarray, list[dict]]:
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
                if cid not in TARGET_CLASSES or conf < self.conf_threshold:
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

            class_ids = list(TARGET_CLASSES.keys())
            class_cols = [4 + cid for cid in class_ids]
            target_scores = preds[:, class_cols]

            best_col_idx = np.argmax(target_scores, axis=1)
            best_scores = target_scores[np.arange(len(preds)), best_col_idx]

            mask = best_scores >= self.conf_threshold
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
                    boxes_xywh, confidences, self.conf_threshold, self.iou_threshold
                )
                for idx in np.asarray(indices).reshape(-1).tolist():
                    candidates.append(raw_candidates[int(idx)])

        detections: list[dict] = []
        for x1, y1, x2, y2, conf, cid in candidates:
            style = TARGET_CLASSES[cid]
            color = style["color"]
            text_color = style["text_color"]
            label = f"{style['cv_label']}: {conf:.0%}"

            detections.append(
                {
                    "class_id": cid,
                    "class_name": style["name"],
                    "bbox": (x1, y1, x2, y2),
                    "confidence": conf,
                }
            )

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(frame, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, y1), color, -1)
            cv2.putText(
                frame,
                label,
                (x1 + 3, max(th + 2, y1 - 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                text_color,
                2,
            )

        return frame, detections


def main():
    parser = argparse.ArgumentParser(description="Wykrywanie pojazdów w wideo MP4 (OpenVINO).")
    parser.add_argument("source", type=str, help="Ścieżka do pliku .mp4 lub '0' dla kamery")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Opcjonalny zapis wideo .mp4")
    parser.add_argument("-c", "--conf", type=float, default=0.45, help="Próg pewności (domyślnie: 0.45)")
    parser.add_argument("-d", "--device", type=str, default="GPU", help="Urządzenie: GPU, CPU, NPU, AUTO")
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

    model_path = ensure_openvino_model()
    detector = VehicleDetector(model_path=model_path, device=args.device, conf_threshold=args.conf)

    writer: cv2.VideoWriter | None = None
    if args.output:
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
        writer = cv2.VideoWriter(str(args.output), fourcc, fps_in, (w, h))

    prev_time = time.perf_counter()
    smooth_fps = 0.0

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            annotated, vehicles = detector.process_frame(frame)

            now = time.perf_counter()
            inst_fps = 1.0 / max(1e-6, now - prev_time)
            smooth_fps = inst_fps if smooth_fps == 0.0 else (0.9 * smooth_fps + 0.1 * inst_fps)
            prev_time = now

            hud = f"Device: {detector.device} | FPS: {smooth_fps:.1f} | Pojazdy: {len(vehicles)}"
            cv2.rectangle(annotated, (10, 10), (540, 44), (20, 20, 20), -1)
            cv2.putText(annotated, hud, (18, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 180), 2)

            if writer is not None:
                writer.write(annotated)

            if not args.no_show:
                cv2.imshow("Detekcja pojazdow (OpenVINO)", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()