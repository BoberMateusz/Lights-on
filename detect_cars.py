import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import openvino as ov

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MODEL_DIR = Path("yolo26n_openvino_model")
MODEL_XML = MODEL_DIR / "yolo26n.xml"

# Wybrane klasy ze zbioru COCO: car (2), motorcycle (3), truck (7)
# Pole 'cv_label' nie zawiera polskich znaków, ponieważ wbudowane czcionki OpenCV ich nie renderują
TARGET_CLASSES = {
    2: {"name": "Samochód (car)", "cv_label": "Samochod", "color": (0, 220, 0), "text_color": (0, 0, 0)},
    3: {"name": "Motocykl (motorcycle)", "cv_label": "Motocykl", "color": (255, 130, 0), "text_color": (255, 255, 255)},
    7: {"name": "Ciężarówka (truck)", "cv_label": "Ciezarowka", "color": (0, 210, 255), "text_color": (0, 0, 0)},
}


def validate_image_file(image_path: Path) -> None:
    """Sprawdza, czy plik istnieje i jest prawdziwym obrazem JPG lub PNG."""
    if not image_path.is_file():
        raise FileNotFoundError(f"Nie znaleziono pliku: {image_path}")

    if image_path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Nieobsługiwany format pliku: '{image_path.suffix}'. "
            "Dozwolone formaty to wyłącznie: .jpg, .jpeg, .png."
        )

    with open(image_path, "rb") as f:
        header = f.read(8)

    is_jpeg = header.startswith(b"\xff\xd8\xff")
    is_png = header.startswith(b"\x89PNG\r\n\x1a\n")

    if not (is_jpeg or is_png):
        raise ValueError(
            f"Plik '{image_path.name}' nie ma poprawnej struktury binarnej JPG ani PNG."
        )


def ensure_openvino_model() -> Path:
    """Pobiera i eksportuje model YOLO26n do OpenVINO IR (.xml/.bin), jeśli jeszcze nie istnieje."""
    if MODEL_XML.exists():
        return MODEL_XML

    print("Pierwsze uruchamianie: pobieranie i konwersja modelu do formatu OpenVINO...")
    from ultralytics import YOLO

    model = YOLO("yolo26n.pt")
    model.export(format="openvino", imgsz=640)
    return MODEL_XML


def letterbox(image: np.ndarray, new_shape: tuple[int, int] = (640, 640)):
    """Skaluje obraz z zachowaniem proporcji i dodaje szare marginesy (padding)."""
    orig_h, orig_w = image.shape[:2]
    scale = min(new_shape[0] / orig_h, new_shape[1] / orig_w)
    new_w, new_h = int(round(orig_w * scale)), int(round(orig_h * scale))

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    dw = (new_shape[1] - new_w) / 2
    dh = (new_shape[0] - new_h) / 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))

    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    return padded, scale, (left, top)


def detect_vehicles(
    image_path: Path,
    device: str = "AUTO",
    conf_threshold: float = 0.40,
    iou_threshold: float = 0.50,
) -> tuple[np.ndarray, list[dict]]:
    """Wykonuje detekcję samochodów, motocykli i ciężarówek na pojedynczym zdjęciu JPG/PNG."""
    validate_image_file(image_path)

    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Nie udało się zdekodować obrazu: {image_path}")

    orig_h, orig_w = image.shape[:2]
    model_path = ensure_openvino_model()

    core = ov.Core()
    model = core.read_model(model=str(model_path))
    compiled_model = core.compile_model(model=model, device_name=device)
    output_layer = compiled_model.output(0)

    padded_img, scale, (pad_x, pad_y) = letterbox(image, (640, 640))
    rgb_img = cv2.cvtColor(padded_img, cv2.COLOR_BGR2RGB)
    input_tensor = (
        np.expand_dims(rgb_img.transpose(2, 0, 1), axis=0).astype(np.float32) / 255.0
    )

    raw_output = compiled_model([input_tensor])[output_layer]
    preds = np.squeeze(raw_output)
    if preds.ndim == 1:
        preds = np.expand_dims(preds, axis=0)

    # Kandydaci w formacie (x1, y1, x2, y2, confidence, class_id)
    candidates: list[tuple[int, int, int, int, float, int]] = []

    if preds.shape[1] == 6:
        # Format end-to-end (N, 6): [x1, y1, x2, y2, confidence, class_id]
        for row in preds:
            x1_pad, y1_pad, x2_pad, y2_pad, score, cid_float = row[:6]
            cid = int(round(float(cid_float)))
            conf = float(score)

            if cid not in TARGET_CLASSES or conf < conf_threshold:
                continue

            x1 = int(max(0, round((float(x1_pad) - pad_x) / scale)))
            y1 = int(max(0, round((float(y1_pad) - pad_y) / scale)))
            x2 = int(min(orig_w, round((float(x2_pad) - pad_x) / scale)))
            y2 = int(min(orig_h, round((float(y2_pad) - pad_y) / scale)))

            if x2 > x1 and y2 > y1:
                candidates.append((x1, y1, x2, y2, conf, cid))
    else:
        # Surowy tensor Ultralytics (84, 8400) lub (8400, 84): [cx, cy, w, h, 80_klas]
        if preds.shape[0] < preds.shape[1]:
            preds = preds.T

        class_ids = list(TARGET_CLASSES.keys())
        class_cols = [4 + cid for cid in class_ids]
        target_scores = preds[:, class_cols]

        best_col_idx = np.argmax(target_scores, axis=1)
        best_scores = target_scores[np.arange(len(preds)), best_col_idx]

        mask = best_scores >= conf_threshold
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

            x1 = int(max(0, round((float(cx) - float(bw) / 2.0 - pad_x) / scale)))
            y1 = int(max(0, round((float(cy) - float(bh) / 2.0 - pad_y) / scale)))
            x2 = int(min(orig_w, round((float(cx) + float(bw) / 2.0 - pad_x) / scale)))
            y2 = int(min(orig_h, round((float(cy) + float(bh) / 2.0 - pad_y) / scale)))

            if x2 > x1 and y2 > y1:
                boxes_xywh.append((x1, y1, x2 - x1, y2 - y1))
                confidences.append(conf)
                raw_candidates.append((x1, y1, x2, y2, conf, cid))

        if raw_candidates:
            indices = cv2.dnn.NMSBoxes(
                boxes_xywh, confidences, conf_threshold, iou_threshold
            )
            for idx in np.asarray(indices).reshape(-1).tolist():
                candidates.append(raw_candidates[int(idx)])

    detections: list[dict] = []

    for x1, y1, x2, y2, conf, cid in candidates:
        class_info = TARGET_CLASSES[cid]
        raw_color = class_info["color"]
        raw_text_color = class_info["text_color"]
        if not isinstance(raw_color, tuple) or not isinstance(raw_text_color, tuple):
            continue

        color: tuple[int, int, int] = raw_color
        text_color: tuple[int, int, int] = raw_text_color
        label = f"{class_info['cv_label']}: {conf:.0%}"

        detections.append(
            {
                "class_id": cid,
                "class_name": str(class_info["name"]),
                "bbox": (x1, y1, x2, y2),
                "confidence": conf,
            }
        )

        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(image, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), color, -1)
        cv2.putText(
            image,
            label,
            (x1 + 3, max(th + 2, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            text_color,
            2,
        )

    return image, detections


def main():
    parser = argparse.ArgumentParser(
        description="Wykrywanie samochodów, motocykli i ciężarówek na zdjęciu (JPG/PNG) z OpenVINO."
    )
    parser.add_argument("image", type=Path, help="Ścieżka do pliku .jpg, .jpeg lub .png")
    parser.add_argument(
        "-o", "--output", type=Path, default=None, help="Ścieżka zapisu obrazu wynikowego"
    )
    parser.add_argument(
        "-c", "--conf", type=float, default=0.40, help="Próg pewności detekcji (domyślnie: 0.40)"
    )
    parser.add_argument(
        "-d",
        "--device",
        type=str,
        default="AUTO",
        help="Urządzenie OpenVINO: AUTO, CPU, GPU, NPU (domyślnie: AUTO)",
    )
    parser.add_argument(
        "--show", action="store_true", help="Wyświetl wynik w oknie po zakończeniu"
    )
    args = parser.parse_args()

    try:
        annotated_img, vehicles = detect_vehicles(
            image_path=args.image,
            device=args.device,
            conf_threshold=args.conf,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as err:
        print(f"Błąd: {err}", file=sys.stderr)
        sys.exit(1)

    output_path = args.output or args.image.with_name(
        f"{args.image.stem}_detected{args.image.suffix}"
    )
    cv2.imwrite(str(output_path), annotated_img)

    print(f"Wykryto pojazdów: {len(vehicles)}")
    for i, item in enumerate(vehicles, start=1):
        print(
            f"  #{i} [{item['class_name']}]: pewność = {item['confidence']:.2%}, "
            f"współrzędne = {item['bbox']}"
        )
    print(f"Zapisano obraz wynikowy: {output_path}")

    if args.show:
        cv2.imshow("Detekcja pojazdow (OpenVINO)", annotated_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()