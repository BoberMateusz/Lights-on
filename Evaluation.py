"""Accuracy check: FP32 (PyTorch) vs exported OpenVINO models.

Metrics are computed only on vehicle classes: car(2), motorcycle(3), bus(5), truck(7).
Results are appended to bench/accuracy.csv.

Usage:
    python models/eval.py --imgsz 640 --device cpu
    python models/eval.py --imgsz 640 --precision fp16 int8 --device cpu gpu
"""
import argparse
import csv
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
VEHICLE_CLASSES = [2, 3, 5, 7]
DATA = "coco128.yaml"
OUT_CSV = ROOT / "bench" / "accuracy.csv"


def validate(model_path: str, imgsz: int, device: str):
    model = YOLO(model_path, task="detect")
    metrics = model.val(
        data=DATA, imgsz=imgsz, classes=VEHICLE_CLASSES, device=device, batch=1, verbose=False
    )
    return metrics.box.map50, metrics.box.map


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--precision", nargs="+", default=["fp16", "int8"])
    parser.add_argument("--device", nargs="+", default=["cpu"], help="cpu, gpu, npu")
    args = parser.parse_args()

    rows = []

    # FP32 baseline (PyTorch, CPU)
    map50, map5095 = validate("yolo26n.pt", args.imgsz, "cpu")
    rows.append(("fp32_pytorch", args.imgsz, "torch-cpu", map50, map5095))
    print(f"fp32_pytorch  mAP50={map50:.4f}  mAP50-95={map5095:.4f}")

    for prec in args.precision:
        model_dir = ROOT / "models" / f"yolo26n_{prec}_{args.imgsz}"
        if not model_dir.exists():
            print(f"[skip] missing {model_dir}, run export.py first")
            continue
        for dev in args.device:
            ov_device = f"intel:{dev}"
            map50, map5095 = validate(str(model_dir), args.imgsz, ov_device)
            rows.append((prec, args.imgsz, dev, map50, map5095))
            print(f"{prec:5s} {dev:4s}  mAP50={map50:.4f}  mAP50-95={map5095:.4f}")

    OUT_CSV.parent.mkdir(exist_ok=True)
    new_file = not OUT_CSV.exists()
    with open(OUT_CSV, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["precision", "imgsz", "device", "map50", "map50_95"])
        writer.writerows(rows)
    print(f"Saved: {OUT_CSV}")


if __name__ == "__main__":
    main()
