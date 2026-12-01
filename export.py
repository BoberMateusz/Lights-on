"""Export YOLO26n to OpenVINO IR (FP16 and INT8) for a configurable input size.

Usage:
    python models/export.py --imgsz 640 --precision fp16
    python models/export.py --imgsz 480 --precision int8
    python models/export.py --imgsz 416 640 --precision fp16 int8   # several at once

Output: models/yolo26n_<precision>_<imgsz>/yolo26n.xml (+ .bin, metadata.yaml)
"""
import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

MODELS_DIR = Path(__file__).resolve().parent
WEIGHTS = "yolo26n.pt"
CALIB_DATA = "coco128.yaml"  # downloaded automatically by Ultralytics


def export_one(imgsz: int, precision: str) -> Path:
    if imgsz % 32 != 0:
        raise ValueError(f"imgsz must be a multiple of 32, got {imgsz}")

    target = MODELS_DIR / f"yolo26n_{precision}_{imgsz}"
    if (target / "yolo26n.xml").exists():
        print(f"[skip] {target} already exists")
        return target

    model = YOLO(WEIGHTS)
    if precision == "fp16":
        out = model.export(format="openvino", imgsz=imgsz, half=True, dynamic=False)
    elif precision == "int8":
        # NNCF post-training quantization, calibrated on the dataset below
        out = model.export(
            format="openvino", imgsz=imgsz, int8=True, data=CALIB_DATA, dynamic=False
        )
    else:
        raise ValueError(f"Unknown precision: {precision}")

    out = Path(out)
    if target.exists():
        shutil.rmtree(target)
    shutil.move(str(out), str(target))

    # Normalize the file name so downstream scripts can rely on yolo26n.xml
    xmls = list(target.glob("*.xml"))
    if xmls and xmls[0].name != "yolo26n.xml":
        xmls[0].rename(target / "yolo26n.xml")
        bins = list(target.glob("*.bin"))
        if bins:
            bins[0].rename(target / "yolo26n.bin")
    print(f"[ok] {target}")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--imgsz", type=int, nargs="+", default=[640])
    parser.add_argument("--precision", nargs="+", default=["fp16"], choices=["fp16", "int8"])
    args = parser.parse_args()

    for size in args.imgsz:
        for prec in args.precision:
            export_one(size, prec)


if __name__ == "__main__":
    main()
