"""
main.py - jeden punkt wejścia do całego projektu detekcji pojazdów uprzywilejowanych.

Obsługuje dwa potoki (pipeline'y) detekcji pojazdów:
  1. detect_video  (OpenCV + OpenVINO)
  2. dlstreamer    (Intel DL Streamer / GStreamer)

Przykłady:
    python main.py video/clip-01.mp4                          # wybór potoku interaktywnie
    python main.py video/clip-01.mp4 -p detect_video          # potok OpenCV + OpenVINO
    python main.py video/clip-01.mp4 -p dlstreamer            # potok Intel DL Streamer
    python main.py video/clip-01.mp4 -p dlstreamer --no-show -o wynik.mp4
    python main.py 0 -p detect_video                          # kamera USB (indeks 0)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import openvino as ov

import config
from detect_video import ALLOWED_VIDEO_EXTENSIONS, VehicleDetector, ensure_openvino_model
from emergency_detector import IouTracker, LightBlinkDetector, draw_hud, draw_vehicle, team_boxes
from json_exporter import build_frame_json
from pipeline import EmergencyPipeline

PIPELINE_ALIASES = {
    "detect_video": "detect_video",
    "opencv": "detect_video",
    "cv": "detect_video",
    "dlstreamer": "dlstreamer",
    "dlstreamer_app": "dlstreamer",
    "dl": "dlstreamer",
}


# ----------------------------------------------------------------- budowanie
def resolve_device(requested: str) -> str:
    """AUTO -> GPU jeśli jest, inaczej CPU. Brakujące GPU/NPU -> CPU z komunikatem."""
    req = requested.upper()
    available = ov.Core().available_devices
    if req == "AUTO":
        return "GPU" if any(d.startswith("GPU") for d in available) else "CPU"
    if req != "CPU" and not any(d.split(".")[0] == req for d in available):
        print(f"Uwaga: urządzenie {req} niedostępne (jest: {available}), używam CPU.")
        return "CPU"
    return req


def build_detector(args):
    """Detektor aut (YOLO26 na OpenVINO) z własnym trackerem."""
    conf = args.conf if args.conf is not None else config.BASE_CONF_THRESHOLD
    return VehicleDetector(
        ensure_openvino_model(),
        device=resolve_device(args.device),
        conf_threshold=conf,
    )


def build_analyzer(fps: float, grid) -> LightBlinkDetector:
    """Analizator świateł - wszystkie progi z config.py."""
    return LightBlinkDetector(
        fps=fps,
        window_seconds=config.WINDOW_SECONDS,
        grid=grid,
        top_margin=config.TOP_MARGIN,
        min_box_w=config.MIN_BOX_WIDTH_PX,
        s_min=config.RED_HSV_LO1[1],
        v_min=config.RED_HSV_LO1[2],
        blue_h=config.BLUE_H_RANGE,
        s_min_blue=config.BLUE_S_MIN,
        v_min_blue=config.BLUE_V_MIN,
        p_red_only=config.P_RED_ONLY,
        p_single=config.P_SINGLE_BLUE,
        p_blue_multi=config.P_BLUE_MULTI,
    )


def build_pipeline(analyzer, fps: float) -> EmergencyPipeline:
    return EmergencyPipeline(
        analyzer=analyzer,
        fps=fps,
        decay=config.DECAY_RATE,
        l_min=config.EVIDENCE_MIN,
        l_max=config.EVIDENCE_MAX,
        on_thr=config.CONFIRMED_ON_THRESHOLD,
        off_thr=config.CONFIRMED_OFF_THRESHOLD,
        assess_every=config.ASSESS_EVERY_N_FRAMES,
        prior=config.PRIOR_EMERGENCY_PROB,
    )


def open_source(source: str):
    """Zwraca (cap, is_live). Kamera = same cyfry, inaczej plik wideo."""
    if source.isdigit():
        cap, live = cv2.VideoCapture(int(source)), True
    else:
        path = Path(source)
        if not path.is_file() or path.suffix.lower() not in ALLOWED_VIDEO_EXTENSIONS:
            raise SystemExit(
                f"Błąd: nieprawidłowy plik wideo: {source} "
                f"(dozwolone: {sorted(ALLOWED_VIDEO_EXTENSIONS)})"
            )
        cap, live = cv2.VideoCapture(str(path)), False
    if not cap.isOpened():
        raise SystemExit(f"Błąd: nie udało się otworzyć źródła: {source}")
    return cap, live


def select_pipeline_backend(requested: str | None) -> str:
    """Zwraca wybrany backend ('detect_video' lub 'dlstreamer'), pytając użytkownika w razie braku flagi."""
    if requested is not None:
        return PIPELINE_ALIASES[requested.lower()]

    if not sys.stdin.isatty():
        return config.DEFAULT_PIPELINE

    print("Wybierz potok detekcji (pipeline):")
    print("  [1] detect_video  (OpenCV + OpenVINO)")
    print("  [2] dlstreamer    (Intel DL Streamer / GStreamer)")
    while True:
        choice = input("Twój wybór [1/2, domyślnie 1]: ").strip().lower()
        if choice in ("", "1", "detect_video", "opencv", "cv"):
            return "detect_video"
        if choice in ("2", "dlstreamer", "dlstreamer_app", "dl"):
            return "dlstreamer"
        print("Nieprawidłowy wybór. Wpisz 1 (detect_video) lub 2 (dlstreamer).")


# --------------------------------------------------------------- potok OpenCV
def run_detect_video(args) -> None:
    cap, live = open_source(args.source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    grid = tuple(args.grid)

    detector = build_detector(args)
    analyzer = build_analyzer(fps, grid)
    pipeline = build_pipeline(analyzer, fps)
    iou_tracker = IouTracker(max_missing=max(3, int(fps / 3)), smooth=0.3)

    writer = None
    if args.output:
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    json_file = None
    if not args.no_json and config.ENABLE_JSON_OUTPUT and config.SAVE_JSON_TO_FILE:
        json_path = args.json or config.OUTPUT_JSON_PATH
        json_file = open(json_path, "w", encoding="utf-8", buffering=1)

    night_mode_on = args.conf is None
    base_conf = detector.conf_threshold
    paused, show_grid, show_masks = False, False, False
    frame_no, prev_confirmed = 0, set()
    confirmed_log = {}
    t_start, t_prev, smooth_fps = None, None, 0.0

    print(
        f"Źródło: {args.source} ({fps:.1f} FPS, {'kamera' if live else 'plik'}) | "
        f"potok: detect_video | urządzenie: {detector.device} | siatka: {grid}"
    )
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            now = time.perf_counter()
            if t_start is None:
                t_start = t_prev = now

            if live:
                gap = int((now - t_start) * fps) - pipeline.frame_idx
                if gap >= 1:
                    pipeline.hold(min(gap, int(fps)))

            if night_mode_on and frame_no % 15 == 0:
                gray = cv2.cvtColor(cv2.resize(frame, (64, 36)), cv2.COLOR_BGR2GRAY)
                night = float(gray.mean()) < config.NIGHT_BRIGHTNESS_LIMIT
                detector.conf_threshold = config.NIGHT_CONF_THRESHOLD if night else base_conf

            _, stats, _ = detector.process_frame(frame)
            boxes = team_boxes(stats, detector, iou_tracker, frame.shape)
            vehicles = pipeline.process(frame, list(boxes.items()))
            visible = [v for v in vehicles if v.last_seen == pipeline.frame_idx - 1]
            confirmed = [v for v in visible if v.state == "CONFIRMED"]

            ids = {v.track_id for v in confirmed}
            for v in confirmed:
                first, best = confirmed_log.get(v.track_id, (frame_no, 0.0))
                confirmed_log[v.track_id] = (first, max(best, v.confidence))
                if v.track_id not in prev_confirmed:
                    print(
                        f"[klatka {frame_no}, {frame_no / fps:.1f}s] UPRZYWILEJOWANY "
                        f"#{v.track_id} pewność {v.confidence:.0%}"
                    )
            for tid in prev_confirmed - ids:
                print(f"[klatka {frame_no}, {frame_no / fps:.1f}s] koniec sygnału #{tid}")
            prev_confirmed = ids

            if json_file is not None:
                compact = json.dumps(
                    json.loads(build_frame_json(frame_no, visible)),
                    separators=(",", ":"),
                )
                json_file.write(compact + "\n")

            if writer is not None or not args.no_show:
                vis = frame.copy()
                for v in visible:
                    draw_vehicle(vis, v, grid if show_grid else None)
                t_now = time.perf_counter()
                inst = 1.0 / max(1e-6, t_now - t_prev)
                smooth_fps = inst if not smooth_fps else 0.9 * smooth_fps + 0.1 * inst
                t_prev = t_now
                draw_hud(vis, detector.device, smooth_fps, len(visible), bool(confirmed))
                if writer is not None:
                    writer.write(vis)
                if not args.no_show:
                    cv2.imshow("Emergency vehicle detector", vis)
                    if show_masks:
                        red, blue = analyzer.masks(frame)
                        m = np.zeros_like(frame)
                        m[red > 0], m[blue > 0] = (0, 0, 255), (255, 0, 0)
                        cv2.imshow("maski", m)
                    key = cv2.waitKey(0 if paused else 1) & 0xFF
                    if key == ord("q"):
                        break
                    elif key == ord(" "):
                        paused = not paused
                    elif key == ord("g"):
                        show_grid = not show_grid
                    elif key == ord("m"):
                        show_masks = not show_masks
                        if not show_masks:
                            cv2.destroyWindow("maski")

            if args.realtime and not live:
                time.sleep(max(0.0, t_start + (frame_no + 1) / fps - time.perf_counter()))

            frame_no += 1
            if args.max_frames and frame_no >= args.max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if json_file is not None:
            json_file.close()
        cv2.destroyAllWindows()

    elapsed = (time.perf_counter() - t_start) if t_start else 0.0
    print(
        f"\nPrzetworzono {frame_no} klatek w {elapsed:.1f}s "
        f"({frame_no / elapsed:.1f} FPS)."
        if elapsed
        else "\nBrak klatek."
    )
    if confirmed_log:
        print("Pojazdy uprzywilejowane:")
        for tid, (first, best) in sorted(confirmed_log.items()):
            print(f"  #{tid}: od klatki {first} ({first / fps:.1f}s), max pewność {best:.0%}")
    else:
        print("Nie wykryto pojazdów uprzywilejowanych.")


# ---------------------------------------------------------- potok DL Streamer
def run_dlstreamer(args) -> None:
    from dlstreamer_app import DLStreamerVehicleDetector

    try:
        app = DLStreamerVehicleDetector(
            source=args.source,
            device=args.device,
            conf_threshold=args.conf,
            grid=tuple(args.grid),
            output_path=args.output,
            json_path=args.json,
            no_json=args.no_json,
            no_show=args.no_show,
            realtime=args.realtime,
            max_frames=args.max_frames,
        )
        app.run()
    except (FileNotFoundError, RuntimeError) as err:
        raise SystemExit(f"Błąd: {err}") from err


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Detekcja pojazdów uprzywilejowanych i ich świateł.")
    ap.add_argument(
        "source",
        nargs="?",
        default=None,
        help="plik wideo (.mp4/.avi/.mov/.mkv) albo indeks kamery, np. 0",
    )
    ap.add_argument(
        "-p",
        "--pipeline",
        "--backend",
        dest="pipeline",
        choices=sorted(PIPELINE_ALIASES.keys()),
        default=None,
        help="potok przetwarzania: 'detect_video' (OpenCV+OpenVINO) lub 'dlstreamer' (Intel DL Streamer)",
    )
    ap.add_argument("-o", "--output", type=Path, help="zapis podglądu do pliku .mp4")
    ap.add_argument(
        "-d",
        "--device",
        default=config.OPENVINO_DEVICE,
        help="OpenVINO: AUTO / GPU / CPU / NPU (domyślnie z config.py)",
    )
    ap.add_argument(
        "-c",
        "--conf",
        type=float,
        default=None,
        help="próg detekcji aut; jawna wartość wyłącza tryb nocny",
    )
    ap.add_argument(
        "--grid",
        type=int,
        nargs=2,
        default=list(config.GRID_SIZE),
        metavar=("WIERSZE", "KOLUMNY"),
        help="siatka analizy świateł",
    )
    ap.add_argument("--json", type=Path, help="plik JSONL (domyślnie config.OUTPUT_JSON_PATH)")
    ap.add_argument("--no-json", action="store_true", help="bez zapisu JSON")
    ap.add_argument("--no-show", action="store_true", help="bez okna podglądu")
    ap.add_argument("--realtime", action="store_true", help="plik odtwarzany w tempie nagrania")
    ap.add_argument("--max-frames", type=int, default=0, help="zatrzymaj po N klatkach")
    args = ap.parse_args(argv)

    args.pipeline = select_pipeline_backend(args.pipeline)

    if args.source is None:
        if sys.stdin.isatty():
            entered = input("Podaj ścieżkę do pliku wideo lub indeks kamery [domyślnie 0]: ").strip()
            args.source = entered if entered else "0"
        else:
            ap.error("wymagany argument: source")

    return args


def main(argv=None):
    args = parse_args(argv)
    if args.pipeline == "dlstreamer":
        run_dlstreamer(args)
    else:
        run_detect_video(args)


if __name__ == "__main__":
    sys.exit(main())