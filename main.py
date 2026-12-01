"""
main.py - jeden punkt wejścia do całego projektu detekcji pojazdów uprzywilejowanych.

    YOLO26 (OpenVINO) co 2 klatki + IoU Tracker  ->  analiza świateł (czerwone/niebieskie/białe, Hz + FFT)
    -> EmergencyPipeline (dowody log-odds + histereza) -> HUD + JSON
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
from emergency_detector import IouTracker, LightBlinkDetector, draw_vehicle, team_boxes
from json_exporter import build_frame_json
from pipeline import EmergencyPipeline


def resolve_device(requested: str) -> str:
    req = requested.upper()
    available = ov.Core().available_devices
    if req == "AUTO":
        return "GPU" if any(d.startswith("GPU") for d in available) else "CPU"
    if req != "CPU" and not any(d.split(".")[0] == req for d in available):
        print(f"Uwaga: urządzenie {req} niedostępne (jest: {available}), używam CPU.")
        return "CPU"
    return req


def build_detector(args):
    conf = args.conf if args.conf is not None else config.BASE_CONF_THRESHOLD
    return VehicleDetector(ensure_openvino_model(), device=resolve_device(args.device),
                           conf_threshold=conf)


def build_analyzer(fps: float, grid) -> LightBlinkDetector:
    return LightBlinkDetector(
        fps=fps,
        window_seconds=config.WINDOW_SECONDS,
        grid=grid,
        top_margin=config.TOP_MARGIN,
        min_box_w=config.MIN_BOX_WIDTH_PX,
        s_min=config.RED_HSV_LO1[1], v_min=config.RED_HSV_LO1[2],
        red_h=config.RED_HSV_HI1[0],
        blue_h=config.BLUE_H_RANGE,
        s_min_blue=config.BLUE_S_MIN, v_min_blue=config.BLUE_V_MIN,
        tophat=config.TOPHAT_THRESHOLD,
        tophat_k=config.TOPHAT_KERNEL_RATIO,
        p_red_only=config.P_RED_ONLY,
        p_red_roof_multi=config.P_RED_ROOF_MULTI,
        p_red_lower=config.P_RED_LOWER,
        p_single=config.P_SINGLE_BLUE,
        p_blue_multi=config.P_BLUE_MULTI,
        p_white_strobe=config.P_WHITE_STROBE,
        p_counterphase=config.P_COUNTERPHASE,
    )


def build_pipeline(analyzer, fps: float) -> EmergencyPipeline:
    return EmergencyPipeline(
        analyzer=analyzer, fps=fps,
        decay=config.DECAY_RATE,
        l_min=config.EVIDENCE_MIN, l_max=config.EVIDENCE_MAX,
        on_thr=config.CONFIRMED_ON_THRESHOLD, off_thr=config.CONFIRMED_OFF_THRESHOLD,
        assess_every=config.ASSESS_EVERY_N_FRAMES,
        prior=config.PRIOR_EMERGENCY_PROB,
    )


def open_source(source: str):
    if source.isdigit():
        cap, live = cv2.VideoCapture(int(source)), True
    else:
        path = Path(source)
        if not path.is_file() or path.suffix.lower() not in ALLOWED_VIDEO_EXTENSIONS:
            raise SystemExit(f"Błąd: nieprawidłowy plik wideo: {source} "
                             f"(dozwolone: {sorted(ALLOWED_VIDEO_EXTENSIONS)})")
        cap, live = cv2.VideoCapture(str(path)), False
    if not cap.isOpened():
        raise SystemExit(f"Błąd: nie udało się otworzyć źródła: {source}")
    return cap, live


def draw_hud(vis, device, fps_now, n_visible, emergency):
    h = vis.shape[0]
    cv2.rectangle(vis, (10, 10), (560, 44), (20, 20, 20), -1)
    cv2.putText(vis, f"Device: {device} | FPS: {fps_now:.1f} | Pojazdy: {n_visible}",
                (18, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 180), 2)
    if emergency:
        cv2.rectangle(vis, (10, h - 50), (330, h - 10), (0, 0, 200), -1)
        cv2.putText(vis, "POJAZD UPRZYWILEJOWANY", (18, h - 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)


def run(args) -> None:
    cap, live = open_source(args.source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    grid = tuple(args.grid)

    detector = build_detector(args)
    analyzer = build_analyzer(fps, grid)
    pipeline = build_pipeline(analyzer, fps)
    iou_tracker = IouTracker(max_missing=int(fps / 4), smooth=0.3)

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
    last_stats = {"active_count": 0, "unique_seen": 0, "by_class": {}, "vehicles": []}

    print(f"Źródło: {args.source} ({fps:.1f} FPS, {'kamera' if live else 'plik'}) | "
          f"urządzenie: {detector.device} | siatka: {grid}")
    print(f"Źródło: {args.source} ({fps:.1f} FPS, {'kamera' if live else 'plik'}) | "
          f"urządzenie: {detector.device} | siatka: {grid}")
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

            # Optymalizacja FPS: pełna inferencja YOLO co 2 klatki, w międzyczasie tracker IoU
            run_yolo = (frame_no % 2 == 0)
            if run_yolo:
                _, stats, _ = detector.process_frame(frame)
                last_stats = stats
            else:
                stats = last_stats

            boxes = team_boxes(stats, detector, iou_tracker, frame.shape)
            vehicles = pipeline.process(frame, list(boxes.items()))
            visible = [v for v in vehicles if v.last_seen == pipeline.frame_idx - 1]
            confirmed = [v for v in visible if v.state == "CONFIRMED"]

            ids = {v.track_id for v in confirmed}
            for v in confirmed:
                first, best = confirmed_log.get(v.track_id, (frame_no, 0.0))
                confirmed_log[v.track_id] = (first, max(best, v.confidence))
                if v.track_id not in prev_confirmed:
                    print(f"[klatka {frame_no}, {frame_no / fps:.1f}s] UPRZYWILEJOWANY "
                          f"#{v.track_id} pewność {v.confidence:.0%}")
            for tid in prev_confirmed - ids:
                print(f"[klatka {frame_no}, {frame_no / fps:.1f}s] koniec sygnału #{tid}")
            prev_confirmed = ids

            if json_file is not None:
                compact = json.dumps(json.loads(build_frame_json(frame_no, visible)),
                                     separators=(",", ":"))
                json_file.write(compact + "\n")

            if writer is not None or not args.no_show:
                vis = frame.copy()

                # RYSUJEMY WYŁĄCZNIE POTWIERDZONE POJAZDY UPRZYWILEJOWANE (żadnych zwykłych aut!)
                confirmed_visible = [v for v in visible if v.state == "CONFIRMED"]
                for v in confirmed_visible:
                    draw_vehicle(vis, v, grid if show_grid else None)

                t_now = time.perf_counter()
                inst = 1.0 / max(1e-6, t_now - t_prev)
                smooth_fps = inst if not smooth_fps else 0.9 * smooth_fps + 0.1 * inst
                t_prev = t_now

                draw_hud(vis, detector.device, smooth_fps, len(visible), bool(confirmed_visible))

                if writer is not None:
                    writer.write(vis)

                if not args.no_show:
                    cv2.imshow("Emergency vehicle detector", vis)
                    if show_masks:
                        red, blue, white = analyzer.masks(frame)
                        m = np.zeros_like(frame)
                        m[red > 0] = (0, 0, 255)
                        m[blue > 0] = (255, 0, 0)
                        m[white > 0] = (255, 255, 255)
                        cv2.imshow("maski", m)

                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break
                    elif key == ord(" "):
                        paused = not paused
                        while paused:
                            key_p = cv2.waitKey(50) & 0xFF
                            if key_p == ord(" "):
                                paused = not paused
                            elif key_p == ord("q"):
                                break
                    elif key == ord("g"):
                        show_grid = not show_grid
                    elif key == ord("m"):
                        show_masks = not show_masks
                        if not show_masks:
                            cv2.destroyWindow("maski")


            if not live:
                target_time = t_start + (frame_no + 1) / fps
                sleep_duration = target_time - time.perf_counter()
                if sleep_duration > 0:
                    time.sleep(sleep_duration)
            # -------------------------------------------------------------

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
    print(f"\nPrzetworzono {frame_no} klatek w {elapsed:.1f}s "
          f"({frame_no / elapsed:.1f} FPS)." if elapsed else "\nBrak klatek.")
    if confirmed_log:
        print("Pojazdy uprzywilejowane:")
        for tid, (first, best) in sorted(confirmed_log.items()):
            print(f"  #{tid}: od klatki {first} ({first / fps:.1f}s), max pewność {best:.0%}")
    else:
        print("Nie wykryto pojazdów uprzywilejowanych.")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Detekcja pojazdów uprzywilejowanych i ich świateł.")
    ap.add_argument("source", help="plik wideo (.mp4/.avi/.mov/.mkv) albo indeks kamery, np. 0")
    ap.add_argument("-o", "--output", type=Path, help="zapis podglądu do pliku .mp4")
    ap.add_argument("-d", "--device", default=config.OPENVINO_DEVICE,
                    help="OpenVINO: AUTO / GPU / CPU / NPU (domyślnie z config.py)")
    ap.add_argument("-c", "--conf", type=float, default=None,
                    help="próg detekcji aut; jawna wartość wyłącza tryb nocny")
    ap.add_argument("--grid", type=int, nargs=2, default=list(config.GRID_SIZE),
                    metavar=("WIERSZE", "KOLUMNY"), help="siatka analizy świateł")
    ap.add_argument("--json", type=Path, help="plik JSONL (domyślnie config.OUTPUT_JSON_PATH)")
    ap.add_argument("--no-json", action="store_true", help="bez zapisu JSON")
    ap.add_argument("--no-show", action="store_true", help="bez okna podglądu")
    ap.add_argument("--realtime", action="store_true", help="plik odtwarzany w tempie nagrania")
    ap.add_argument("--max-frames", type=int, default=0, help="zatrzymaj po N klatkach")
    return ap.parse_args(argv)


def main(argv=None):
    run(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())