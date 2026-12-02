"""
dlstreamer_app.py - potok Intel DL Streamer (GStreamer + OpenVINO)
zintegrowany z analizą świateł (LightBlinkDetector + EmergencyPipeline) i JSON.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import openvino as ov

import gi  # type: ignore[import-not-found]
gi.require_version("Gst", "1.0")
from gi.repository import GLib, Gst  # type: ignore[import-not-found]  # noqa: E402
import gstgva  # type: ignore[import-not-found]  # noqa: E402

import config
from analytics import ALLOWED_CLASSES, ALLOWED_LABELS, TrafficAnalytics
from detect_video import ALLOWED_VIDEO_EXTENSIONS, ensure_openvino_model
from emergency_detector import IouTracker, LightBlinkDetector, draw_vehicle, _own_car
from json_exporter import build_frame_json
from pipeline import EmergencyPipeline

Gst.init(None)


def resolve_openvino_device(requested: str) -> str:
    """Dobiera dostępne urządzenie OpenVINO (GPU / NPU / CPU) wewnątrz kontenera."""
    available = ov.Core().available_devices
    req = requested.upper()

    if req == "AUTO":
        return "GPU" if any(d.startswith("GPU") for d in available) else "CPU"
    if req != "CPU" and not any(d.split(".")[0] == req for d in available):
        print(f"Uwaga: urządzenie {req} niedostępne (jest: {available}), przełączam na CPU.")
        return "CPU"
    return req


def build_video_encoder_branch(output_path: Path) -> str:
    """Buduje gałąź zapisu wideo MP4 zgodną z dostępnymi wtyczkami GStreamer."""
    if Gst.ElementFactory.find("x264enc") is not None:
        enc = "x264enc tune=zerolatency speed-preset=ultrafast"
    elif Gst.ElementFactory.find("avenc_mpeg4") is not None:
        enc = "avenc_mpeg4"
    else:
        raise RuntimeError("Brak kodeka x264enc lub avenc_mpeg4 w środowisku GStreamer.")

    return f"queue ! videoconvert ! {enc} ! mp4mux ! filesink location={output_path} sync=false"


class DLStreamerEmergencyApp:
    """Potok Intel DL Streamer: decodebin3 -> gvadetect -> gvatrack -> LightBlinkDetector -> HUD/JSON."""

    def __init__(
        self,
        source: str,
        model_xml: Path | None = None,
        device: str = config.OPENVINO_DEVICE,
        threshold: float | None = None,
        grid: tuple[int, int] = tuple(config.GRID_SIZE),
        output_path: Path | None = None,
        json_path: Path | None = None,
        no_json: bool = False,
        no_show: bool = False,
        realtime: bool = False,
        max_frames: int = 0,
    ):
        resolved_model = model_xml or ensure_openvino_model()
        if not resolved_model.is_file():
            raise FileNotFoundError(f"Nie znaleziono modelu OpenVINO: {resolved_model}")

        self.device = resolve_openvino_device(device)
        self.conf_threshold = threshold if threshold is not None else config.BASE_CONF_THRESHOLD
        self.grid = tuple(grid)
        self.no_show = no_show
        self.realtime = realtime
        self.max_frames = max_frames

        self.analytics = TrafficAnalytics()
        self.analyzer: LightBlinkDetector | None = None
        self.pipeline: EmergencyPipeline | None = None
        self.iou_tracker: IouTracker | None = None
        self.fps = 30.0

        self.frame_no = 0
        self.prev_confirmed: set[int] = set()
        self.confirmed_log: dict[int, tuple[int, float]] = {}
        self.t_start: float | None = None
        self.t_prev: float | None = None
        self.smooth_fps = 0.0
        self._stop_requested = False

        # Plik JSONL (identyczny schemat jak w main.py)
        self.json_file = None
        if not no_json and config.ENABLE_JSON_OUTPUT and config.SAVE_JSON_TO_FILE:
            out_json = json_path or config.OUTPUT_JSON_PATH
            self.json_file = open(out_json, "w", encoding="utf-8", buffering=1)

        # Źródło wideo (wymuszamy format BGRx / BGR przed gvadetect, aby Python miał bezpośredni dostęp do BGR)
        if source.isdigit():
            src_elem = f"v4l2src device=/dev/video{source} ! videoconvert ! video/x-raw,format=BGR"
        else:
            video_file = Path(source)
            if not video_file.is_file() or video_file.suffix.lower() not in ALLOWED_VIDEO_EXTENSIONS:
                raise FileNotFoundError(
                    f"Nieprawidłowy plik wideo: {source} (dozwolone: {sorted(ALLOWED_VIDEO_EXTENSIONS)})"
                )
            src_elem = f"filesrc location={video_file} ! decodebin3 ! videoconvert ! video/x-raw,format=BGR"

        sync_flag = "true" if realtime else "false"
        display_sink = f"fakesink sync={sync_flag}" if no_show else f"videoconvert ! autovideosink sync={sync_flag}"

        if output_path is not None:
            record_branch = build_video_encoder_branch(output_path)
            sink_pipeline = (
                f"tee name=t "
                f"t. ! queue ! {display_sink} "
                f"t. ! {record_branch}"
            )
        else:
            sink_pipeline = display_sink

        # gvadetect + gvatrack; rysowanie wykonujemy w Pythonie (draw_vehicle + HUD) identycznie jak w cv2
        pipeline_str = (
            f"{src_elem} ! "
            f"gvadetect name=detector model={resolved_model} device={self.device} threshold={self.conf_threshold} ! "
            f"gvatrack name=tracker tracking-type=short-term-imageless ! "
            f"{sink_pipeline}"
        )

        print(f"Źródło (DL Streamer): {source} | urządzenie: {self.device} | siatka: {self.grid}")
        self.gst_pipeline = Gst.parse_launch(pipeline_str)

        tracker_elem = self.gst_pipeline.get_by_name("tracker")
        if tracker_elem is None:
            raise RuntimeError("Nie udało się zainicjalizować elementu gvatrack.")
        src_pad = tracker_elem.get_static_pad("src")
        src_pad.add_probe(Gst.PadProbeType.BUFFER, self._on_frame_probe)

    def _init_logic_from_caps(self, video_info) -> None:
        """Leniwa inicjalizacja analizatora świateł po odczytaniu realnego FPS ze strumienia."""
        if self.pipeline is not None:
            return
        fps_n = getattr(video_info, "fps_n", 30)
        fps_d = getattr(video_info, "fps_d", 1)
        if fps_n > 0 and fps_d > 0:
            self.fps = fps_n / fps_d

        self.analyzer = LightBlinkDetector(
            fps=self.fps,
            window_seconds=config.WINDOW_SECONDS,
            grid=self.grid,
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
        self.pipeline = EmergencyPipeline(
            analyzer=self.analyzer,
            fps=self.fps,
            decay=config.DECAY_RATE,
            l_min=config.EVIDENCE_MIN,
            l_max=config.EVIDENCE_MAX,
            on_thr=config.CONFIRMED_ON_THRESHOLD,
            off_thr=config.CONFIRMED_OFF_THRESHOLD,
            assess_every=config.ASSESS_EVERY_N_FRAMES,
            prior=config.PRIOR_EMERGENCY_PROB,
        )
        self.iou_tracker = IouTracker(max_missing=max(3, int(self.fps / 3)), smooth=0.3)

    def _draw_hud(self, frame: np.ndarray, n_visible: int, emergency: bool) -> None:
        h = frame.shape[0]
        hud_text = (
            f"Backend: DLStreamer | Device: {self.device} | "
            f"FPS: {self.smooth_fps:.1f} | Pojazdy: {n_visible}"
        )
        (tw, _), _ = cv2.getTextSize(hud_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (10, 10), (26 + tw, 44), (20, 20, 20), -1)
        cv2.putText(frame, hud_text, (18, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 180), 2)

        if emergency:
            cv2.rectangle(frame, (10, h - 50), (330, h - 10), (0, 0, 200), -1)
            cv2.putText(
                frame,
                "POJAZD UPRZYWILEJOWANY",
                (18, h - 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

    def _on_frame_probe(self, pad, info):
        if self._stop_requested:
            return Gst.PadProbeReturn.OK

        now = time.perf_counter()
        if self.t_start is None:
            self.t_start = self.t_prev = now

        with gstgva.util.GST_PAD_PROBE_INFO_BUFFER(info) as buffer:
            caps = pad.get_current_caps()
            gva_frame = gstgva.VideoFrame(buffer, caps)
            vinfo = gva_frame.video_info()
            self._init_logic_from_caps(vinfo)

            H, W = vinfo.height, vinfo.width

            # 1. Wyciągamy tablicę NumPy BGR bez dodatkowego kopiowania z bufora GStreamer
            with gva_frame.data() as raw_frame:
                frame = raw_frame.reshape((H, W, 3))

                # 2. Pobieramy detekcje z gvadetect + gvatrack
                detections: list[dict] = []
                raw_boxes: list[tuple[float, float, float, float]] = []

                for roi in gva_frame.regions():
                    cid = roi.label_id()
                    if cid not in ALLOWED_CLASSES:
                        mapped_id = ALLOWED_LABELS.get((roi.label() or "").lower())
                        if mapped_id is None:
                            continue
                        cid = mapped_id

                    rect = roi.rect()
                    x1, y1 = float(rect.x), float(rect.y)
                    x2, y2 = float(rect.x + rect.w), float(rect.y + rect.h)

                    if _own_car(x1, y1, x2, y2, W, H):
                        continue

                    raw_boxes.append((x1, y1, x2, y2))
                    detections.append(
                        {
                            "track_id": roi.object_id(),
                            "class_id": cid,
                            "bbox": (int(x1), int(y1), int(x2), int(y2)),
                            "confidence": roi.confidence(),
                        }
                    )

                self.analytics.update(detections)
                tracked_boxes = self.iou_tracker.update(raw_boxes)

                # 3. Analiza stroboskopowa i histereza (identyczna jak w main.py)
                vehicles = self.pipeline.process(frame, list(tracked_boxes.items()))
                visible = [v for v in vehicles if v.last_seen == self.pipeline.frame_idx - 1]
                confirmed = [v for v in visible if v.state == "CONFIRMED"]

                # 4. Zdarzenia w konsoli
                ids = {v.track_id for v in confirmed}
                for v in confirmed:
                    first, best = self.confirmed_log.get(v.track_id, (self.frame_no, 0.0))
                    self.confirmed_log[v.track_id] = (first, max(best, v.confidence))
                    if v.track_id not in self.prev_confirmed:
                        print(
                            f"[klatka {self.frame_no}, {self.frame_no / self.fps:.1f}s] "
                            f"UPRZYWILEJOWANY #{v.track_id} pewność {v.confidence:.0%}"
                        )
                for tid in self.prev_confirmed - ids:
                    print(f"[klatka {self.frame_no}, {self.frame_no / self.fps:.1f}s] koniec sygnału #{tid}")
                self.prev_confirmed = ids

                # 5. Zapis JSONL
                if self.json_file is not None:
                    compact = json.dumps(
                        json.loads(build_frame_json(self.frame_no, visible)),
                        separators=(",", ":"),
                    )
                    self.json_file.write(compact + "\n")

                # 6. Rysowanie ramek i HUD bezpośrednio w buforze klatki (trafia do MP4 i okna)
                t_now = time.perf_counter()
                inst_fps = 1.0 / max(1e-6, t_now - self.t_prev)
                self.smooth_fps = inst_fps if not self.smooth_fps else (0.9 * self.smooth_fps + 0.1 * inst_fps)
                self.t_prev = t_now

                for v in visible:
                    draw_vehicle(frame, v, None)
                self._draw_hud(frame, len(visible), bool(confirmed))

        self.frame_no += 1
        if self.max_frames and self.frame_no >= self.max_frames:
            self._stop_requested = True
            self.gst_pipeline.send_event(Gst.Event.new_eos())

        return Gst.PadProbeReturn.OK

    def run(self) -> None:
        loop = GLib.MainLoop()
        bus = self.gst_pipeline.get_bus()
        bus.add_signal_watch()

        def on_message(_bus, message):
            t = message.type
            if t == Gst.MessageType.EOS:
                loop.quit()
            elif t == Gst.MessageType.ERROR:
                err, debug = message.parse_error()
                print(f"Błąd GStreamer: {err} ({debug})", file=sys.stderr)
                loop.quit()

        bus.connect("message", on_message)
        self.gst_pipeline.set_state(Gst.State.PLAYING)
        try:
            loop.run()
        except KeyboardInterrupt:
            pass
        finally:
            self.gst_pipeline.set_state(Gst.State.NULL)
            if self.json_file is not None:
                self.json_file.close()

        elapsed = (time.perf_counter() - self.t_start) if self.t_start else 0.0
        if elapsed and self.frame_no > 0:
            print(
                f"\n[DL Streamer] Przetworzono {self.frame_no} klatek w {elapsed:.1f}s "
                f"({self.frame_no / elapsed:.1f} FPS)."
            )
        else:
            print("\nBrak klatek.")


def run_from_args(args) -> None:
    """Adapter umożliwiający wywołanie z poziomu main.py."""
    app = DLStreamerEmergencyApp(
        source=args.source,
        model_xml=getattr(args, "model", None),
        device=args.device,
        threshold=args.conf,
        grid=tuple(args.grid),
        output_path=args.output,
        json_path=args.json,
        no_json=args.no_json,
        no_show=args.no_show,
        realtime=args.realtime,
        max_frames=args.max_frames,
    )
    app.run()


def main():
    parser = argparse.ArgumentParser(description="Intel DL Streamer - Detekcja pojazdów uprzywilejowanych")
    parser.add_argument("source", help="Ścieżka do pliku wideo lub indeks kamery (np. 0)")
    parser.add_argument("-m", "--model", type=Path, default=None, help="Ścieżka do pliku .xml modelu OpenVINO")
    parser.add_argument("-d", "--device", default=config.OPENVINO_DEVICE, help="Urządzenie: AUTO / GPU / CPU / NPU")
    parser.add_argument("-c", "--conf", type=float, default=None, help="Próg pewności detekcji")
    parser.add_argument("--grid", type=int, nargs=2, default=list(config.GRID_SIZE), metavar=("WIERSZE", "KOLUMNY"))
    parser.add_argument("-o", "--output", type=Path, default=None, help="Zapis podglądu do pliku .mp4")
    parser.add_argument("--json", type=Path, default=None, help="Plik JSONL (domyślnie config.OUTPUT_JSON_PATH)")
    parser.add_argument("--no-json", action="store_true", help="Bez zapisu JSON")
    parser.add_argument("--no-show", action="store_true", help="Bez okna podglądu")
    parser.add_argument("--realtime", action="store_true", help="Odtwarzanie w tempie nagrania")
    parser.add_argument("--max-frames", type=int, default=0, help="Zatrzymaj po N klatkach")
    args = parser.parse_args()

    try:
        run_from_args(args)
    except (FileNotFoundError, RuntimeError) as err:
        print(f"Błąd: {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()