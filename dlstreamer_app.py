import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import openvino as ov

try:
    # noinspection PyUnresolvedReferences
    import gi  # type: ignore[import-not-found]

    gi.require_version("Gst", "1.0")
    # noinspection PyUnresolvedReferences
    from gi.repository import GLib, Gst  # type: ignore[import-not-found]  # noqa: E402
    # noinspection PyUnresolvedReferences
    import gstgva  # type: ignore[import-not-found]  # noqa: E402

    Gst.init(None)
    DLSTREAMER_AVAILABLE = True
    _DLSTREAMER_IMPORT_ERROR: Exception | None = None
except Exception as exc:  # pragma: no cover - zależne od środowiska Intel DL Streamer
    GLib = None  # type: ignore[assignment]
    Gst = None  # type: ignore[assignment]
    gstgva = None  # type: ignore[assignment]
    DLSTREAMER_AVAILABLE = False
    _DLSTREAMER_IMPORT_ERROR = exc

import config  # noqa: E402
from analytics import ALLOWED_CLASSES, ALLOWED_LABELS, TrafficAnalytics  # noqa: E402
from emergency_detector import (  # noqa: E402
    IouTracker,
    LightBlinkDetector,
    draw_hud,
    draw_vehicle,
    team_boxes,
)
from json_exporter import build_frame_json  # noqa: E402
from pipeline import EmergencyPipeline  # noqa: E402

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}

DL_ALLOWED_CLASSES: dict[int, str] = dict(ALLOWED_CLASSES)
DL_ALLOWED_LABELS: dict[str, int] = dict(ALLOWED_LABELS)


def ensure_openvino_model(model_xml: Path = config.MODEL_XML) -> Path:
    """Pobiera i eksportuje model YOLO26 do OpenVINO IR (.xml/.bin), jeśli jeszcze nie istnieje."""
    if model_xml.is_file():
        return model_xml

    print(f"Brak modelu {model_xml} — pobieranie i konwersja do formatu OpenVINO...")
    from ultralytics import YOLO

    model = YOLO(config.MODEL_NAME)
    model.export(format="openvino", imgsz=config.INPUT_SIZE[0], half=True)
    if not model_xml.is_file():
        raise FileNotFoundError(f"Nie udało się wygenerować modelu OpenVINO: {model_xml}")
    return model_xml


def resolve_openvino_device(requested: str) -> str:
    """Dobiera dostępne urządzenie OpenVINO (GPU / NPU / CPU) — spójnie z detect_video.py."""
    available = ov.Core().available_devices
    req = requested.upper()

    if req == "AUTO":
        if any(d.startswith("NPU") for d in available):
            return "NPU"
        return "GPU" if any(d.startswith("GPU") for d in available) else "CPU"
    if req == "GPU" and not any(d.startswith("GPU") for d in available):
        print("Uwaga: Nie wykryto Intel GPU, przełączam na CPU.")
        return "CPU"
    if req == "NPU" and not any(d.startswith("NPU") for d in available):
        fallback = "GPU" if any(d.startswith("GPU") for d in available) else "CPU"
        print(f"Uwaga: Nie wykryto Intel NPU, przełączam na {fallback}.")
        return fallback
    return req


def build_video_encoder_branch(output_path: Path) -> str:
    """Buduje gałąź zapisu wideo MP4 zgodną z dostępnymi wtyczkami GStreamer."""
    if Gst.ElementFactory.find("x264enc") is not None:
        enc = "x264enc tune=zerolatency speed-preset=ultrafast"
    elif Gst.ElementFactory.find("avenc_mpeg4") is not None:
        enc = "avenc_mpeg4"
    else:
        raise RuntimeError("Brak kodeka x264enc lub avenc_mpeg4 w środowisku GStreamer.")

    return f'queue ! videoconvert ! {enc} ! mp4mux ! filesink location="{output_path}" sync=false'


def _extract_fps_from_caps(caps) -> float:
    """Odczytuje FPS strumienia z GstCaps (domyślnie 30.0)."""
    if caps is not None and caps.get_size() > 0:
        structure = caps.get_structure(0)
        ok, num, denom = structure.get_fraction("framerate")
        if ok and denom > 0 and num > 0:
            return float(num) / float(denom)
    return 30.0


class DLStreamerVehicleDetector:
    """Potok detekcji pojazdów i sygnałów uprzywilejowanych oparty o Intel DL Streamer."""

    def __init__(
        self,
        source: str,
        model_xml: Path = config.MODEL_XML,
        device: str = config.OPENVINO_DEVICE,
        conf_threshold: float | None = None,
        grid: tuple[int, int] = config.GRID_SIZE,
        output_path: Path | None = None,
        json_path: Path | None = None,
        no_json: bool = False,
        no_show: bool = False,
        realtime: bool = False,
        max_frames: int = 0,
    ):
        if not DLSTREAMER_AVAILABLE:
            raise RuntimeError(
                "Intel DL Streamer (gi / gstgva) nie jest dostępny w tym środowisku."
            ) from _DLSTREAMER_IMPORT_ERROR

        resolved_model = ensure_openvino_model(model_xml)
        self.source = source
        self.device = resolve_openvino_device(device)
        self.night_mode_on = conf_threshold is None
        self.base_conf = conf_threshold if conf_threshold is not None else config.BASE_CONF_THRESHOLD
        self.conf_threshold = self.base_conf
        self.grid = tuple(grid)
        self.output_path = output_path
        self.no_show = no_show
        self.realtime = realtime
        self.max_frames = max_frames

        # Atrybut kompatybilności dla emergency_detector.team_boxes()
        self.tracker = SimpleNamespace(tracks={})
        self.analytics = TrafficAnalytics()

        # Komponenty analizy świateł inicjalizowane po odczytaniu rzeczywistego FPS z caps
        self.fps: float = 30.0
        self.analyzer: LightBlinkDetector | None = None
        self.emergency_pipeline: EmergencyPipeline | None = None
        self.iou_tracker: IouTracker | None = None

        self.frame_idx = 0
        self._eos_sent = False
        self._t_start: float | None = None
        self._prev_time = time.perf_counter()
        self.smooth_fps = 0.0
        self.prev_confirmed: set[int] = set()
        self.confirmed_log: dict[int, tuple[int, float]] = {}

        self.json_file = None
        if not no_json and config.ENABLE_JSON_OUTPUT and config.SAVE_JSON_TO_FILE:
            target_json = json_path or config.OUTPUT_JSON_PATH
            self.json_file = open(target_json, "w", encoding="utf-8", buffering=1)

        has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        if not self.no_show and not has_display:
            print("Uwaga: Brak ekranu (DISPLAY) — przełączam na tryb bez okna (--no-show).")
            self.no_show = True

        if source.isdigit():
            self.is_live = True
            src_elem = f"v4l2src device=/dev/video{source} ! videoconvert"
        else:
            self.is_live = False
            video_file = Path(source)
            if not video_file.is_file() or video_file.suffix.lower() not in ALLOWED_VIDEO_EXTENSIONS:
                raise FileNotFoundError(
                    f"Nie znaleziono lub nieprawidłowy plik wideo: {source} "
                    f"(dozwolone: {sorted(ALLOWED_VIDEO_EXTENSIONS)})"
                )
            src_elem = f'filesrc location="{video_file}" ! decodebin3'

        sync_mode = "true" if self.realtime else "false"
        display_sink = (
            f"fakesink sync={sync_mode}"
            if self.no_show
            else f"videoconvert ! autovideosink sync={sync_mode}"
        )

        if self.output_path is not None:
            record_branch = build_video_encoder_branch(self.output_path)
            sink_pipeline = (
                f"tee name=t "
                f"t. ! queue ! {display_sink} "
                f"t. ! {record_branch}"
            )
        else:
            sink_pipeline = display_sink

        # Konwertujemy do BGR przed sondą (tapem), aby LightBlinkDetector dostał czyste klatki BGR,
        # a draw_vehicle / draw_hud rysowały ramki bezpośrednio na buforze wyjściowym GStreamer.
        pipeline_str = (
            f"{src_elem} ! "
            f"gvadetect name=detector model={resolved_model} device={self.device} threshold={self.conf_threshold} ! "
            f"gvatrack name=tracker tracking-type=short-term-imageless ! "
            f"videoconvert ! video/x-raw,format=BGR ! "
            f"identity name=emergency_tap ! "
            f"{sink_pipeline}"
        )

        print(
            f"Kompilacja modelu w Intel DL Streamer na urządzeniu: {self.device} "
            f"(conf={self.conf_threshold}, siatka={self.grid})..."
        )
        self.pipeline = Gst.parse_launch(pipeline_str)
        self.detector_elem = self.pipeline.get_by_name("detector")

        tap = self.pipeline.get_by_name("emergency_tap")
        if tap is None:
            raise RuntimeError("Nie udało się zainicjalizować punktu analizy emergency_tap.")
        src_pad = tap.get_static_pad("src")
        src_pad.add_probe(Gst.PadProbeType.BUFFER, self._on_frame_probe)

    def _init_emergency_components(self, fps: float) -> None:
        self.fps = fps
        self.analyzer = LightBlinkDetector(
            fps=fps,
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
        self.emergency_pipeline = EmergencyPipeline(
            analyzer=self.analyzer,
            fps=fps,
            decay=config.DECAY_RATE,
            l_min=config.EVIDENCE_MIN,
            l_max=config.EVIDENCE_MAX,
            on_thr=config.CONFIRMED_ON_THRESHOLD,
            off_thr=config.CONFIRMED_OFF_THRESHOLD,
            assess_every=config.ASSESS_EVERY_N_FRAMES,
            prior=config.PRIOR_EMERGENCY_PROB,
        )
        self.iou_tracker = IouTracker(max_missing=max(3, int(fps / 3)), smooth=0.3)
        print(
            f"Źródło: {self.source} ({fps:.1f} FPS, {'kamera' if self.is_live else 'plik'}) | "
            f"potok: DL Streamer | urządzenie: {self.device} | siatka: {self.grid}"
        )

    def _on_frame_probe(self, pad, info):
        if self.max_frames and self.frame_idx >= self.max_frames:
            if not self._eos_sent:
                self._eos_sent = True
                self.pipeline.send_event(Gst.Event.new_eos())
            return Gst.PadProbeReturn.DROP

        buffer = info.get_buffer()
        if buffer is None:
            return Gst.PadProbeReturn.OK

        if not buffer.is_writable():
            buffer = buffer.make_writable()
            info.set_buffer(buffer)

        caps = pad.get_current_caps()
        if self.emergency_pipeline is None:
            self._init_emergency_components(_extract_fps_from_caps(caps))

        now = time.perf_counter()
        if self._t_start is None:
            self._t_start = self._prev_time = now

        # Dla kamery na żywo uzupełniamy luki czasowe, aby częstotliwość błysków (Hz) była dokładna
        if self.is_live and self.emergency_pipeline is not None:
            gap = int((now - self._t_start) * self.fps) - self.emergency_pipeline.frame_idx
            if gap >= 1:
                self.emergency_pipeline.hold(min(gap, int(self.fps)))

        gva_frame = gstgva.VideoFrame(buffer, caps)

        detections: list[dict] = []
        for roi in gva_frame.regions():
            cid = roi.label_id()
            if cid not in DL_ALLOWED_CLASSES:
                mapped_id = DL_ALLOWED_LABELS.get((roi.label() or "").lower())
                if mapped_id is None:
                    continue
                cid = mapped_id

            rect = roi.rect()
            detections.append(
                {
                    "track_id": roi.object_id(),
                    "class_id": cid,
                    "bbox": (rect.x, rect.y, rect.x + rect.w, rect.y + rect.h),
                    "confidence": roi.confidence(),
                }
            )

        with gva_frame.data() as mat:
            bgr_frame = np.asarray(mat)

            # Tryb nocny: dynamiczna aktualizacja progu gvadetect co 15 klatek
            if self.night_mode_on and self.frame_idx % 15 == 0 and self.detector_elem is not None:
                gray = cv2.cvtColor(cv2.resize(bgr_frame, (64, 36)), cv2.COLOR_BGR2GRAY)
                night = float(gray.mean()) < config.NIGHT_BRIGHTNESS_LIMIT
                target_conf = config.NIGHT_CONF_THRESHOLD if night else self.base_conf
                if target_conf != self.conf_threshold:
                    self.conf_threshold = target_conf
                    self.detector_elem.set_property("threshold", float(target_conf))

            # 1) statystyki klas  2) filtracja maski własnego auta + stabilne ID  3) analiza świateł
            stats = self.analytics.update(detections)
            boxes = team_boxes(stats, self, self.iou_tracker, bgr_frame.shape)
            vehicles = self.emergency_pipeline.process(bgr_frame, list(boxes.items()))
            visible = [v for v in vehicles if v.last_seen == self.emergency_pipeline.frame_idx - 1]
            confirmed = [v for v in visible if v.state == "CONFIRMED"]

            # Zdarzenia w konsoli
            ids = {v.track_id for v in confirmed}
            for v in confirmed:
                first, best = self.confirmed_log.get(v.track_id, (self.frame_idx, 0.0))
                self.confirmed_log[v.track_id] = (first, max(best, v.confidence))
                if v.track_id not in self.prev_confirmed:
                    print(
                        f"[klatka {self.frame_idx}, {self.frame_idx / self.fps:.1f}s] "
                        f"UPRZYWILEJOWANY #{v.track_id} pewność {v.confidence:.0%}"
                    )
            for tid in self.prev_confirmed - ids:
                print(
                    f"[klatka {self.frame_idx}, {self.frame_idx / self.fps:.1f}s] "
                    f"koniec sygnału #{tid}"
                )
            self.prev_confirmed = ids

            # Zapis JSONL
            if self.json_file is not None:
                compact = json.dumps(
                    json.loads(build_frame_json(self.frame_idx, visible)),
                    separators=(",", ":"),
                )
                self.json_file.write(compact + "\n")

            inst_fps = 1.0 / max(1e-6, now - self._prev_time)
            self.smooth_fps = (
                inst_fps if self.smooth_fps == 0.0 else (0.9 * self.smooth_fps + 0.1 * inst_fps)
            )
            self._prev_time = now

            # Rysowanie ramek i HUD bezpośrednio na buforze wideo GStreamer
            if self.output_path is not None or not self.no_show:
                for v in visible:
                    draw_vehicle(bgr_frame, v, None)
                draw_hud(
                    bgr_frame,
                    f"DL:{self.device}",
                    self.smooth_fps,
                    len(visible),
                    bool(confirmed),
                )

        self.frame_idx += 1
        return Gst.PadProbeReturn.OK

    def run(self) -> None:
        loop = GLib.MainLoop()
        bus = self.pipeline.get_bus()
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
        self.pipeline.set_state(Gst.State.PLAYING)
        try:
            loop.run()
        except KeyboardInterrupt:
            pass
        finally:
            self.pipeline.set_state(Gst.State.NULL)
            if self.json_file is not None:
                self.json_file.close()

        elapsed = (time.perf_counter() - self._t_start) if self._t_start else 0.0
        print(
            f"\nPrzetworzono {self.frame_idx} klatek w {elapsed:.1f}s "
            f"({self.frame_idx / elapsed:.1f} FPS)."
            if elapsed
            else "\nBrak klatek."
        )
        if self.confirmed_log:
            print("Pojazdy uprzywilejowane:")
            for tid, (first, best) in sorted(self.confirmed_log.items()):
                print(f"  #{tid}: od klatki {first} ({first / self.fps:.1f}s), max pewność {best:.0%}")
        else:
            print("Nie wykryto pojazdów uprzywilejowanych.")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Detekcja pojazdów uprzywilejowanych (Intel DL Streamer)."
    )
    parser.add_argument("source", type=str, help="Ścieżka do pliku wideo lub '0' dla kamery")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Opcjonalny zapis wideo .mp4")
    parser.add_argument(
        "-c",
        "--conf",
        type=float,
        default=None,
        help="Próg pewności detekcji; jawna wartość wyłącza tryb nocny",
    )
    parser.add_argument(
        "-d",
        "--device",
        type=str,
        default=config.OPENVINO_DEVICE,
        help="Urządzenie OpenVINO: GPU, CPU, NPU, AUTO",
    )
    parser.add_argument(
        "-m",
        "--model",
        type=Path,
        default=config.MODEL_XML,
        help="Ścieżka do pliku .xml modelu OpenVINO",
    )
    parser.add_argument(
        "--grid",
        type=int,
        nargs=2,
        default=list(config.GRID_SIZE),
        metavar=("WIERSZE", "KOLUMNY"),
        help="Siatka analizy świateł",
    )
    parser.add_argument("--json", type=Path, help="Plik JSONL (domyślnie config.OUTPUT_JSON_PATH)")
    parser.add_argument("--no-json", action="store_true", help="Bez zapisu JSON")
    parser.add_argument("--no-show", action="store_true", help="Nie wyświetlaj okna podglądu")
    parser.add_argument("--realtime", action="store_true", help="Odtwarzanie w tempie nagrania")
    parser.add_argument("--max-frames", type=int, default=0, help="Zatrzymaj po N klatkach")
    args = parser.parse_args(argv)

    try:
        app = DLStreamerVehicleDetector(
            source=args.source,
            model_xml=args.model,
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
        print(f"Błąd: {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()