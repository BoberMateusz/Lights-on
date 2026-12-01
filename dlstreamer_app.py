import argparse
import os
import sys
import time
from pathlib import Path

# noinspection PyUnresolvedReferences
import gi  # type: ignore[import-not-found]
import openvino as ov

gi.require_version("Gst", "1.0")
# noinspection PyUnresolvedReferences
from gi.repository import GLib, Gst  # type: ignore[import-not-found]  # noqa: E402
# noinspection PyUnresolvedReferences
import gstgva  # type: ignore[import-not-found]  # noqa: E402

from analytics import ALLOWED_CLASSES, ALLOWED_LABELS, TrafficAnalytics  # noqa: E402

Gst.init(None)

MODEL_DIR = Path("yolo26n_openvino_model")
MODEL_XML = MODEL_DIR / "yolo26n.xml"

# Rozszerzamy słownik klas o autobus (5), który w YOLO często odpowiada dużym ambulansom/wozom strażackim
DL_ALLOWED_CLASSES: dict[int, str] = {**ALLOWED_CLASSES, 5: "Autobus"}
DL_ALLOWED_LABELS: dict[str, int] = {**ALLOWED_LABELS, "bus": 5}


def ensure_openvino_model(model_xml: Path = MODEL_XML) -> Path:
    """Pobiera i eksportuje model YOLO26n do OpenVINO IR (.xml/.bin), jeśli jeszcze nie istnieje."""
    if model_xml.is_file():
        return model_xml

    print(f"Brak modelu {model_xml} — pobieranie i konwersja do formatu OpenVINO...")
    from ultralytics import YOLO

    model = YOLO("yolo26n.pt")
    model.export(format="openvino", imgsz=640, half=True)
    if not model_xml.is_file():
        raise FileNotFoundError(f"Nie udało się wygenerować modelu OpenVINO: {model_xml}")
    return model_xml


def resolve_openvino_device(requested: str) -> str:
    """Dobiera dostępne urządzenie OpenVINO (GPU / NPU / CPU) — identyczna logika jak w detect_video.py."""
    available = ov.Core().available_devices
    req = requested.upper()

    if req == "AUTO":
        if "NPU" in available:
            return "NPU"
        return "GPU" if "GPU" in available else "CPU"
    if req == "GPU" and "GPU" not in available:
        print("Uwaga: Nie wykryto Intel GPU, przełączam na CPU.")
        return "CPU"
    if req == "NPU" and "NPU" not in available:
        fallback = "GPU" if "GPU" in available else "CPU"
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

    return f"queue ! videoconvert ! {enc} ! mp4mux ! filesink location={output_path} sync=false"


class DLStreamerVehicleDetector:
    """Odpowiednik VehicleDetector z detect_video.py oparty o potok Intel DL Streamer."""

    def __init__(
        self,
        source: str,
        model_xml: Path = MODEL_XML,
        device: str = "GPU",
        conf_threshold: float = 0.45,
        output_path: Path | None = None,
        no_show: bool = False,
    ):
        resolved_model = ensure_openvino_model(model_xml)
        self.device = resolve_openvino_device(device)
        self.conf_threshold = conf_threshold
        self.analytics = TrafficAnalytics()
        self.frame_idx = 0
        self._prev_time = time.perf_counter()
        self.smooth_fps = 0.0

        has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        if not no_show and not has_display:
            print("Uwaga: Brak ekranu (DISPLAY) — przełączam na tryb bez okna (--no-show).")
            no_show = True

        if source.isdigit():
            src_elem = f"v4l2src device=/dev/video{source} ! videoconvert"
        else:
            video_file = Path(source)
            if not video_file.is_file():
                raise FileNotFoundError(f"Nie znaleziono pliku wideo: {source}")
            src_elem = f"filesrc location={video_file} ! decodebin3"

        display_sink = "fakesink sync=false" if no_show else "videoconvert ! autovideosink sync=false"

        if output_path is not None:
            record_branch = build_video_encoder_branch(output_path)
            sink_pipeline = (
                f"tee name=t "
                f"t. ! queue ! {display_sink} "
                f"t. ! {record_branch}"
            )
        else:
            sink_pipeline = display_sink

        pipeline_str = (
            f"{src_elem} ! "
            f"gvadetect name=detector model={resolved_model} device={self.device} threshold={self.conf_threshold} ! "
            f"gvatrack name=tracker tracking-type=short-term-imageless ! "
            f"gvawatermark ! "
            f"gvafpscounter ! "
            f"{sink_pipeline}"
        )

        print(f"Kompilacja modelu YOLO26n w DL Streamer na urządzeniu: {self.device} (conf={self.conf_threshold})...")
        self.pipeline = Gst.parse_launch(pipeline_str)

        tracker = self.pipeline.get_by_name("tracker")
        if tracker is None:
            raise RuntimeError("Nie udało się zainicjalizować elementu gvatrack.")
        src_pad = tracker.get_static_pad("src")
        src_pad.add_probe(Gst.PadProbeType.BUFFER, self._on_frame_probe)

    def _on_frame_probe(self, pad, info):
        with gstgva.util.GST_PAD_PROBE_INFO_BUFFER(info) as buffer:
            caps = pad.get_current_caps()
            frame = gstgva.VideoFrame(buffer, caps)

            detections: list[dict] = []
            to_remove = []

            for roi in frame.regions():
                cid = roi.label_id()
                if cid not in DL_ALLOWED_CLASSES:
                    mapped_id = DL_ALLOWED_LABELS.get((roi.label() or "").lower())
                    if mapped_id is None:
                        to_remove.append(roi)
                        continue
                    cid = mapped_id

                rect = roi.rect()
                tid = roi.object_id()
                conf = roi.confidence()

                # Dla klasy 'bus' mapujemy tymczasowo na 7 ('Ciezarowka') w TrafficAnalytics
                analytics_cid = 7 if cid == 5 else cid
                detections.append(
                    {
                        "track_id": tid,
                        "class_id": analytics_cid,
                        "bbox": (rect.x, rect.y, rect.x + rect.w, rect.y + rect.h),
                        "confidence": conf,
                    }
                )

            # Usuwamy inne klasy COCO (np. pieszych), aby gvawatermark rysował wyłącznie pojazdy
            for roi in to_remove:
                frame.remove_region(roi)

            stats = self.analytics.update(detections)
            self.frame_idx += 1

            now = time.perf_counter()
            inst_fps = 1.0 / max(1e-6, now - self._prev_time)
            self.smooth_fps = inst_fps if self.smooth_fps == 0.0 else (0.9 * self.smooth_fps + 0.1 * inst_fps)
            self._prev_time = now

            if self.frame_idx % 30 == 0:
                print(
                    f"[Klatka {self.frame_idx}] Device: {self.device} | FPS: {self.smooth_fps:.1f} | "
                    f"Pojazdy: {stats['active_count']} (Unikalne: {stats['unique_seen']})"
                )

        return Gst.PadProbeReturn.OK

    def run(self):
        loop = GLib.MainLoop()
        bus = self.pipeline.get_bus()
        bus.add_signal_watch()

        def on_message(_bus, message):
            t = message.type
            if t == Gst.MessageType.EOS:
                print(
                    f"Zakończono ({self.frame_idx} klatek). "
                    f"Suma unikalnych pojazdów: {len(self.analytics.unique_ids)}"
                )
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


def main():
    parser = argparse.ArgumentParser(description="Wykrywanie pojazdów w wideo MP4 (Intel DL Streamer).")
    parser.add_argument("source", type=str, help="Ścieżka do pliku .mp4 lub '0' dla kamery")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Opcjonalny zapis wideo .mp4")
    parser.add_argument("-c", "--conf", type=float, default=0.45, help="Próg pewności (domyślnie: 0.45)")
    parser.add_argument("-d", "--device", type=str, default="GPU", help="Urządzenie: GPU, CPU, NPU, AUTO")
    parser.add_argument(
        "-m",
        "--model",
        type=Path,
        default=MODEL_XML,
        help="Ścieżka do pliku .xml modelu OpenVINO (domyślnie: yolo26n_openvino_model/yolo26n.xml)",
    )
    parser.add_argument("--no-show", action="store_true", help="Nie wyświetlaj okna podglądu")
    args = parser.parse_args()

    try:
        app = DLStreamerVehicleDetector(
            source=args.source,
            model_xml=args.model,
            device=args.device,
            conf_threshold=args.conf,
            output_path=args.output,
            no_show=args.no_show,
        )
        app.run()
    except (FileNotFoundError, RuntimeError) as err:
        print(f"Błąd: {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()