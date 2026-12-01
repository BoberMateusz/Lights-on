import argparse
import sys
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


def resolve_openvino_device(requested: str) -> str:
    """Dobiera dostępne urządzenie OpenVINO (GPU / NPU / CPU) wewnątrz kontenera."""
    available = ov.Core().available_devices
    req = requested.upper()

    if req == "AUTO":
        return "GPU" if "GPU" in available else "CPU"
    if req == "GPU" and "GPU" not in available:
        print("Uwaga: Brak Intel GPU w kontenerze, przełączam na CPU.")
        return "CPU"
    if req == "NPU" and "NPU" not in available:
        fallback = "GPU" if "GPU" in available else "CPU"
        print(f"Uwaga: Brak Intel NPU w kontenerze, przełączam na {fallback}.")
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


class DLStreamerVehicleApp:
    """Potok Intel DL Streamer: decodebin3 -> gvadetect -> gvatrack -> gvawatermark."""

    def __init__(
        self,
        source: str,
        model_xml: Path,
        device: str = "AUTO",
        threshold: float = 0.45,
        output_path: Path | None = None,
        no_show: bool = False,
    ):
        if not model_xml.is_file():
            raise FileNotFoundError(f"Nie znaleziono modelu OpenVINO: {model_xml}")

        self.device = resolve_openvino_device(device)
        self.analytics = TrafficAnalytics()
        self.frame_idx = 0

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
            f"gvadetect name=detector model={model_xml} device={self.device} threshold={threshold} ! "
            f"gvatrack name=tracker tracking-type=short-term-imageless ! "
            f"gvawatermark ! "
            f"gvafpscounter ! "
            f"{sink_pipeline}"
        )

        print(f"Uruchamianie DL Streamer na urządzeniu: {self.device}")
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
            height = frame.video_info().height

            detections: list[dict] = []
            to_remove = []

            for roi in frame.regions():
                cid = roi.label_id()
                if cid not in ALLOWED_CLASSES:
                    mapped_id = ALLOWED_LABELS.get((roi.label() or "").lower())
                    if mapped_id is None:
                        to_remove.append(roi)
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

            # Usuwamy inne klasy COCO (np. pieszych), aby gvawatermark rysował wyłącznie pojazdy
            for roi in to_remove:
                frame.remove_region(roi)

            stats = self.analytics.update(detections)
            self.frame_idx += 1

            if self.frame_idx % 30 == 0:
                print(
                    f"[Klatka {self.frame_idx}] Aktywne: {stats['active_count']} | "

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
                    f"Zakończono. Suma przejazdów: {len(self.analytics.counted_ids)} | "
                    f"{self.analytics.counts_by_class}"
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
    parser = argparse.ArgumentParser(description="Intel DL Streamer YOLO26 Vehicle Pipeline")
    parser.add_argument(
        "source",
        nargs="?",
        default="samples/traffic_short.mp4",
        help="Ścieżka do pliku wideo lub indeks kamery (domyślnie: samples/traffic_short.mp4)",
    )
    parser.add_argument(
        "-m",
        "--model",
        type=Path,
        default=Path("yolo26n_openvino_model/yolo26n.xml"),
        help="Ścieżka do pliku .xml modelu OpenVINO",
    )
    parser.add_argument(
        "-d", "--device", type=str, default="AUTO", help="Urządzenie: AUTO, GPU, CPU, NPU"
    )
    parser.add_argument(
        "-c", "--conf", type=float, default=0.45, help="Próg pewności detekcji (domyślnie: 0.45)"
    )
    parser.add_argument(
        "-o", "--output", type=Path, default=None, help="Opcjonalny zapis wideo wynikowego .mp4"
    )
    parser.add_argument(
        "--no-show", action="store_true", help="Tryb bez okna podglądu (fakesink)"
    )
    args = parser.parse_args()

    try:
        app = DLStreamerVehicleApp(
            source=args.source,
            model_xml=args.model,
            device=args.device,
            threshold=args.conf,
            output_path=args.output,
            no_show=args.no_show,
        )
        app.run()
    except (FileNotFoundError, RuntimeError) as err:
        print(f"Błąd: {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()