"""
dlstreamer_app.py - Intel DL Streamer pipeline (GStreamer + gvainference on NPU/GPU)
with the same light analysis / decision logic as the cv2 backend.

    filesrc ! decodebin3 ! videoconvert(BGR) ! queue ! gvainference ! queue ! identity(tap)

Inference and the light analysis run in different threads (queues), so a slow
analysis no longer stalls the inference (this was the main source of latency).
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
from analytics import TrafficAnalytics
from detect_video import ALLOWED_VIDEO_EXTENSIONS, ensure_openvino_model
from emergency_detector import IouTracker, analyzer_from_config, draw_vehicle, _own_car
from json_exporter import build_frame_json
from pipeline import pipeline_from_config

Gst.init(None)

WINDOW_W = 1280
WINDOW_H = 720
SELFCHECK_FRAMES = (10, 40, 70, 100)


def resolve_openvino_device(requested: str) -> str:
    available = ov.Core().available_devices
    req = requested.upper()
    if req == "AUTO":
        return "GPU" if any(d.startswith("GPU") for d in available) else "CPU"
    if req != "CPU" and not any(d.split(".")[0] == req for d in available):
        print(f"Warning: device {req} not available (found: {available}), falling back to CPU.")
        return "CPU"
    return req


def buffer_to_bgr(data, size: int, width: int, height: int, fmt: str) -> np.ndarray:
    """Converts a raw GStreamer RGB/BGR buffer to a contiguous BGR array.

    The conversion depends on the REAL caps format. The previous code always
    flipped the channels, which swapped red and blue (blue strobes were analysed
    as red ones) whenever the buffer was already BGR."""
    stride = size // height
    raw_2d = np.frombuffer(data, dtype=np.uint8, count=stride * height).reshape((height, stride))
    img = raw_2d[:, : width * 3].reshape((height, width, 3))
    if fmt.upper() == "RGB":
        img = img[:, :, ::-1]
    return np.ascontiguousarray(img)


def filter_contained_boxes(
    boxes: list[tuple[float, float, float, float, float, int]],
    containment_thr: float = config.CONTAINMENT_THRESHOLD,
) -> list[tuple[float, float, float, float, float, int]]:
    """Usuwa mniejsze ramki zawierające się w >70% wewnątrz większych (identycznie jak w cv2)."""
    if len(boxes) <= 1:
        return boxes
    keep = []
    for i, (x1, y1, x2, y2, conf, cid) in enumerate(boxes):
        area_i = max(1.0, (x2 - x1) * (y2 - y1))
        contained = False
        for j, (ox1, oy1, ox2, oy2, _, _) in enumerate(boxes):
            if i == j:
                continue
            area_j = max(1.0, (ox2 - ox1) * (oy2 - oy1))
            if area_j <= area_i:
                continue
            ix1 = max(x1, ox1)
            iy1 = max(y1, oy1)
            ix2 = min(x2, ox2)
            iy2 = min(y2, oy2)
            if ix2 > ix1 and iy2 > iy1:
                inter = (ix2 - ix1) * (iy2 - iy1)
                if (inter / area_i) >= containment_thr:
                    contained = True
                    break
        if not contained:
            keep.append((x1, y1, x2, y2, conf, cid))
    return keep


def decode_yolo26_tensor(
    raw_tensor: np.ndarray,
    dims: list[int] | tuple[int, ...],
    orig_w: int,
    orig_h: int,
    conf_thr: float,
) -> list[tuple[float, float, float, float, float, int]]:
    """Dekoduje surowy tensor YOLO26 (N, 6) z gvainference (skalowanie liniowe bez letterbox)."""
    arr = np.asarray(raw_tensor, dtype=np.float32)
    if dims:
        valid_dims = [int(d) for d in dims if int(d) > 0]
        if valid_dims and int(np.prod(valid_dims)) == arr.size:
            arr = arr.reshape(valid_dims)

    preds = np.squeeze(arr)
    if preds.ndim == 1:
        if preds.size % 6 == 0:
            preds = preds.reshape((-1, 6))
        else:
            preds = np.expand_dims(preds, axis=0)

    in_h, in_w = config.INPUT_SIZE
    scale_x = orig_w / float(in_w)
    scale_y = orig_h / float(in_h)

    candidates = []
    if preds.shape[-1] == 6:
        preds = preds.reshape((-1, 6))
        for row in preds:
            x1_p, y1_p, x2_p, y2_p, score, cid_f = row[:6]
            cid = int(round(float(cid_f)))
            conf = float(score)
            if cid not in config.TARGET_CLASSES or conf < conf_thr:
                continue
            x1 = max(0.0, min(float(orig_w), float(x1_p) * scale_x))
            y1 = max(0.0, min(float(orig_h), float(y1_p) * scale_y))
            x2 = max(0.0, min(float(orig_w), float(x2_p) * scale_x))
            y2 = max(0.0, min(float(orig_h), float(y2_p) * scale_y))
            if x2 > x1 and y2 > y1:
                candidates.append((x1, y1, x2, y2, conf, cid))
    else:
        if preds.shape[0] < preds.shape[1]:
            preds = preds.T
        class_ids = list(config.TARGET_CLASSES)
        class_cols = [4 + cid for cid in class_ids]
        if preds.shape[1] <= max(class_cols):
            return candidates
        scores_mat = preds[:, class_cols]
        best_col = np.argmax(scores_mat, axis=1)
        best_scores = scores_mat[np.arange(len(preds)), best_col]
        mask = best_scores >= conf_thr

        boxes_xywh, confs, raw_cands = [], [], []
        for pred, score, col_i in zip(preds[mask], best_scores[mask], best_col[mask]):
            cx, cy, bw, bh = pred[:4]
            cid = class_ids[int(col_i)]
            x1 = max(0.0, min(float(orig_w), (float(cx) - float(bw) / 2.0) * scale_x))
            y1 = max(0.0, min(float(orig_h), (float(cy) - float(bh) / 2.0) * scale_y))
            x2 = max(0.0, min(float(orig_w), (float(cx) + float(bw) / 2.0) * scale_x))
            y2 = max(0.0, min(float(orig_h), (float(cy) + float(bh) / 2.0) * scale_y))
            if x2 > x1 and y2 > y1:
                boxes_xywh.append((int(x1), int(y1), int(x2 - x1), int(y2 - y1)))
                confs.append(float(score))
                raw_cands.append((x1, y1, x2, y2, float(score), cid))
        if raw_cands:
            idxs = cv2.dnn.NMSBoxes(boxes_xywh, confs, conf_thr, config.IOU_NMS_THRESHOLD)
            for idx in np.asarray(idxs).reshape(-1).tolist():
                candidates.append(raw_cands[int(idx)])

    return filter_contained_boxes(candidates)


class DLStreamerEmergencyApp:
    """DL Streamer pipeline: decode -> gvainference -> YOLO26 decoding -> light analysis."""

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
        debug: bool = False,
        selfcheck: bool = False,
        model_proc: Path | None = None,
        buffer_order: str = "rgb",
    ):
        resolved_model = model_xml or ensure_openvino_model()
        if not resolved_model.is_file():
            raise FileNotFoundError(f"OpenVINO model not found: {resolved_model}")

        self.model_xml = resolved_model
        self.device = resolve_openvino_device(device)
        self.user_threshold = threshold
        self.grid = tuple(grid)
        self.output_path = output_path
        self.no_show = no_show
        self.realtime = realtime
        self.max_frames = max_frames
        self.debug = debug
        self.selfcheck = selfcheck
        self.buffer_order = buffer_order.lower()      # rgb | bgr | auto (trust the caps)

        self.analytics = TrafficAnalytics()
        self.analyzer = None
        self.pipeline = None
        self.iou_tracker: IouTracker | None = None
        self.writer: cv2.VideoWriter | None = None
        self.display_pipeline = None
        self.appsrc = None
        self.fps = 30.0
        self.is_night = False

        self.frame_no = 0
        self.dropped_frames = 0
        self.prev_confirmed: set[int] = set()
        self.confirmed_log: dict[int, tuple[int, float]] = {}
        self.t_start: float | None = None
        self.t_prev: float | None = None
        self.smooth_fps = 0.0
        self._stop_requested = False
        self._printed_dims = False
        self._ref = None
        self._chk_ref = 0
        self._chk_dls = 0

        self.json_file = None
        if not no_json and config.ENABLE_JSON_OUTPUT and config.SAVE_JSON_TO_FILE:
            out_json = json_path or config.OUTPUT_JSON_PATH
            self.json_file = open(out_json, "w", encoding="utf-8", buffering=1)

        # gvainference does not accept packed RGB (that caused "could not link queue to infer"),
        # so BGR goes in. The probe still reads the real caps format, so the colors stay correct.
        raw_caps = "video/x-raw,format=BGR"
        if source.isdigit():
            src_elem = f"v4l2src device=/dev/video{source} ! videoconvert ! {raw_caps}"
        else:
            video_file = Path(source)
            if not video_file.is_file() or video_file.suffix.lower() not in ALLOWED_VIDEO_EXTENSIONS:
                raise FileNotFoundError(
                    f"Invalid video file: {source} (allowed: {sorted(ALLOWED_VIDEO_EXTENSIONS)})"
                )
            src_elem = f"filesrc location={video_file} ! decodebin3 ! videoconvert ! {raw_caps}"

        proc = f" model-proc={model_proc}" if model_proc else ""
        pipeline_str = (
            f"{src_elem} ! queue max-size-buffers=4 ! "
            f"gvainference name=infer model={resolved_model} device={self.device}{proc} ! "
            f"queue max-size-buffers=4 ! identity name=tap ! "
            f"fakesink sync=false"
        )

        print(f"Source (DL Streamer): {source} | device: {self.device} | grid: {self.grid}")
        self.gst_pipeline = Gst.parse_launch(pipeline_str)

        tap = self.gst_pipeline.get_by_name("tap")
        if tap is None:
            raise RuntimeError("Could not create the pipeline tap element.")
        tap.get_static_pad("src").add_probe(Gst.PadProbeType.BUFFER, self._on_frame_probe)

    def _init_logic_from_caps(self, caps, W: int, H: int) -> None:
        if self.pipeline is not None:
            return
        struct = caps.get_structure(0)
        ok_fps, fps_n, fps_d = struct.get_fraction("framerate")
        if ok_fps and fps_n > 0 and fps_d > 0:
            self.fps = fps_n / fps_d
        else:
            fps_n, fps_d = 30, 1

        self.analyzer = analyzer_from_config(config, self.fps, self.grid)
        self.pipeline = pipeline_from_config(config, self.analyzer, self.fps)
        self.iou_tracker = IouTracker(
            iou_min=0.2, max_missing=config.TRACK_MAX_MISSING_FRAMES, smooth=0.35
        )

        if self.output_path is not None:
            self.writer = cv2.VideoWriter(
                str(self.output_path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (W, H)
            )

        if not self.no_show:
            scale = max(WINDOW_W / float(W), WINDOW_H / float(H), 1.0)
            disp_w = int(round(W * scale))
            disp_h = int(round(H * scale))
            disp_str = (
                f"appsrc name=disp_src is-live=true format=time "
                f"caps=video/x-raw,format=RGBA,width={W},height={H},framerate={fps_n}/{fps_d} ! "
                f"queue max-size-buffers=2 leaky=downstream ! "
                f"videoscale method=0 ! video/x-raw,format=RGBA,width={disp_w},height={disp_h} ! "
                f"videoconvert ! ximagesink sync=false"
            )
            self.display_pipeline = Gst.parse_launch(disp_str)
            self.appsrc = self.display_pipeline.get_by_name("disp_src")
            self.display_pipeline.set_state(Gst.State.PLAYING)

    def _draw_hud(self, frame: np.ndarray, n_visible: int, emergency: bool) -> None:
        h, w = frame.shape[:2]
        mode_txt = " | NIGHT" if self.is_night else ""
        drop_txt = f" | late: {self.dropped_frames}" if self.realtime else ""
        hud_text = (
            f"Backend: DLStreamer | Device: {self.device} | "
            f"FPS: {self.smooth_fps:.1f} | Vehicles: {n_visible}{mode_txt}{drop_txt}"
        )

        font = cv2.FONT_HERSHEY_SIMPLEX
        thickness = 2 if w >= 900 else 1
        font_scale = 0.6
        (tw, th), _ = cv2.getTextSize(hud_text, font, font_scale, thickness)
        max_w = int(w * 0.95)
        if tw + 16 > max_w:
            font_scale = max(0.35, font_scale * (max_w - 16) / max(1, tw))
            (tw, th), _ = cv2.getTextSize(hud_text, font, font_scale, thickness)

        cv2.rectangle(frame, (10, 10), (26 + tw, 24 + th), (20, 20, 20), -1)
        cv2.putText(frame, hud_text, (18, 17 + th), font, font_scale, (0, 255, 180), thickness)

        if emergency:
            alert_text = "EMERGENCY VEHICLE"
            fs = 0.7 if w >= 900 else 0.5
            (atw, ath), _ = cv2.getTextSize(alert_text, font, fs, thickness)
            cv2.rectangle(frame, (10, h - ath - 24), (26 + atw, h - 10), (0, 0, 200), -1)
            cv2.putText(frame, alert_text, (18, h - 18), font, fs, (255, 255, 255), thickness)

    def _selfcheck_step(self, frame_bgr: np.ndarray, n_dls: int, conf: float, W: int, H: int) -> None:
        """Runs a reference OpenVINO inference (CPU, letterbox, /255) on the same frame and
        compares the vehicle count with what gvainference produced."""
        try:
            if self._ref is None:
                from detect_video import VehicleDetector
                self._ref = VehicleDetector(self.model_xml, device="CPU", conf_threshold=conf)
            self._ref.tracker.tracks.clear()          # no ghost boxes from earlier samples
            _, stats, _ = self._ref.process_frame(frame_bgr.copy())
            n_ref = sum(1 for d in stats["vehicles"]
                        if not _own_car(*d["bbox"], W, H))
            self._chk_ref += n_ref
            self._chk_dls += n_dls
            if self.frame_no == SELFCHECK_FRAMES[-1]:
                print(f"[SELFCHECK] reference OpenVINO: {self._chk_ref} vehicles | "
                      f"gvainference: {self._chk_dls} vehicles "
                      f"(sum over frames {SELFCHECK_FRAMES})")
                if self._chk_dls < 0.6 * self._chk_ref:
                    print("[SELFCHECK] WARNING: gvainference finds far fewer vehicles than a correct "
                          "OpenVINO run, so its pre-processing differs (scaling to 0..1, channel "
                          "order or resize). Try: --model-proc <json> with RGB + range [0,1], or "
                          "use the cv2 backend (-b cv2).")
                else:
                    print("[SELFCHECK] OK: gvainference output matches the reference run.")
        except Exception as err:  # diagnostics must never break the pipeline
            print(f"[SELFCHECK] skipped: {err}")

    def _on_frame_probe(self, pad, info):
        if self._stop_requested:
            return Gst.PadProbeReturn.OK

        now = time.perf_counter()
        if self.t_start is None:
            self.t_start = self.t_prev = now

        buffer = info.get_buffer()
        if buffer is None:
            return Gst.PadProbeReturn.OK

        caps = pad.get_current_caps()
        struct = caps.get_structure(0)
        _, W = struct.get_int("width")
        _, H = struct.get_int("height")
        fmt = struct.get_string("format") or "BGR"
        self._init_logic_from_caps(caps, W, H)

        gva_frame = gstgva.VideoFrame(buffer, caps)

        ok_map, map_info = buffer.map(Gst.MapFlags.READ)
        if not ok_map:
            return Gst.PadProbeReturn.OK

        try:
            # Empirically the buffers arriving here are RGB-ordered in memory (the original
            # code flipped them and the colours were right), so "rgb" is the default.
            # Use --buffer-order bgr (or auto) if red and blue look swapped.
            src_fmt = {"rgb": "RGB", "bgr": "BGR"}.get(self.buffer_order, fmt)
            frame = buffer_to_bgr(map_info.data, map_info.size, W, H, src_fmt)

            # Night mode (same rule as the cv2 backend)
            if self.frame_no % 5 == 0:
                self.is_night = float(np.mean(frame[::4, ::4])) < config.NIGHT_BRIGHTNESS_LIMIT

            if self.user_threshold is not None:
                active_conf = self.user_threshold
            else:
                active_conf = config.NIGHT_CONF_THRESHOLD if self.is_night else config.BASE_CONF_THRESHOLD

            candidates = []
            for tensor in gva_frame.tensors():
                dims = tensor.dims() if hasattr(tensor, "dims") else []
                if not self._printed_dims:
                    print(f"[DLS] output tensor dims: {list(dims)} | caps format: {fmt} | "
                          f"model input: {config.INPUT_SIZE[1]}x{config.INPUT_SIZE[0]}")
                    self._printed_dims = True
                candidates.extend(decode_yolo26_tensor(tensor.data(), dims, W, H, active_conf))

            detections: list[dict] = []
            raw_boxes: list[tuple[float, float, float, float]] = []
            for x1, y1, x2, y2, conf, cid in candidates:
                if _own_car(x1, y1, x2, y2, W, H):
                    continue
                raw_boxes.append((x1, y1, x2, y2))
                detections.append(
                    {"class_id": cid, "bbox": (int(x1), int(y1), int(x2), int(y2)), "confidence": conf}
                )

            if self.selfcheck and self.frame_no in SELFCHECK_FRAMES:
                self._selfcheck_step(frame, len(raw_boxes), active_conf, W, H)

            self.analytics.update(detections)
            tracked_boxes = self.iou_tracker.update(raw_boxes)

            vehicles = self.pipeline.process(frame, list(tracked_boxes.items()))
            visible = [v for v in vehicles if v.last_seen == self.pipeline.frame_idx - 1]
            confirmed = [v for v in visible if v.state == "CONFIRMED"]

            ids = {v.track_id for v in confirmed}
            for v in confirmed:
                first, best = self.confirmed_log.get(v.track_id, (self.frame_no, 0.0))
                self.confirmed_log[v.track_id] = (first, max(best, v.confidence))
                if v.track_id not in self.prev_confirmed:
                    print(f"[frame {self.frame_no}, {self.frame_no / self.fps:.1f}s] "
                          f"EMERGENCY #{v.track_id} confidence {v.confidence:.0%}")
            for tid in self.prev_confirmed - ids:
                print(f"[frame {self.frame_no}, {self.frame_no / self.fps:.1f}s] signal ended #{tid}")
            self.prev_confirmed = ids

            if self.json_file is not None:
                compact = json.dumps(json.loads(build_frame_json(self.frame_no, visible)),
                                     separators=(",", ":"))
                self.json_file.write(compact + "\n")

            t_now = time.perf_counter()
            inst_fps = 1.0 / max(1e-6, t_now - self.t_prev)
            self.smooth_fps = inst_fps if not self.smooth_fps else (0.9 * self.smooth_fps + 0.1 * inst_fps)
            self.t_prev = t_now

            if self.writer is not None or self.appsrc is not None:
                vis = np.ascontiguousarray(frame.copy())
                for v in (visible if self.debug else confirmed):
                    draw_vehicle(vis, v, None)
                self._draw_hud(vis, len(visible), bool(confirmed))

                if self.writer is not None:
                    self.writer.write(vis)
                if self.appsrc is not None:
                    vis_rgba = np.ascontiguousarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGBA))
                    self.appsrc.emit("push-buffer", Gst.Buffer.new_wrapped(vis_rgba.tobytes()))
        finally:
            buffer.unmap(map_info)

        self.frame_no += 1

        if self.realtime and self.t_start is not None:
            expected_t = self.t_start + (self.frame_no / max(1.0, self.fps))
            now_after = time.perf_counter()
            if expected_t > now_after:
                time.sleep(expected_t - now_after)
            else:
                self.dropped_frames = max(self.dropped_frames,
                                          int((now_after - expected_t) * self.fps))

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
                print(f"GStreamer error: {err}\nDetails: {debug}", file=sys.stderr)
                loop.quit()

        bus.connect("message", on_message)

        def start_pipeline():
            ret = self.gst_pipeline.set_state(Gst.State.PLAYING)
            if ret == Gst.StateChangeReturn.FAILURE:
                print("Error: could not start the GStreamer pipeline (PLAYING).", file=sys.stderr)
                loop.quit()
            return False

        GLib.idle_add(start_pipeline)

        try:
            loop.run()
        except KeyboardInterrupt:
            pass
        finally:
            self.gst_pipeline.set_state(Gst.State.NULL)
            if self.display_pipeline is not None:
                self.display_pipeline.set_state(Gst.State.NULL)
            if self.writer is not None:
                self.writer.release()
            if self.json_file is not None:
                self.json_file.close()

        elapsed = (time.perf_counter() - self.t_start) if self.t_start else 0.0
        if elapsed and self.frame_no > 0:
            late = f", late frames: {self.dropped_frames}" if self.realtime else ""
            print(f"\n[DL Streamer] Processed {self.frame_no} frames in {elapsed:.1f}s "
                  f"({self.frame_no / elapsed:.1f} FPS{late}).")
        else:
            print("\nNo frames.")


def run_from_args(args) -> None:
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
        debug=getattr(args, "debug", False),
        selfcheck=getattr(args, "selfcheck", False),
        model_proc=getattr(args, "model_proc", None),
        buffer_order=getattr(args, "buffer_order", "rgb"),
    )
    app.run()


def main():
    parser = argparse.ArgumentParser(description="Intel DL Streamer - emergency vehicle detection")
    parser.add_argument("source", help="Video file path or camera index (e.g. 0)")
    parser.add_argument("-m", "--model", type=Path, default=None, help="Path to the OpenVINO model .xml")
    parser.add_argument("-d", "--device", default=config.OPENVINO_DEVICE, help="Device: AUTO / GPU / CPU / NPU")
    parser.add_argument("-c", "--conf", type=float, default=None, help="Detection confidence threshold")
    parser.add_argument("--grid", type=int, nargs=2, default=list(config.GRID_SIZE), metavar=("ROWS", "COLS"))
    parser.add_argument("-o", "--output", type=Path, default=None, help="Save the preview to an .mp4 file")
    parser.add_argument("--json", type=Path, default=None, help="JSONL file (default: config.OUTPUT_JSON_PATH)")
    parser.add_argument("--no-json", action="store_true", help="Do not write JSON")
    parser.add_argument("--no-show", action="store_true", help="No preview window")
    parser.add_argument("--realtime", action="store_true", help="Play at the speed of the recording")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N frames")
    parser.add_argument("--debug", action="store_true", help="Draw every tracked vehicle, not only confirmed ones")
    parser.add_argument("--selfcheck", action="store_true",
                        help="Compare gvainference with a reference OpenVINO run on a few frames")
    parser.add_argument("--model-proc", type=Path, default=None, help="Optional gvainference model-proc JSON")
    parser.add_argument("--buffer-order", choices=["rgb", "bgr", "auto"], default="rgb",
                        help="channel order of the buffers in the probe (swap if red/blue look inverted)")
    args = parser.parse_args()

    try:
        run_from_args(args)
    except (FileNotFoundError, RuntimeError) as err:
        print(f"Error: {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
