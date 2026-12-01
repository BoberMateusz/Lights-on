#!/usr/bin/env bash
# Benchmark CPU vs GPU vs NPU with OpenVINO benchmark_app.
# Usage: bash bench/run_bench.sh [duration_seconds]
# Output: bench/devices.csv
set -u

DURATION="${1:-20}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/bench/devices.csv"
echo "precision,imgsz,device,hint,latency_median_ms,throughput_fps" > "$OUT"

for model_dir in "$ROOT"/models/yolo26n_*_*/; do
  name="$(basename "$model_dir")"            # e.g. yolo26n_fp16_640
  precision="$(echo "$name" | cut -d_ -f2)"
  imgsz="$(echo "$name" | cut -d_ -f3)"
  xml="$model_dir/yolo26n.xml"
  [ -f "$xml" ] || continue

  for device in CPU GPU NPU; do
    for hint in latency throughput; do
      log="$(benchmark_app -m "$xml" -d "$device" -hint "$hint" -t "$DURATION" -b 1 2>&1)" || {
        echo "[warn] $name on $device ($hint) failed, skipping"
        continue
      }
      lat="$(echo "$log" | awk '/Median:/ {print $(NF-1); exit}')"
      thr="$(echo "$log" | awk '/Throughput:/ {print $(NF-1); exit}')"
      echo "$precision,$imgsz,$device,$hint,$lat,$thr" | tee -a "$OUT"
    done
  done
done
echo "Saved: $OUT"
