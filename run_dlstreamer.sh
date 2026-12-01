#!/usr/bin/env bash
set -e

PLATFORM_FLAGS=""
DEVICE_FLAGS=""

# 1. Wykrycie Apple Silicon (arm64) -> emulacja linux/amd64
if [ "$(uname -m)" = "arm64" ] || [ "$(uname -m)" = "aarch64" ]; then
  PLATFORM_FLAGS="--platform linux/amd64"
fi

# 2. Przekazanie Intel GPU (/dev/dri), jeśli dostępny na hoście
if [ -d /dev/dri ] && ls /dev/dri/render* >/dev/null 2>&1; then
  DEVICE_FLAGS="$DEVICE_FLAGS --device /dev/dri --group-add $(stat -c '%g' /dev/dri/render*)"
fi

# 3. Przekazanie Intel NPU (/dev/accel), jeśli obecny (np. EliteBook 840 Core Ultra)
if [ -e /dev/accel ]; then
  DEVICE_FLAGS="$DEVICE_FLAGS --device /dev/accel --group-add $(stat -c '%g' /dev/accel/accel*)"
fi

# 4. Zezwolenie na okno X11 (Linux / WSL2)
if command -v xhost >/dev/null 2>&1; then
  xhost +local:docker >/dev/null 2>&1 || true
fi

docker run -it --rm \
  $PLATFORM_FLAGS \
  $DEVICE_FLAGS \
  -e DISPLAY="${DISPLAY:-host.docker.internal:0}" \
  -e XDG_RUNTIME_DIR=/tmp \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  -v "$(pwd)":/workspace \
  -w /workspace \
  intel/dlstreamer:latest \
  python3 dlstreamer_app.py "$@"