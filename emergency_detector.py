import cv2
import numpy as np
from collections import deque


class EmergencyDetector:
    def __init__(self, fps=30, window_seconds=1.5):
        self.fps = fps
        self.buffer_size = int(fps * window_seconds)
        self.tracks = {}

    def _extract_roi(self, frame, vehicle_box):
        h_frame, w_frame = frame.shape[:2]

        if vehicle_box is None:
            # Używamy całego obrazu w trybie fallback
            return frame, [0, 0, w_frame, h_frame]

        x_min, y_min, x_max, y_max = map(int, vehicle_box)
        x_min, y_min = max(0, x_min), max(0, y_min)
        x_max, y_max = min(w_frame, x_max), min(h_frame, y_max)

        box_height = y_max - y_min
        lightbar_y_max = y_min + int(box_height * 0.35)

        roi = frame[y_min:lightbar_y_max, x_min:x_max]
        lightbar_coords = [x_min, y_min, x_max, lightbar_y_max]

        return roi, lightbar_coords

    def update(self, frame, track_id=0, vehicle_box=None):
        roi, lightbar_box = self._extract_roi(frame, vehicle_box)

        if roi.size == 0:
            return False, None

        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        # 1. Rozszerzona maska dla światła niebieskiego
        lower_blue = np.array([85, 50, 120])
        upper_blue = np.array([135, 255, 255])
        mask_blue = cv2.inRange(hsv_roi, lower_blue, upper_blue)

        # 2. Maska dla światła czerwonego (dwa zakresy w HSV)
        lower_red1 = np.array([0, 50, 120])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([170, 50, 120])
        upper_red2 = np.array([180, 255, 255])
        mask_red = cv2.inRange(hsv_roi, lower_red1, upper_red1) | cv2.inRange(hsv_roi, lower_red2, upper_red2)

        # Połączona maska sygnałów błyskowych
        combined_mask = cv2.bitwise_or(mask_blue, mask_red)

        # Sila sygnału (średnia jasność/nasycenie w ROI)
        signal_score = np.mean(combined_mask)

        # Inicjalizacja bufora
        if track_id not in self.tracks:
            self.tracks[track_id] = deque(maxlen=self.buffer_size)

        self.tracks[track_id].append(signal_score)
        history = list(self.tracks[track_id])

        is_emergency = False
        edges = 0

        if len(history) >= self.buffer_size // 2:
            min_val = np.min(history)
            max_val = np.max(history)
            amplitude = max_val - min_val

            # Warunek: wymagana jest minimalna zmiana sygnału w czasie (amplituda > 2.0)
            if amplitude > 2.0:
                threshold = min_val + (amplitude * 0.4)
                binary_signal = [1 if val > threshold else 0 for val in history]

                # Zliczanie zboczy narastających
                edges = sum(
                    1 for i in range(1, len(binary_signal)) if binary_signal[i - 1] == 0 and binary_signal[i] == 1)

                # 2-4 Hz w oknie 1.5s -> 2 do 6 zboczy
                if 2 <= edges <= 7:
                    is_emergency = True

        # Podgląd w konsoli do debugowania
        print(
            f"Score: {signal_score:.2f} | Max-Min Diff: {np.ptp(history):.2f} | Edges: {edges} | Active: {is_emergency}")

        return is_emergency, lightbar_box if is_emergency else None

    def forget(self, active_track_ids):
        current_ids = list(self.tracks.keys())
        for tid in current_ids:
            if tid not in active_track_ids:
                del self.tracks[tid]