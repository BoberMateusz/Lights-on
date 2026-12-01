import cv2
from emergency_detector import EmergencyDetector

# Wczytanie dowolnego pliku wideo
cap = cv2.VideoCapture("video/clip-01.mp4")
detector = EmergencyDetector(fps=30, window_seconds=1.5)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Uruchamiamy bez podawania vehicle_box i z stałym track_id=0 (tryb całego nagrania)
    is_emergency, lightbar_box = detector.update(frame, track_id=0, vehicle_box=None)

    # Wizualizacja na kadrze
    status_text = "EMERGENCY ACTIVE!" if is_emergency else "Normal Traffic"
    color = (0, 0, 255) if is_emergency else (0, 255, 0)

    cv2.putText(frame, status_text, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    cv2.imshow("Stroboscope Detection Test", frame)
    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()