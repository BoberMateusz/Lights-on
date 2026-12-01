# Wybrane klasy ze zbioru COCO: car (2), motorcycle (3), truck (7)
ALLOWED_CLASSES: dict[int, str] = {
    2: "Samochod",
    3: "Motocykl",
    5: "Autobus/Karetka",
    7: "Ciezarowka",
}

ALLOWED_LABELS: dict[str, int] = {
    "car": 2,
    "motorcycle": 3,
    "bus": 5,
    "truck": 7,
}


class TrafficAnalytics:
    """Wspólny moduł analityczny (używany przez dlstreamer_app.py oraz detect_video.py)."""

    def __init__(self):
        self.unique_ids: set[int] = set()

    def update(self, detections: list[dict]) -> dict:
        """Filtruje pojazdy i zlicza aktywne obiekty na klatce według klasy."""
        active_vehicles: list[dict] = []
        active_by_class: dict[str, int] = {label: 0 for label in ALLOWED_CLASSES.values()}

        for det in detections:
            cid = det["class_id"]
            if cid not in ALLOWED_CLASSES:
                continue

            label = ALLOWED_CLASSES[cid]
            tid = det.get("track_id")
            if tid is not None:
                self.unique_ids.add(tid)

            det["label"] = label
            active_by_class[label] += 1
            active_vehicles.append(det)

        return {
            "active_count": len(active_vehicles),
            "unique_seen": len(self.unique_ids),
            "by_class": active_by_class,
            "vehicles": active_vehicles,
        }