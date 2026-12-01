"""
Analiza dowolnego boxa: (1) czy są w nim kolorowe światła, (2) czy migają przez kilka klatek.

Uruchomienie:
    python light_detector.py video/clip-01.mp4            # zaznaczasz auto, tracker je śledzi
    python light_detector.py video/clip-01.mp4 --yolo yolo26n_openvino_model   # auta z YOLO
    python light_detector.py video/clip-01.mp4 --full     # cała klatka, gęstsza siatka
    dodatkowo: --save wynik.mp4  (zapis podglądu do pliku)
Klawisze: q - wyjście, spacja - pauza, m - maski kolorów, n - kolejna klatka w pauzie,
          r - zaznacz auto ponownie (np. gdy tracker je zgubi)
Najlepszy tracker (CSRT) wymaga: pip install opencv-contrib-python
"""
import argparse
from collections import deque

import cv2
import numpy as np


class LightBlinkDetector:
    def __init__(self, fps=30.0, window_seconds=1.5, grid=(4, 4),
                 v_min=190, s_min=100,
                 min_lit=0.02, min_amp=0.03, min_hz=1.0, max_hz=8.0,
                 min_blob_area=6, min_depth=0.5,
                 min_history_s=0.8, hold_s=1.0, top_margin=0.15, blue_h=(85, 135), min_cycles=2):
        """
        min_history_s - po ilu sekundach historii zaczynamy decydować (wcześniej 1.5 s)
        min_cycles    - ile co najmniej zapaleń musi być w oknie, żeby uznać miganie
        hold_s        - jak długo trzymamy decyzję "uprzywilejowany" po ostatnim
                        wykryciu migania (stabilny wynik zamiast mrugania)
        top_margin    - o jaką część wysokości boxa rozszerzyć go w górę
                        (detektor aut często ucina belkę na dachu)
        min_depth     - minimalna głębokość migania (max-min)/max: lampa, która miga,
                        prawie gaśnie (~1.0); stałe światło z drganiem boxa ~0.1
        min_blob_area - minimalne pole (px) plamy światła, mniejsze = szum
        grid     - (wiersze, kolumny) siatki, na którą dzielimy box
        v_min    - minimalna jasność piksela (V w HSV), żeby uznać go za światło
        s_min    - minimalne nasycenie (S), żeby uznać go za kolorowy
        min_lit  - ułamek pikseli komórki, od którego komórka "ma światło"
        min_amp  - minimalna zmiana sygnału komórki w oknie, poniżej = szum
        """
        self.fps = fps
        self.buffer_size = max(4, int(fps * window_seconds))
        self.grid = grid
        self.v_min, self.s_min = v_min, s_min
        self.min_lit, self.min_amp = min_lit, min_amp
        self.min_hz, self.max_hz = min_hz, max_hz
        self.min_blob_area = min_blob_area
        self.min_depth = min_depth
        self.min_history = max(4, int(fps * min_history_s))
        self.hold = int(fps * hold_s)
        self.top_margin = top_margin
        self.blue_h = blue_h
        self.min_cycles = min_cycles
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.tracks = {}   # track_id -> {"r": deque, "b": deque, "blobs": deque}

    # ---------------------------------------------------------------- 1 klatka
    def masks(self, bgr):
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        lo_s, lo_v = self.s_min, self.v_min
        red = (cv2.inRange(hsv, (0, lo_s, lo_v), (10, 255, 255)) |
               cv2.inRange(hsv, (170, lo_s, lo_v), (180, 255, 255)))
        # 85..135: w nocy środek niebieskiej lampy często wychodzi turkusowy (H ~85-95)
        blue = cv2.inRange(hsv, (self.blue_h[0], lo_s, lo_v), (self.blue_h[1], 255, 255))
        return red, blue

    def _cells(self, mask):
        """Ułamek świecących pikseli w każdej komórce -> tablica (wiersze, kolumny).
        INTER_AREA przy zmniejszaniu uśrednia wszystkie piksele wpadające do komórki."""
        rows, cols = self.grid
        return cv2.resize((mask > 0).astype(np.float32), (cols, rows),
                          interpolation=cv2.INTER_AREA)

    def _blobs(self, mask):
        """Plamy światła w masce -> lista (x1, y1, x2, y2) w układzie wycinka.
        Domknięcie morfologiczne skleja segmenty jednej lampy LED w jedną plamę."""
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
        n, _, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
        out = []
        for k in range(1, n):                       # 0 = tło
            x, y, w, h, area = stats[k]
            if area >= self.min_blob_area:
                out.append((int(x), int(y), int(x + w), int(y + h)))
        return out

    @staticmethod
    def _crop(frame, box):
        H, W = frame.shape[:2]
        if box is None:
            return frame, (0, 0, W, H)
        x1, y1, x2, y2 = map(int, box)
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        return frame[y1:y2, x1:x2], (x1, y1, x2, y2)

    # ---------------------------------------------------------------- w czasie
    @staticmethod
    def _neighborhood(S):
        """Suma każdej komórki z 8 sąsiadami, dla każdej klatki. S: (czas, wiersze, kolumny)."""
        P = np.pad(S, ((0, 0), (1, 1), (1, 1)))
        rows, cols = S.shape[1:]
        return sum(P[:, di:di + rows, dj:dj + cols]
                   for di in range(3) for dj in range(3))

    def _blink_hz(self, sig):
        sig = np.asarray(sig)
        lo, hi = sig.min(), sig.max()
        amp = hi - lo
        if amp < self.min_amp or amp / (hi + 1e-9) < self.min_depth:
            return 0.0
        on_t, off_t = lo + 0.6 * amp, lo + 0.3 * amp      # histereza
        state, rising = sig[0] > on_t, 0
        for v in sig[1:]:
            if not state and v > on_t:
                state, rising = True, rising + 1
            elif state and v < off_t:
                state = False
        if rising < self.min_cycles:       # jedno zapalenie to jeszcze nie miganie
            return 0.0
        return rising / (len(sig) / self.fps)

    def update(self, frame, box=None, track_id=0):
        """
        frame    - klatka BGR (cała)
        box      - (x1, y1, x2, y2) w pikselach klatki albo None = cała klatka
        track_id - identyfikator obiektu; każdy ma osobną historię

        Zwraca dict:
          has_lights   - czy w TEJ klatce są jasne czerwone/niebieskie światła
          lit_cells    - komórki ze światłem w tej klatce: [(wiersz, kol, 'r'/'b')]
          ready        - czy historia jest już wystarczająco długa
          blinking     - czy któraś komórka miga W TEJ CHWILI (surowy wynik, może mrugać)
          emergency    - stabilna decyzja: miganie wykryte w ciągu ostatnich hold_s sekund
          blink_cells  - [(wiersz, kol, 'r'/'b', Hz)]
          corr         - korelacja najmocniej migającej komórki R i B (-1 = przeciwfaza)
          score        - 0 / 0.6 (miga) / 0.95 (miga + czerwony/niebieski w przeciwfazie)
          box          - analizowany box (z marginesem w górę, przycięty do klatki)
          orig_box     - box, który przekazałaś (bez marginesu)
          light_boxes  - światła widoczne w TEJ klatce, współrzędne całej klatki:
                         [(x1, y1, x2, y2, 'r'/'b', migajace: bool)]
          blink_boxes  - stabilne boxy MIGAJĄCYCH lamp (suma pozycji z okna czasowego,
                         więc są też wtedy, gdy lampa akurat zgasła):
                         [(x1, y1, x2, y2, 'r'/'b', Hz)]
        """
        orig_box = None if box is None else tuple(map(int, box))
        if box is not None and self.top_margin:
            x1, y1, x2, y2 = box
            box = (x1, y1 - self.top_margin * (y2 - y1), x2, y2)
        crop, box = self._crop(frame, box)
        rows, cols = self.grid
        out = dict(has_lights=False, lit_cells=[], ready=False, blinking=False,
                   emergency=False, blink_cells=[], corr=0.0, score=0.0, box=box,
                   orig_box=orig_box, light_boxes=[], blink_boxes=[])
        if crop.shape[0] < rows or crop.shape[1] < cols:
            return out
        bx1, by1, bx2, by2 = box
        cw, ch = (bx2 - bx1) / cols, (by2 - by1) / rows
        bw, bh = bx2 - bx1, by2 - by1

        # --- etap 1: czy są światła w tej klatce
        red, blue = self.masks(crop)
        r_cells, b_cells = self._cells(red), self._cells(blue)
        for key, C in (("r", r_cells), ("b", b_cells)):
            for i, j in zip(*np.where(C >= self.min_lit)):
                out["lit_cells"].append((int(i), int(j), key))
        out["has_lights"] = bool(out["lit_cells"])

        # plamy światła: lokalnie (wycinek) i znormalizowane do boxa 0..1,
        # żeby historia "jechała" razem z autem
        blobs_now, blobs_norm = [], []
        for key, mask in (("r", red), ("b", blue)):
            for x1, y1, x2, y2 in self._blobs(mask):
                blobs_now.append((x1, y1, x2, y2, key))
                blobs_norm.append((x1 / bw, y1 / bh, x2 / bw, y2 / bh, key))

        # --- etap 2: historia i miganie
        t = self.tracks.setdefault(track_id, {
            "r": deque(maxlen=self.buffer_size), "b": deque(maxlen=self.buffer_size),
            "blobs": deque(maxlen=self.buffer_size),
            "n": 0, "last_pos": -10**9, "last_blink_norm": [], "last_score": 0.0})
        t["n"] += 1
        t["r"].append(r_cells)
        t["b"].append(b_cells)
        t["blobs"].append(blobs_norm)

        def cell_of(x1, y1, x2, y2):
            """Komórka siatki, w której leży środek plamy (współrzędne wycinka)."""
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            return min(rows - 1, int(cy / ch)), min(cols - 1, int(cx / cw))

        def emit_light_boxes(blink_set):
            for x1, y1, x2, y2, key in blobs_now:
                migajace = (*cell_of(x1, y1, x2, y2), key) in blink_set
                out["light_boxes"].append(
                    (x1 + bx1, y1 + by1, x2 + bx1, y2 + by1, key, migajace))

        def apply_hold():
            """Stabilizacja: jeśli niedawno wykryliśmy miganie, trzymamy decyzję
            i ostatnie boxy lamp (przeliczone na aktualną pozycję auta)."""
            if out["blinking"]:
                t["last_pos"] = t["n"]
                t["last_score"] = out["score"]
                t["last_blink_norm"] = [((x1 - bx1) / bw, (y1 - by1) / bh,
                                         (x2 - bx1) / bw, (y2 - by1) / bh, k, hz)
                                        for x1, y1, x2, y2, k, hz in out["blink_boxes"]]
            elif t["n"] - t["last_pos"] <= self.hold:
                out["score"] = t["last_score"]
                out["blink_boxes"] = [(int(bx1 + a * bw), int(by1 + b * bh),
                                       int(bx1 + c * bw), int(by1 + d * bh), k, hz)
                                      for a, b, c, d, k, hz in t["last_blink_norm"]]
            out["emergency"] = t["n"] - t["last_pos"] <= self.hold

        if len(t["r"]) < self.min_history:
            emit_light_boxes(set())
            apply_hold()
            return out
        out["ready"] = True

        R, B = np.stack(t["r"]), np.stack(t["b"])        # (czas, wiersze, kolumny)
        best = {"r": None, "b": None}
        for key, S in (("r", R), ("b", B)):
            N = self._neighborhood(S)
            amps = np.ptp(S, axis=0)                       # amplituda każdej komórki
            for i, j in zip(*np.where(amps >= self.min_amp)):
                hz = self._blink_hz(S[:, i, j])
                if not (self.min_hz <= hz <= self.max_hz):
                    continue
                # Test przeciw drganiu boxa: stałe światło przesuwające się między
                # sąsiednimi komórkami "miga" w pojedynczej komórce, ale suma
                # komórki z sąsiadami jest wtedy stała. Prawdziwa lampa gaśnie
                # naprawdę, więc suma z sąsiadami też migocze.
                hz_nb = self._blink_hz(N[:, i, j])
                if self.min_hz <= hz_nb <= self.max_hz:
                    out["blink_cells"].append((int(i), int(j), key, round(hz, 1)))
                    if best[key] is None or amps[i, j] > np.ptp(best[key]):
                        best[key] = S[:, i, j]

        out["blinking"] = bool(out["blink_cells"])
        blink_set = {(i, j, k) for i, j, k, _ in out["blink_cells"]}
        emit_light_boxes(blink_set)

        # stabilne boxy migających lamp: suma wszystkich plam z okna,
        # które leżały w migającej komórce, przeliczona na AKTUALNY box auta
        for i, j, key, hz in out["blink_cells"]:
            xs1, ys1, xs2, ys2 = [], [], [], []
            for frame_blobs in t["blobs"]:
                for nx1, ny1, nx2, ny2, k in frame_blobs:
                    if k != key:
                        continue
                    if cell_of(nx1 * bw, ny1 * bh, nx2 * bw, ny2 * bh) == (i, j):
                        xs1.append(nx1); ys1.append(ny1); xs2.append(nx2); ys2.append(ny2)
            if xs1:
                out["blink_boxes"].append((
                    int(bx1 + min(xs1) * bw), int(by1 + min(ys1) * bh),
                    int(bx1 + max(xs2) * bw), int(by1 + max(ys2) * bh), key, hz))

        sr, sb = best["r"], best["b"]
        if sr is not None and sb is not None and np.std(sr) > 0 and np.std(sb) > 0:
            out["corr"] = float(np.corrcoef(sr, sb)[0, 1])
        if out["blinking"]:
            out["score"] = 0.95 if out["corr"] < -0.3 else 0.6
        apply_hold()
        return out

    def forget(self, active_track_ids):
        active = set(active_track_ids)
        for tid in list(self.tracks):
            if tid not in active:
                del self.tracks[tid]


def resolve_shared_lights(results):
    """Kilka aut naraz: box z marginesem jednego auta może zahaczyć o lampy sąsiada.
    results: {track_id: wynik update()}. Lampę zostawiamy tylko przy aucie, w którego
    ORYGINALNYM boxie leży jej środek (a gdy żaden jej nie zawiera - przy wszystkich).
    Modyfikuje wyniki w miejscu."""
    def inside(pt, b):
        return b is not None and b[0] <= pt[0] <= b[2] and b[1] <= pt[1] <= b[3]

    for tid, res in results.items():
        keep = []
        for lb in res["blink_boxes"]:
            c = ((lb[0] + lb[2]) / 2, (lb[1] + lb[3]) / 2)
            mine = inside(c, res["orig_box"])
            other = any(inside(c, r["orig_box"]) for t, r in results.items() if t != tid)
            if mine or not other:
                keep.append(lb)
        if res["blink_boxes"] and not keep:
            res["blinking"] = res["emergency"] = False
            res["score"] = 0.0
        res["blink_boxes"] = keep
    return results


# =========================================================================
# Podgląd
# =========================================================================
def draw_result(frame, res, grid):
    x1, y1, x2, y2 = res["box"]
    rows, cols = grid
    cw, ch = (x2 - x1) / cols, (y2 - y1) / rows

    lit = {(i, j) for i, j, _ in res["lit_cells"]}
    blink = {(i, j): k for i, j, k, _ in res["blink_cells"]}
    for i in range(rows):
        for j in range(cols):
            p1 = (int(x1 + j * cw), int(y1 + i * ch))
            p2 = (int(x1 + (j + 1) * cw), int(y1 + (i + 1) * ch))
            if (i, j) in blink:
                col = (0, 0, 255) if blink[(i, j)] == "r" else (255, 0, 0)
                cv2.rectangle(frame, p1, p2, col, 1)
            elif (i, j) in lit:
                cv2.rectangle(frame, p1, p2, (0, 255, 255), 1)
            else:
                cv2.rectangle(frame, p1, p2, (80, 80, 80), 1)

    # światła z tej klatki: cienkie (żółte = nie miga, kolor = miga)
    for lx1, ly1, lx2, ly2, k, migajace in res["light_boxes"]:
        col = ((0, 0, 255) if k == "r" else (255, 0, 0)) if migajace else (0, 255, 255)
        cv2.rectangle(frame, (lx1, ly1), (lx2, ly2), col, 1)
    # stabilne boxy migających lamp: grube, z częstotliwością
    for lx1, ly1, lx2, ly2, k, hz in res["blink_boxes"]:
        col = (0, 0, 255) if k == "r" else (255, 0, 0)
        cv2.rectangle(frame, (lx1 - 2, ly1 - 2), (lx2 + 2, ly2 + 2), col, 2)
        cv2.putText(frame, f"{hz}Hz", (lx1, ly2 + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)

    color = (0, 0, 255) if res["emergency"] else (0, 200, 0)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    txt = ("UPRZYWILEJOWANY " if res["emergency"] else "") + (
        f"blink={int(res['blinking'])} score={res['score']:.2f}")
    if not res["ready"]:
        txt += " (zbieram historie...)"
    cv2.putText(frame, txt, (x1 + 5, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)


def create_tracker():
    """CSRT jest najdokładniejszy, ale wymaga opencv-contrib-python.
    MIL jest w zwykłym opencv-python - słabszy, ale zawsze dostępny."""
    for name in ("TrackerCSRT_create", "TrackerKCF_create", "TrackerMIL_create"):
        for mod in (cv2, getattr(cv2, "legacy", None)):
            if mod is not None and hasattr(mod, name):
                print(f"Tracker: {name}")
                return getattr(mod, name)()
    raise SystemExit("Brak trackerów w OpenCV - zainstaluj opencv-contrib-python")


def select_and_track(frame):
    x, y, w, h = cv2.selectROI("zaznacz auto (Enter)", frame)
    cv2.destroyWindow("zaznacz auto (Enter)")
    if w == 0 or h == 0:
        return None
    tracker = create_tracker()
    tracker.init(frame, (x, y, w, h))
    return tracker


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--full", action="store_true", help="cała klatka zamiast zaznaczenia")
    ap.add_argument("--yolo", metavar="MODEL", help="auta z YOLO + tracking, np. yolo26n_openvino_model")
    ap.add_argument("--grid", type=int, nargs=2, default=None, metavar=("WIERSZE", "KOLUMNY"))
    ap.add_argument("--save", metavar="PLIK.mp4", help="zapisz podgląd do pliku")
    ap.add_argument("--no-window", action="store_true", help="bez okna (np. tylko --save)")
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("Nie da się odczytać wideo")

    tracker, track_id, model = None, 0, None
    if a.full:
        grid = tuple(a.grid) if a.grid else (8, 8)
    elif a.yolo:
        from ultralytics import YOLO
        model = YOLO(a.yolo, task="detect")
        grid = tuple(a.grid) if a.grid else (4, 4)
    else:
        grid = tuple(a.grid) if a.grid else (4, 4)
        tracker = select_and_track(frame)

    writer = None
    if a.save:
        h, w = frame.shape[:2]
        writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    det = LightBlinkDetector(fps=fps, grid=grid)
    paused, show_m = False, False
    while ok:
        vis = frame.copy()

        # ---- skąd biorą się boxy aut: {track_id: box}
        boxes, lost = {}, False
        if model is not None:
            r = model.track(frame, persist=True, classes=[2, 3, 5, 7],   # car, moto, bus, truck
                            conf=0.25, verbose=False)[0]
            if r.boxes.id is not None:
                for b, tid in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.id.int().tolist()):
                    boxes[tid] = tuple(b)
        elif tracker is not None:
            found, (x, y, w, h) = tracker.update(frame)
            if found:
                boxes[track_id] = (x, y, x + w, y + h)   # NOWA pozycja auta w tej klatce
            else:
                lost = True
        elif a.full:
            boxes[0] = None

        # ---- analiza świateł dla każdego auta
        results = {tid: det.update(frame, b, track_id=tid) for tid, b in boxes.items()}
        resolve_shared_lights(results)
        if model is not None:
            det.forget(list(boxes))
        for res in results.values():
            draw_result(vis, res, grid)

        if lost:
            cv2.putText(vis, "Auto zgubione - wcisnij r, zeby zaznaczyc ponownie",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        if writer is not None:
            writer.write(vis)

        key = 255
        if not a.no_window:
            cv2.imshow("light detector", vis)
            if show_m:
                red, blue = det.masks(frame)
                m = np.zeros_like(frame)
                m[red > 0], m[blue > 0] = (0, 0, 255), (255, 0, 0)
                cv2.imshow("maski", m)
            key = cv2.waitKey(0 if paused else max(1, int(1000 / fps))) & 0xFF
        if key == ord("q"):
            break
        elif key == ord(" "):
            paused = not paused
        elif key == ord("m"):
            show_m = not show_m
            if not show_m:
                cv2.destroyWindow("maski")
        elif key == ord("r") and tracker is not None:
            tracker = select_and_track(frame)
            det.forget([])          # nowe auto = czysta historia
            track_id += 1
        if not paused or key == ord("n"):
            ok, frame = cap.read()

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
