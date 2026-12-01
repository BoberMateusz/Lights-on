"""
Stan aut i decyzja "pojazd uprzywilejowany".

Dla każdej klatki:
1. observe()  - analizator mierzy światła w boxie auta (jedna klatka)
2. historia   - pomiar trafia do obiektu Vehicle (okno ~1.5 s)
3. assess()   - analizator ocenia okno -> p(miga)
4. dowody     - p zamieniane na log-odds i dodawane do dowodów auta (stare wygasają)
5. histereza  - UNKNOWN -> CONFIRMED przy evidence > on_thr,
                  CONFIRMED -> UNKNOWN dopiero przy evidence < off_thr
"""
import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np


def logit(p, eps=1e-3):
    """Prawdopodobieństwo -> log-odds. 0.5 -> 0, 0.9 -> +2.2, 0.1 -> -2.2"""
    p = min(max(p, eps), 1 - eps)
    return math.log(p / (1 - p))


@dataclass
class Vehicle:
    track_id: int
    box: tuple                       # box z detektora (bez marginesu)
    maxlen: int                      # długość okna historii (klatki)
    grid: tuple = (4, 4)
    evidence: float = 0.0            # log-odds "uprzywilejowany"
    state: str = "UNKNOWN"           # UNKNOWN / CONFIRMED
    last_p: float = 0.5              # ostatnia ocena okna
    lamps: list = field(default_factory=list)        # [(x1, y1, x2, y2, 'r'/'b', Hz)]
    blink_cells: list = field(default_factory=list)  # do debugowania
    analyzed_box: tuple = None       # box z marginesem, w którym liczono siatkę
    first_seen: int = 0
    last_seen: int = 0
    prior_lo: float = 0.0            # log-odds priora (jak często auto jest uprzywilejowane)
    consecutive_valid_frames: int = 0 # licznik ciągłości klatek stroboskopu

    def __post_init__(self):
        self.r_hist = RingBuffer(self.maxlen, self.grid)
        self.b_hist = RingBuffer(self.maxlen, self.grid)
        self.blob_hist = deque(maxlen=self.maxlen)

    @property
    def probability(self):
        """Same dowody jako prawdopodobieństwo 0..1 (bez priora: nowe auto = 0.5)."""
        return 1 / (1 + math.exp(-self.evidence))

    @property
    def confidence(self):
        """Pewność, że auto jest uprzywilejowane (0..1) = prior + zebrane dowody."""
        return 1 / (1 + math.exp(-(self.evidence + self.prior_lo)))

    @property
    def confidence_level(self):
        """Słownie: 'wysoka' >= 0.8, 'srednia' >= 0.5, 'niska' >= 0.2, inaczej 'brak'."""
        c = self.confidence
        return "wysoka" if c >= 0.8 else "srednia" if c >= 0.5 else "niska" if c >= 0.2 else "brak"


class RingBuffer:
    """Okno ostatnich N tablic (wiersze, kolumny) bez alokacji przy każdej klatce.

    Trik z podwójną długością: każdy element zapisujemy w dwóch miejscach
    (pos i pos + N). Wtedy N ostatnich elementów w kolejności od najstarszego
    to zawsze ciągły wycinek buf[pos : pos + N] - widok bez kopiowania."""

    def __init__(self, n, shape):
        self.n = n
        self.buf = np.zeros((2 * n, *shape), dtype=np.float32)
        self.pos = 0
        self.count = 0

    def append(self, x):
        self.buf[self.pos] = x
        self.buf[self.pos + self.n] = x
        self.pos = (self.pos + 1) % self.n
        self.count = min(self.count + 1, self.n)

    def window(self):
        if self.count < self.n:                 # bufor jeszcze się nie zapełnił
            return self.buf[:self.count]
        return self.buf[self.pos:self.pos + self.n]

    def __len__(self):
        return self.count


def _center(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def _inside(pt, b):
    return b is not None and b[0] <= pt[0] <= b[2] and b[1] <= pt[1] <= b[3]


class EmergencyPipeline:
    def __init__(self, analyzer, fps=30.0, decay=0.95, l_min=-3.0, l_max=6.0,
                 on_thr=2.2, off_thr=1.0, max_missing_s=0.2, assess_every=3, prior=0.05):
        """
        decay    - ile dowodu zostaje po każdej klatce (0.95 -> szybkie wygaszanie)
        l_min/max - granice dowodów
        on_thr   - próg wejścia w CONFIRMED
        off_thr  - próg wyjścia z CONFIRMED
        max_missing_s - po ilu sekundach niewidzenia usuwamy auto (domyślnie krótko 0.2s)
        prior    - zakładany odsetek aut uprzywilejowanych
        assess_every - ocena okna co N klatek.
        """
        self.an = analyzer
        self.decay, self.l_min, self.l_max = decay, l_min, l_max
        self.on_thr, self.off_thr = on_thr, off_thr
        self.max_missing = int(fps * max_missing_s)
        self.assess_every = assess_every
        self.prior_lo = logit(prior)
        self.vehicles = {}           # track_id -> Vehicle
        self.frame_idx = 0
        self.fps = fps

    def process(self, frame, detections):
        """
        frame      - klatka BGR
        detections - [(track_id, box)], box = (x1, y1, x2, y2)
        Zwraca listę wszystkich aut.
        """
        active_ids = {tid for tid, _ in detections}

        # --- A/D: Natychmiastowe usuwanie aut, których nie ma w bieżących detekcjach (brak duchów)
        for tid in list(self.vehicles.keys()):
            if tid not in active_ids:
                del self.vehicles[tid]

        # --- A: obserwacja + ocena okna dla każdego auta
        scored = []
        for tid, box in detections:
            v = self.vehicles.get(tid)
            if v is None:
                v = self.vehicles[tid] = Vehicle(tid, box, self.an.buffer_size,
                                                 grid=self.an.grid,
                                                 first_seen=self.frame_idx,
                                                 prior_lo=self.prior_lo)
            v.box, v.last_seen = box, self.frame_idx
            obs = self.an.observe(frame, box)
            if obs is None:
                continue
            v.analyzed_box = obs["box"]
            v.r_hist.append(obs["r"])
            v.b_hist.append(obs["b"])
            v.blob_hist.append(obs["blobs"])

            if (self.frame_idx - v.first_seen) % self.assess_every:
                continue

            p, v.lamps, v.blink_cells = self.an.assess(
                v.r_hist.window(), v.b_hist.window(), v.blob_hist, obs["box"])
            scored.append([v, p])

        # --- B: wymagamy fizycznie wykrytej lampy należącej do auta i ciągłości
        for item in scored:
            v, p = item

            if not v.lamps:
                if p != 0.5:
                    item[1] = 0.47
                v.blink_cells = []
                v.consecutive_valid_frames = max(0, v.consecutive_valid_frames - 2)
                continue

            keep = [
                l for l in v.lamps
                if l[3] >= v.box[1]
                   and (
                           _inside(_center(l), v.box)
                           or not any(
                       _inside(_center(l), o.box)
                       for o, _ in scored if o is not v
                   )
                   )
            ]

            if not keep:
                item[1] = 0.47
                v.blink_cells = []
                v.consecutive_valid_frames = max(0, v.consecutive_valid_frames - 2)
            else:
                if p >= 0.70:
                    v.consecutive_valid_frames += 1
                else:
                    v.consecutive_valid_frames = max(0, v.consecutive_valid_frames - 1)

            v.lamps = keep

        # --- C: dowody, czasowa spójność oraz histereza
        k = self.assess_every
        min_required_frames = int(self.fps * 0.8)  # Wymóg min. 0.8s ciągłego migania

        for v, p in scored:
            v.last_p = p

            effective_p = p
            if v.consecutive_valid_frames < min_required_frames:
                effective_p = 0.47

            v.evidence = float(np.clip(
                v.evidence * self.decay ** k + logit(effective_p),
                self.l_min,
                self.l_max
            ))

            if v.state == "UNKNOWN" and v.evidence > self.on_thr and v.consecutive_valid_frames >= min_required_frames:
                v.state = "CONFIRMED"
            elif v.state == "CONFIRMED" and (v.evidence < self.off_thr or v.consecutive_valid_frames < min_required_frames / 2):
                v.state = "UNKNOWN"

        # --- D: sprzątanie aut, których dawno nie widać
        for tid in [t for t, v in self.vehicles.items()
                    if self.frame_idx - v.last_seen > self.max_missing]:
            del self.vehicles[tid]

        self.frame_idx += 1
        return list(self.vehicles.values())

    def hold(self, n):
        """Obsługa gubienia klatek (próbka-podtrzymanie)."""
        last = self.frame_idx - 1
        for v in self.vehicles.values():
            if v.last_seen != last or not len(v.r_hist) or not v.blob_hist:
                continue
            r, b = v.r_hist.window()[-1].copy(), v.b_hist.window()[-1].copy()
            blobs = v.blob_hist[-1]
            for _ in range(n):
                v.r_hist.append(r)
                v.b_hist.append(b)
                v.blob_hist.append(blobs)
            v.last_seen = last + n
        self.frame_idx += n

    def confirmed(self):
        """Auta uznane za uprzywilejowane."""
        return [v for v in self.vehicles.values() if v.state == "CONFIRMED"]