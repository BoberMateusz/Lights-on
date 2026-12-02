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
    yellow_box: tuple = None                         # (x1, y1, x2, y2) obejmujący wykryte lampy
    blink_cells: list = field(default_factory=list)  # do debugowania
    analyzed_box: tuple = None       # box z marginesem, w którym liczono siatkę
    first_seen: int = 0
    last_seen: int = 0
    prior_lo: float = 0.0            # log-odds priora (jak często auto jest uprzywilejowane)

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
        """Pewność, że auto jest uprzywilejowane (0..1) = prior + zebrane dowody.
        Twierdzenie Bayesa w log-odds: log-odds(po) = log-odds(prior) + suma dowodów.
        Nowe auto bez dowodów ma pewność = prior (np. 5%), a nie 50%.
        To WYNIK, nie skalibrowane prawdopodobieństwo: sąsiednie klatki nie są
        niezależne, więc dowody są przeszacowane - porównuj auta między sobą,
        nie traktuj 90% jako "myli się 1 raz na 10"."""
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
    def __init__(self, analyzer, fps=30.0, decay=0.99, l_min=-3.0, l_max=6.0,
                 on_thr=2.2, off_thr=1.0, max_missing_s=1.0, assess_every=3, prior=0.05):
        """
        decay    - ile dowodu zostaje po każdej klatce (0.99 -> wygasa w ~1-2 s)
        l_min/max - granice dowodów; l_min nie pozwala zakopać się zbyt głęboko w minusie
        on_thr   - próg wejścia w CONFIRMED (log-odds 3 ~ p 0.95)
        off_thr  - próg wyjścia z CONFIRMED (log-odds 1 ~ p 0.73)
        max_missing_s - po ilu sekundach niewidzenia usuwamy auto
        prior    - zakładany odsetek aut uprzywilejowanych wśród wszystkich; wchodzi tylko
                   do confidence (stan CONFIRMED zależy od samych dowodów). Przy 0.05
                   próg on_thr=3 odpowiada pewności ~51%, a l_max=6 ~95%
        assess_every - ocena okna co N klatek (obserwacja i tak w każdej klatce).
                       Wzór migania nie zmienia się w 33 ms, a ocena to połowa kosztu.
        """
        self.an = analyzer
        self.decay, self.l_min, self.l_max = decay, l_min, l_max
        self.on_thr, self.off_thr = on_thr, off_thr
        self.max_missing = int(fps * max_missing_s)
        self.assess_every = assess_every
        self.prior_lo = logit(prior)
        self.vehicles = {}           # track_id -> Vehicle
        self.frame_idx = 0

    def process(self, frame, detections):
        """
        frame      - klatka BGR
        detections - [(track_id, box)], box = (x1, y1, x2, y2) albo None (cała klatka)
        Zwraca listę wszystkich aut (także niewidocznych w tej klatce, ale jeszcze
        nieusuniętych - sprawdź v.last_seen == pipeline.frame_idx - 1).
        """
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
            # ocena co assess_every klatek (każde auto w innej "fazie", żeby
            # obciążenie rozkładało się równo na klatki)
            if (self.frame_idx - v.first_seen) % self.assess_every:
                continue
            p, v.lamps, v.blink_cells = self.an.assess(
                v.r_hist.window(), v.b_hist.window(), v.blob_hist, obs["box"])
            scored.append([v, p])

        # --- B: wymagamy fizycznie wykrytej lampy należącej do auta
        for item in scored:
            v, p = item

            # Same migające komórki nie wystarczą.
            # Musi istnieć konkretna wykryta plama światła.
            if not v.lamps:
                # p == 0.5 = za mało historii, żeby cokolwiek ocenić: to BRAK dowodu,
                # a nie dowód przeciw (wcześniej każde nowe auto zaczynało od minusa)
                if p != 0.5:
                    item[1] = 0.47
                v.blink_cells = []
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

            v.lamps = keep
        # --- C: dowody + histereza
        # Każde okno dodaje dokładnie jeden dowód.
        k = self.assess_every

        for v, p in scored:
            v.last_p = p

            v.evidence = float(np.clip(
                v.evidence * self.decay ** k + logit(p),
                self.l_min,
                self.l_max
            ))

            if v.state == "UNKNOWN" and v.evidence > self.on_thr:
                v.state = "CONFIRMED"
            elif v.state == "CONFIRMED" and v.evidence < self.off_thr:
                v.state = "UNKNOWN"

        for v in self.vehicles.values():
            if v.state == "CONFIRMED" and v.lamps:
                v.yellow_box = (
                    min(l[0] for l in v.lamps),
                    min(l[1] for l in v.lamps),
                    max(l[2] for l in v.lamps),
                    max(l[3] for l in v.lamps),
                )
            else:
                v.yellow_box = None

        # --- D: sprzątanie aut, których dawno nie widać
        for tid in [t for t, v in self.vehicles.items()
                    if self.frame_idx - v.last_seen > self.max_missing]:
            del self.vehicles[tid]

        self.frame_idx += 1
        return list(self.vehicles.values())

    def hold(self, n):
        """n klatek pominiętych (program nie nadążył, jak bufor kamery gubiący klatki).
        Analiza migania zakłada próbki co 1/fps, więc dziury w historii zawyżyłyby
        liczone Hz. Zamiast dziury powtarzamy ostatni pomiar każdego widocznego auta
        (próbka-podtrzymanie) - oś czasu historii zostaje prawdziwa."""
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
