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
    lamps: list = field(default_factory=list)        # [(x1, y1, x2, y2, 'r'/'b'/'w', Hz)]
    blink_cells: list = field(default_factory=list)  # do debugowania
    analyzed_box: tuple = None       # box z marginesem, w którym liczono siatkę
    first_seen: int = 0
    last_seen: int = 0
    prior_lo: float = 0.0            # log-odds priora

    def __post_init__(self):
        self.r_hist = RingBuffer(self.maxlen, self.grid)
        self.b_hist = RingBuffer(self.maxlen, self.grid)
        self.w_hist = RingBuffer(self.maxlen, self.grid)
        self.blob_hist = deque(maxlen=self.maxlen)

    @property
    def probability(self):
        return 1 / (1 + math.exp(-self.evidence))

    @property
    def confidence(self):
        return 1 / (1 + math.exp(-(self.evidence + self.prior_lo)))

    @property
    def confidence_level(self):
        c = self.confidence
        return "wysoka" if c >= 0.8 else "srednia" if c >= 0.5 else "niska" if c >= 0.2 else "brak"


class RingBuffer:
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
        if self.count < self.n:
            return self.buf[:self.count]
        return self.buf[self.pos:self.pos + self.n]

    def __len__(self):
        return self.count


def _center(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def _inside(pt, b):
    return b is not None and b[0] <= pt[0] <= b[2] and b[1] <= pt[1] <= b[3]


class EmergencyPipeline:
    def __init__(self, analyzer, fps=30.0, decay=0.97, l_min=-3.0, l_max=6.0,
                 on_thr=1.8, off_thr=0.7, max_missing_s=1.0, assess_every=3, prior=0.05):
        """
        decay         - wygaszanie starych dowodów (0.97)
        on_thr        - próg wejścia w CONFIRMED (1.8 - wysoka czułość)
        off_thr       - próg wyjścia z CONFIRMED (0.7)
        max_missing_s - czas podtrzymania widoczności (s)
        """
        self.an = analyzer
        self.decay = decay
        self.l_min, self.l_max = l_min, l_max
        self.on_thr = on_thr
        self.off_thr = off_thr
        self.max_missing = int(fps * max_missing_s)
        self.assess_every = assess_every
        self.prior_lo = logit(prior)
        self.vehicles = {}
        self.frame_idx = 0

    def process(self, frame, detections):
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
            v.w_hist.append(obs["w"])
            v.blob_hist.append(obs["blobs"])

            if (self.frame_idx - v.first_seen) % self.assess_every:
                continue

            p, v.lamps, v.blink_cells = self.an.assess(
                v.r_hist.window(), v.b_hist.window(), v.w_hist.window(), v.blob_hist, obs["box"]
            )
            scored.append([v, p])

        for item in scored:
            v, p = item

            if not v.lamps:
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

        k = self.assess_every

        for v, p in scored:
            v.last_p = p

            v.evidence = float(np.clip(
                v.evidence * (self.decay ** k) + logit(p),
                self.l_min,
                self.l_max
            ))

            if v.state == "UNKNOWN" and v.evidence > self.on_thr:
                v.state = "CONFIRMED"
            elif v.state == "CONFIRMED" and v.evidence < self.off_thr:
                v.state = "UNKNOWN"

        for tid in [t for t, v in self.vehicles.items()
                    if self.frame_idx - v.last_seen > self.max_missing]:
            del self.vehicles[tid]

        self.frame_idx += 1
        return list(self.vehicles.values())

    def hold(self, n):
        last = self.frame_idx - 1
        for v in self.vehicles.values():
            if v.last_seen != last or not len(v.r_hist) or not v.blob_hist:
                continue
            r, b, w = v.r_hist.window()[-1].copy(), v.b_hist.window()[-1].copy(), v.w_hist.window()[-1].copy()
            blobs = v.blob_hist[-1]
            for _ in range(n):
                v.r_hist.append(r)
                v.b_hist.append(b)
                v.w_hist.append(w)
                v.blob_hist.append(blobs)
            v.last_seen = last + n
        self.frame_idx += n

    def confirmed(self):
        return [v for v in self.vehicles.values() if v.state == "CONFIRMED"]