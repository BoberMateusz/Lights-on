"""
Stan aut i decyzja "pojazd uprzywilejowany" (Wysoka czułość dla USA / EU).
"""
import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np


def logit(p, eps=1e-3):
    p = min(max(p, eps), 1 - eps)
    return math.log(p / (1 - p))


@dataclass
class Vehicle:
    track_id: int
    box: tuple
    maxlen: int
    grid: tuple = (4, 4)
    evidence: float = 0.0
    state: str = "UNKNOWN"
    last_p: float = 0.5
    lamps: list = field(default_factory=list)
    blink_cells: list = field(default_factory=list)
    analyzed_box: tuple = None
    first_seen: int = 0
    last_seen: int = 0
    prior_lo: float = 0.0
    consecutive_valid_frames: int = 0

    def __post_init__(self):
        self.r_hist = RingBuffer(self.maxlen, self.grid)
        self.b_hist = RingBuffer(self.maxlen, self.grid)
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


def _adjacent(a, b):
    """True when two vehicle boxes touch / nearly touch side by side."""
    gap_x = max(a[0] - b[2], b[0] - a[2])
    overlap_y = min(a[3], b[3]) - max(a[1], b[1])
    return gap_x <= 0.25 * min(a[2] - a[0], b[2] - b[0]) and overlap_y > 0


class EmergencyPipeline:
    def __init__(self, analyzer, fps=30.0, decay=0.97, l_min=-3.0, l_max=6.0,
                 on_thr=1.8, off_thr=0.7, max_missing_s=0.6, assess_every=2, prior=0.05, confirm_min_s=0.8):
        self.an = analyzer
        self.decay, self.l_min, self.l_max = decay, l_min, l_max
        self.on_thr, self.off_thr = on_thr, off_thr
        self.max_missing = int(fps * max_missing_s)
        self.assess_every = assess_every
        self.prior_lo = logit(prior)
        self.vehicles = {}
        self.frame_idx = 0
        self.fps = fps
        # Number of consecutive valid ASSESSMENTS (not frames) needed before CONFIRMED
        self.min_required = max(3, math.ceil(confirm_min_s * fps / assess_every))

    def process(self, frame, detections):
        active_ids = {tid for tid, _ in detections}

        for tid in list(self.vehicles.keys()):
            if tid not in active_ids and (self.frame_idx - self.vehicles[tid].last_seen > self.max_missing):
                del self.vehicles[tid]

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

        for item in scored:
            v, p = item

            if not v.lamps:
                if p != 0.5:
                    item[1] = self.an.p_no_blink
                v.blink_cells = []
                v.consecutive_valid_frames = max(0, v.consecutive_valid_frames - 1)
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
                item[1] = self.an.p_no_blink
                v.blink_cells = []
                v.consecutive_valid_frames = max(0, v.consecutive_valid_frames - 1)
            else:
                if p >= 0.60:
                    v.consecutive_valid_frames += 1
                else:
                    v.consecutive_valid_frames = max(0, v.consecutive_valid_frames - 1)

            v.lamps = keep

        # Glow / reflection of a strong flasher on an ADJACENT vehicle (e.g. an ambulance
        # lighting up the car next to it): that car only gets a weak, borrowed signal.
        # Keep the evidence on the vehicle that really owns the lamps.
        for item in scored:
            v = item[0]
            if not v.lamps:
                continue
            for o, _ in scored:
                if (o is not v and len(o.lamps) >= 3 * len(v.lamps)
                        and _adjacent(v.box, o.box)):
                    item[1] = self.an.p_no_blink
                    v.lamps, v.blink_cells = [], []
                    v.consecutive_valid_frames = max(0, v.consecutive_valid_frames - 1)
                    break

        k = self.assess_every
        min_required_frames = self.min_required

        for v, p in scored:
            v.last_p = p

            # Positive evidence starts accumulating once half of the required streak
            # is reached (rejects one-off noise, but avoids paying the latency twice).
            effective_p = p
            if v.consecutive_valid_frames < min_required_frames // 2:
                effective_p = min(p, 0.5)

            v.evidence = float(np.clip(
                v.evidence * self.decay ** k + logit(effective_p),
                self.l_min,
                self.l_max
            ))

            if v.state == "UNKNOWN" and v.evidence > self.on_thr and v.consecutive_valid_frames >= min_required_frames:
                v.state = "CONFIRMED"
            elif v.state == "CONFIRMED" and (v.evidence < self.off_thr or v.consecutive_valid_frames < 2):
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
            r, b = v.r_hist.window()[-1].copy(), v.b_hist.window()[-1].copy()
            blobs = v.blob_hist[-1]
            for _ in range(n):
                v.r_hist.append(r)
                v.b_hist.append(b)
                v.blob_hist.append(blobs)
            v.last_seen = last + n
        self.frame_idx += n

    def confirmed(self):
        return [v for v in self.vehicles.values() if v.state == "CONFIRMED"]

def pipeline_from_config(cfg, analyzer, fps):
    """Builds the EmergencyPipeline with all thresholds taken from config.py."""
    return EmergencyPipeline(
        analyzer=analyzer, fps=fps, decay=cfg.DECAY_RATE,
        l_min=cfg.EVIDENCE_MIN, l_max=cfg.EVIDENCE_MAX,
        on_thr=cfg.CONFIRMED_ON_THRESHOLD, off_thr=cfg.CONFIRMED_OFF_THRESHOLD,
        assess_every=cfg.ASSESS_EVERY_N_FRAMES, prior=cfg.PRIOR_EMERGENCY_PROB,
        confirm_min_s=cfg.CONFIRM_MIN_SECONDS,
    )
