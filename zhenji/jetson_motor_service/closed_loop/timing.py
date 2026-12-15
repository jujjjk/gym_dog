"""Absolute periods and conservative receive-time clock mapping, no wall clock."""
from collections import deque
from dataclasses import dataclass
import math


class DeadlineClock:
    def __init__(self, epoch_ns, period_ns=20_000_000):
        if period_ns <= 0:
            raise ValueError('period')
        self.epoch_ns, self.period_ns, self.cycle = epoch_ns, period_ns, 1
        self.missed = 0

    @property
    def next_ns(self):
        return self.epoch_ns + self.cycle*self.period_ns

    def advance(self, finished_ns):
        steps = max(1, (finished_ns-self.next_ns)//self.period_ns+1)
        self.cycle += steps
        self.missed += steps-1
        return self.next_ns


@dataclass(frozen=True)
class ClockEstimate:
    offset_us: float
    error_us: float
    reference_host_us: float
    valid_until_us: float
    drift_ppm: float
    boot: int

    def board_time(self, host_us):
        if not self.reference_host_us <= host_us <= self.valid_until_us:
            raise RuntimeError('clock estimate expired or extrapolates backwards')
        value = host_us+self.offset_us
        return round(value) & 0xffffffff

    def uncertainty(self, host_us):
        self.board_time(host_us)
        return self.error_us + abs(host_us-self.reference_host_us)*self.drift_ppm/1e6


class ClockMapper:
    """Intersect offset intervals; grow by an explicit drift bound.

    No assumption of symmetric links: offset is in [board_tx-host_rx,
    board_rx-host_tx]. The entire interval is retained as uncertainty.
    Times passed here are unwrapped microseconds; reset/boot changes discard history.
    """
    def __init__(self, *, drift_ppm=200., max_error_us=250., ttl_us=100_000):
        if not all(math.isfinite(x) and x > 0 for x in (drift_ppm,max_error_us,ttl_us)):
            raise ValueError('clock limits')
        self.drift_ppm, self.max_error_us, self.ttl_us = drift_ppm,max_error_us,ttl_us
        self.samples = deque(maxlen=16)
        self.boot = None

    def observe(self, host_tx, board_rx, board_tx, host_rx, boot):
        if boot != self.boot:
            self.samples.clear()
            self.boot = boot
        if (not boot or not all(math.isfinite(x) for x in (host_tx,board_rx,board_tx,host_rx))
                or host_rx < host_tx or board_tx < board_rx or
                board_tx-board_rx > host_rx-host_tx+1.):
            self.samples.clear()
            raise ValueError('invalid clock exchange')
        if self.samples and host_rx <= self.samples[-1][0]:
            self.samples.clear()
            raise ValueError('clock reset or out of order')
        self.samples.append((host_rx, board_tx-host_rx, board_rx-host_tx))

    def estimate(self, now_us):
        if len(self.samples) < 4 or not self.samples[-1][0] <= now_us <= self.samples[-1][0]+self.ttl_us:
            raise RuntimeError('insufficient or expired clock evidence')
        samples = list(self.samples)
        lower, upper = -float('inf'), float('inf')
        while len(samples) >= 4:
            lower, upper = -float('inf'), float('inf')
            for stamp, lo, hi in samples:
                growth = (now_us-stamp)*self.drift_ppm/1e6
                lower, upper = max(lower,lo-growth),min(upper,hi+growth)
            if lower <= upper:
                break
            samples.pop(0)
        if lower > upper and (lower - upper) <= 500.0:
            recent = list(self.samples)[-4:]
            mids = sorted((lo + hi) / 2 for _, lo, hi in recent)
            med = mids[len(mids) // 2]
            inliers = sorted(recent, key=lambda s: abs((s[1] + s[2]) / 2 - med))[:3]
            lower = min(lo - (now_us - st) * self.drift_ppm / 1e6 for st, lo, hi in inliers)
            upper = max(hi + (now_us - st) * self.drift_ppm / 1e6 for st, lo, hi in inliers)
        if lower > upper or (upper-lower)/2 > self.max_error_us:
            raise RuntimeError('clock inconsistent or uncertainty exceeds budget')
        return ClockEstimate((lower+upper)/2,(upper-lower)/2,now_us,
                             self.samples[-1][0]+self.ttl_us,self.drift_ppm,self.boot)


class Unwrap32:
    def __init__(self):
        self.boot = self.last = None
        self.value = 0

    def update(self, tick, boot):
        if boot != self.boot:
            self.boot,self.last,self.value=boot,tick,tick
        else:
            delta=(tick-self.last)&0xffffffff
            if delta >= 0x80000000:
                raise RuntimeError('clock regression; re-handshake required')
            self.value += delta
            self.last = tick
        return self.value
