"""Latency aggregation shared by the HUD and benchmark script."""

from collections import deque
from dataclasses import dataclass
from math import ceil, isfinite


@dataclass(frozen=True)
class LatencySummary:
    count: int
    mean_ms: float
    p95_ms: float
    fps: float


def percentile(values, fraction):
    samples = sorted(float(value) for value in values if isfinite(float(value)))
    if not samples:
        return 0.0
    fraction = min(1.0, max(0.0, float(fraction)))
    index = min(len(samples) - 1, max(0, ceil(fraction * len(samples)) - 1))
    return samples[index]


class TimingSeries:
    """Bounded rolling latency samples with mean, p95 and reciprocal FPS."""

    def __init__(self, window: int = 120):
        if int(window) < 1:
            raise ValueError("Timing цонхны хэмжээ эерэг байна.")
        self._samples = deque(maxlen=int(window))

    def add(self, milliseconds):
        value = float(milliseconds)
        if value < 0 or not isfinite(value):
            raise ValueError("Хугацаа сөрөг бус төгсгөлөг байна.")
        self._samples.append(value)

    def clear(self):
        self._samples.clear()

    def __len__(self):
        return len(self._samples)

    def summary(self) -> LatencySummary:
        if not self._samples:
            return LatencySummary(0, 0.0, 0.0, 0.0)
        mean = sum(self._samples) / len(self._samples)
        return LatencySummary(
            count=len(self._samples),
            mean_ms=mean,
            p95_ms=percentile(self._samples, 0.95),
            fps=(1000.0 / mean) if mean > 0 else 0.0,
        )
