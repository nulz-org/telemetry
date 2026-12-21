"""Bounded per-callsite state for time-series formula primitives (deriv, ema)."""

from __future__ import annotations

import math
from collections import deque

MAX_STATEFUL_HISTORY = 256
_MIN_DERIV_POINTS = 2
_MIN_DERIV_DT_S = 1e-6


class StatefulEvalContext:
    """Bounded per-callsite state for time-series formula primitives (deriv, ema)."""

    def __init__(self) -> None:
        self._deriv_hist: dict[int, deque[tuple[float, float]]] = {}
        self._ema_state: dict[int, tuple[float, float]] = {}

    def reset(self) -> None:
        self._deriv_hist.clear()
        self._ema_state.clear()

    def step_deriv(
        self,
        slot_id: int,
        value: float,
        window_s: float,
        timestamp: float | None,
    ) -> float | None:
        if (
            timestamp is None
            or not (math.isfinite(timestamp) and math.isfinite(value) and math.isfinite(window_s))
            or window_s <= 0.0
        ):
            return None
        hist = self._deriv_hist.get(slot_id)
        if hist is None:
            new_hist: deque[tuple[float, float]] = deque(maxlen=MAX_STATEFUL_HISTORY)
            self._deriv_hist[slot_id] = new_hist
            hist = new_hist
        elif hist and timestamp < hist[-1][0]:
            hist.clear()
        if hist and timestamp == hist[-1][0]:
            hist[-1] = (timestamp, value)
        else:
            hist.append((timestamp, value))
        cutoff = timestamp - window_s
        while len(hist) > _MIN_DERIV_POINTS and hist[1][0] <= cutoff:
            hist.popleft()
        t0, v0 = hist[0]
        dt = timestamp - t0
        if dt <= _MIN_DERIV_DT_S:
            return None
        rate = (value - v0) / dt
        return rate if math.isfinite(rate) else None

    def step_ema(
        self,
        slot_id: int,
        value: float,
        tau_s: float,
        timestamp: float | None,
    ) -> float | None:
        if not (math.isfinite(value) and math.isfinite(tau_s)) or tau_s < 0.0:
            return None
        if tau_s == 0.0 or timestamp is None or not math.isfinite(timestamp):
            if timestamp is not None and math.isfinite(timestamp):
                self._ema_state[slot_id] = (timestamp, value)
            return value
        prev = self._ema_state.get(slot_id)
        if prev is None or timestamp < prev[0]:
            self._ema_state[slot_id] = (timestamp, value)
            return value
        dt = timestamp - prev[0]
        if dt <= 0.0:
            return prev[1]
        alpha = 1.0 - math.exp(-dt / tau_s)
        smoothed = prev[1] + alpha * (value - prev[1])
        if not math.isfinite(smoothed):
            return None
        self._ema_state[slot_id] = (timestamp, smoothed)
        return smoothed


__all__ = [
    "MAX_STATEFUL_HISTORY",
    "StatefulEvalContext",
]
