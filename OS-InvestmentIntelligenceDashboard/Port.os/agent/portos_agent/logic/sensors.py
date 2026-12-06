"""IoT Monitor, Anomaly Detect and Machine Diagnostics logic."""
from __future__ import annotations

import bisect
import math
import statistics
import time
from collections import deque

from portos_agent import contract

REQUIRED_FIELDS = ("sensor_id", "type", "value", "unit", "ts")
SNAPSHOT_FIELDS = ("temperature", "vibration", "pressure", "flow", "current")
LEVEL_RANK = {"ok": 0, "warn": 1, "critical": 2}


def is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def validate_reading(reading: dict, now: float | None = None, stale_after_s: float = contract.STALE_AFTER_S) -> dict:
    missing = [k for k in REQUIRED_FIELDS if k not in reading]
    if missing:
        return {"code": "missing_field", "fields": missing}
    meta = contract.SENSOR_TYPES.get(reading["type"])
    if meta is None:
        return {"code": "unknown_type"}
    if not is_number(reading["value"]):
        return {"code": "non_numeric"}
    if reading["unit"] != meta["unit"]:
        return {"code": "wrong_unit"}
    lo, hi = meta["physical"]
    if not lo <= reading["value"] <= hi:
        return {"code": "out_of_range"}
    if not is_number(reading["ts"]):
        return {"code": "non_numeric"}
    if (time.time() if now is None else now) - reading["ts"] > stale_after_s:
        return {"code": "stale"}
    return {"code": "ok"}


class StreamDetector:
    """Online anomaly detector for one sensor stream.

    Learns a healthy baseline (median, robust sigma, mean) from the first `warmup` samples, then
    flags per sample:
      spike        |x - median of the previous 120 samples| / sigma > spike_z
      drift        |mean of the last 50 samples - baseline mean| / sigma > drift_sigma
      noise_burst  std of the last 30 samples / sigma > burst_ratio
      stuck        the same value `stuck_samples` times in a row
    update() returns one event per episode, when a flag turns on.
    """

    MEAN_W, STD_W = 50, 30

    def __init__(self, warmup: int = 200, spike_z: float = 6.0, drift_sigma: float = 2.0,
                 burst_ratio: float = 2.0, stuck_samples: int = 20):
        self.warmup, self.spike_z, self.drift_sigma = warmup, spike_z, drift_sigma
        self.burst_ratio, self.stuck_samples = burst_ratio, stuck_samples
        self.median_w = min(120, warmup)
        self.count = 0
        self.baseline: tuple[float, float] | None = None     # (mean, sigma)
        self._warm: list[float] = []
        self._hist: deque = deque()
        self._sorted: list[float] = []
        self._mean_q: deque = deque()
        self._std_q: deque = deque()
        self._s_mean = self._s1 = self._s2 = 0.0
        self._last: float | None = None
        self._run = 0
        self._active = dict.fromkeys(("spike", "drift", "noise_burst", "stuck"), False)

    def _push_stats(self, x: float) -> None:
        if len(self._mean_q) == self.MEAN_W:
            self._s_mean -= self._mean_q.popleft()
        self._mean_q.append(x)
        self._s_mean += x
        if len(self._std_q) == self.STD_W:
            old = self._std_q.popleft()
            self._s1 -= old
            self._s2 -= old * old
        self._std_q.append(x)
        self._s1 += x
        self._s2 += x * x

    def _push_median(self, x: float) -> None:
        if len(self._hist) == self.median_w:
            old = self._hist.popleft()
            del self._sorted[bisect.bisect_left(self._sorted, old)]
        self._hist.append(x)
        bisect.insort(self._sorted, x)

    def update(self, x: float) -> list[dict]:
        index = self.count
        self.count += 1
        self._run = self._run + 1 if x == self._last else 1
        self._last = x
        if self.baseline is None:
            self._warm.append(x)
            self._push_stats(x)
            self._push_median(x)
            if len(self._warm) == self.warmup:
                med = statistics.median(self._warm)
                sigma = 1.4826 * statistics.median([abs(v - med) for v in self._warm]) or 1e-9
                self.baseline = (math.fsum(self._warm) / len(self._warm), sigma)
                self._warm = []
            return []

        mean0, sigma = self.baseline
        n, mid = len(self._sorted), len(self._sorted) // 2
        median = self._sorted[mid] if n % 2 else 0.5 * (self._sorted[mid - 1] + self._sorted[mid])
        self._push_stats(x)
        var = max(self._s2 / len(self._std_q) - (self._s1 / len(self._std_q)) ** 2, 0.0)
        flags = {
            "spike": abs(x - median) / sigma > self.spike_z,
            "drift": abs(self._s_mean / len(self._mean_q) - mean0) / sigma > self.drift_sigma,
            "noise_burst": math.sqrt(var) / sigma > self.burst_ratio,
            "stuck": self._run >= self.stuck_samples,
        }
        self._push_median(x)
        events = []
        for kind, on in flags.items():
            if on and not self._active[kind]:
                events.append({"type": kind, "index": index})
            self._active[kind] = on
        return events


def detect_anomalies(values: list, sensor_type: str | None = None, **params) -> dict:
    detector = StreamDetector(**params)
    events: list[dict] = []
    for v in values:
        events.extend(detector.update(float(v)))
    return {"events": events}


def diagnose(snapshot: dict) -> dict:
    for name in SNAPSHOT_FIELDS:
        v = snapshot.get(name)
        lo, hi = contract.SENSOR_TYPES[name]["physical"]
        if not is_number(v) or not lo <= v <= hi:
            return {"fault": "sensor_fault", "field": name}
    lim = contract.DIAG_LIMITS
    if snapshot["current"] > lim["overload_current_a"]:
        return {"fault": "overload"}
    if snapshot["temperature"] > lim["overheat_temp_c"]:
        return {"fault": "overheating"}
    if snapshot["pressure"] < lim["cavitation_pressure_bar"] and snapshot["flow"] < lim["cavitation_flow_lpm"]:
        return {"fault": "cavitation"}
    if snapshot["vibration"] > lim["bearing_vibration_g"]:
        return {"fault": "bearing_wear"}
    return {"fault": "normal"}


def alert_state(sensor_type: str, prev: str, value: float) -> dict:
    """Alert level with hysteresis: a level clears only once the value drops a band below its threshold."""
    warn_hi, crit_hi, hyst = contract.alert_thresholds(sensor_type)
    if value > crit_hi or (prev == "critical" and value > crit_hi - hyst):
        return {"state": "critical"}
    if value > warn_hi or (prev in ("warn", "critical") and value > warn_hi - hyst):
        return {"state": "warn"}
    return {"state": "ok"}
