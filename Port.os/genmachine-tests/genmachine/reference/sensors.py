"""Sensor logic: reading validation, streaming anomaly detection, diagnostics, alert levels."""
from __future__ import annotations

import bisect
import math
import statistics

from genmachine import budgets, spec

REQUIRED_FIELDS = ("sensor_id", "type", "value", "unit", "ts")
SNAPSHOT_FIELDS = ("temperature", "vibration", "pressure", "flow", "current")


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def validate_reading(reading: dict, now: float) -> dict:
    missing = [k for k in REQUIRED_FIELDS if k not in reading]
    if missing:
        return {"code": "missing_field", "fields": missing}
    meta = spec.SENSOR_TYPES.get(reading["type"])
    if meta is None:
        return {"code": "unknown_type"}
    if not _is_number(reading["value"]):
        return {"code": "non_numeric"}
    if reading["unit"] != meta["unit"]:
        return {"code": "wrong_unit"}
    lo, hi = meta["physical"]
    if not lo <= reading["value"] <= hi:
        return {"code": "out_of_range"}
    if now - reading["ts"] > budgets.STALE_AFTER_S:
        return {"code": "stale"}
    return {"code": "ok"}


def detect_anomalies(values: list[float], sensor_type: str | None = None,
                     warmup: int = budgets.ANOMALY_WARMUP, spike_z: float = budgets.SPIKE_Z,
                     drift_sigma: float = budgets.DRIFT_SIGMA, burst_ratio: float = budgets.BURST_RATIO,
                     stuck_samples: int = budgets.STUCK_SAMPLES) -> dict:
    """Online detector. Learns a baseline from the first `warmup` samples, then flags:

    spike        robust z-score of a sample vs. the trailing 120-sample median
    drift        50-sample mean moved away from the baseline mean
    noise_burst  30-sample standard deviation well above the baseline
    stuck        the same value repeated `stuck_samples` times

    Emits one event per episode: {"type", "index"} when a flag turns on.
    """
    median_w, mean_w, std_w = 120, 50, 30
    n = len(values)
    if n <= warmup or warmup < median_w:
        return {"events": []}
    base = values[:warmup]
    med = statistics.median(base)
    sigma = 1.4826 * statistics.median([abs(v - med) for v in base]) or 1e-9
    base_mean = math.fsum(base) / warmup

    window = sorted(values[warmup - median_w:warmup])
    s_mean = math.fsum(values[warmup - mean_w:warmup])
    s1 = math.fsum(values[warmup - std_w:warmup])
    s2 = math.fsum(v * v for v in values[warmup - std_w:warmup])
    run = 1
    active = dict.fromkeys(("spike", "drift", "noise_burst", "stuck"), False)
    events = []
    for i in range(warmup, n):
        x = values[i]
        s_mean += x - values[i - mean_w]
        old = values[i - std_w]
        s1 += x - old
        s2 += x * x - old * old
        mid = len(window) // 2
        median = window[mid] if len(window) % 2 else 0.5 * (window[mid - 1] + window[mid])
        var = max(s2 / std_w - (s1 / std_w) ** 2, 0.0)
        run = run + 1 if x == values[i - 1] else 1
        flags = {
            "spike": abs(x - median) / sigma > spike_z,
            "drift": abs(s_mean / mean_w - base_mean) / sigma > drift_sigma,
            "noise_burst": math.sqrt(var) / sigma > burst_ratio,
            "stuck": run >= stuck_samples,
        }
        for kind, on in flags.items():
            if on and not active[kind]:
                events.append({"type": kind, "index": i})
            active[kind] = on
        bisect.insort(window, x)
        del window[bisect.bisect_left(window, values[i - median_w])]
    return {"events": events}


def diagnose(snapshot: dict) -> dict:
    for field in SNAPSHOT_FIELDS:
        v = snapshot.get(field)
        lo, hi = spec.SENSOR_TYPES[field]["physical"]
        if not _is_number(v) or not lo <= v <= hi:
            return {"fault": "sensor_fault", "field": field}
    lim = spec.DIAG_LIMITS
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
    warn_hi, crit_hi, hyst = spec.alert_thresholds(sensor_type)
    if value > crit_hi or (prev == "critical" and value > crit_hi - hyst):
        return {"state": "critical"}
    if value > warn_hi or (prev in ("warn", "critical") and value > warn_hi - hyst):
        return {"state": "warn"}
    return {"state": "ok"}
