"""Realm 3 · Data & Sensors — apps: IoT Monitor, Anomaly Detect, Machine Diagnostics (2,000 cases).

  reading_validation   500   5 sensor types x 100 readings (half carry one defect)
  anomaly              800   5 types x 4 shapes x 4 severities x 10 seeds
  normal_stream        200   healthy streams that must raise no events
  diagnosis            200   5 fault signatures x 40 multi-sensor snapshots
  alert_hysteresis     300   5 types x 3 levels x 20 (half test hysteresis holds)
"""
from __future__ import annotations

import math

from genmachine import budgets, spec
from genmachine.cases import Case, rng_for

APP_IOT = "IoT Monitor"
APP_ANOM = "Anomaly Detect"
APP_DIAG = "Machine Diagnostics"

NOW = 1_800_000_000
DEFECTS = ["ok"] * 5 + ["out_of_range", "non_numeric", "wrong_unit", "missing_field", "stale"]
UNITS = ["°C", "°F", "K", "g", "m/s²", "bar", "psi", "kPa", "L/min", "m³/h", "A", "mA"]

SHAPES = ["spike", "drift", "stuck", "noise_burst"]
SEVERITIES = ["low", "medium", "high", "critical"]
MAGNITUDE = {
    "spike": {"low": 12, "medium": 16, "high": 22, "critical": 30},      # added sigmas, one sample
    "drift": {"low": 4, "medium": 6, "high": 10, "critical": 16},        # sigmas reached at stream end
    "noise_burst": {"low": 3, "medium": 5, "high": 8, "critical": 12},   # extra noise std, in sigmas
    "stuck": {"low": 25, "medium": 50, "high": 100, "critical": 200},    # frozen samples
}
STREAM_LEN, INJECT_AT, BURST_LEN = 600, 400, 60
FAULTS = ["bearing_wear", "overheating", "cavitation", "overload", "sensor_fault"]


# ── Reading validation ───────────────────────────────────────────────────────

def reading_validation() -> list[Case]:
    cases = []
    for stype, meta in spec.SENSOR_TYPES.items():
        lo, hi = meta["physical"]
        for i in range(100):
            r = rng_for("r3-read", stype, i)
            defect = DEFECTS[i % len(DEFECTS)]
            reading = {
                "sensor_id": f"{spec.SENSOR_PREFIX[stype]}-{r.randint(1, 24):02d}",
                "type": stype,
                "value": round(r.uniform(lo, hi), 3),
                "unit": meta["unit"],
                "ts": NOW - r.randint(0, 60),
            }
            if defect == "out_of_range":
                span = (hi - lo) * r.uniform(0.05, 0.5)
                reading["value"] = round(hi + span if r.random() < 0.5 else lo - span, 3)
            elif defect == "non_numeric":
                reading["value"] = r.choice([None, "NaN", "n/a", "", "--"])
            elif defect == "wrong_unit":
                reading["unit"] = r.choice([u for u in UNITS if u != meta["unit"]])
            elif defect == "missing_field":
                del reading[r.choice(["sensor_id", "type", "value", "unit", "ts"])]
            elif defect == "stale":
                reading["ts"] = NOW - r.randint(budgets.STALE_AFTER_S + 1, 86_400)
            cases.append(Case(f"r3-read-{stype}-{i:03d}", 3, APP_IOT, "reading_validation",
                              {"reading": reading, "now": NOW}, {"code": defect}))
    return cases


# ── Anomaly streams ──────────────────────────────────────────────────────────

def make_stream(params: dict) -> list[float]:
    """Healthy signal (baseline + slow cycle + noise), with one injected anomaly."""
    stype, shape, sev = params["sensor_type"], params["shape"], params.get("severity")
    lo, hi = spec.SENSOR_TYPES[stype]["normal"]
    mu, sigma = (lo + hi) / 2, 0.02 * (hi - lo)
    n, k = params["length"], params["inject_at"]
    r = rng_for("stream", stype, shape, sev, params["seed"])
    phase = r.uniform(0, 2 * math.pi)
    vals = [mu + 0.5 * sigma * math.sin(2 * math.pi * i / 200 + phase) + r.gauss(0, sigma) for i in range(n)]
    sign = r.choice((-1, 1))
    if shape == "spike":
        vals[k] += sign * MAGNITUDE["spike"][sev] * sigma
    elif shape == "drift":
        m = MAGNITUDE["drift"][sev]
        for i in range(k, n):
            vals[i] += sign * m * sigma * (i - k) / (n - 1 - k)
    elif shape == "noise_burst":
        m = MAGNITUDE["noise_burst"][sev]
        for i in range(k, min(n, k + BURST_LEN)):
            vals[i] += r.gauss(0, m * sigma)
    elif shape == "stuck":
        frozen = vals[k - 1]
        for i in range(k, min(n, k + MAGNITUDE["stuck"][sev])):
            vals[i] = frozen
    return [round(v, 6) for v in vals]


def anomaly() -> list[Case]:
    cases = []
    for stype in spec.SENSOR_TYPES:
        for shape in SHAPES:
            for sev in SEVERITIES:
                for seed in range(10):
                    cases.append(Case(f"r3-anom-{stype}-{shape}-{sev}-{seed}", 3, APP_ANOM, "anomaly",
                                      {"sensor_type": stype, "shape": shape, "severity": sev, "seed": seed,
                                       "length": STREAM_LEN, "inject_at": INJECT_AT},
                                      {"type": shape, "max_lag": budgets.ANOMALY_MAX_LAG[shape]}))
    return cases


def normal_stream() -> list[Case]:
    return [
        Case(f"r3-normal-{stype}-{seed:02d}", 3, APP_ANOM, "normal_stream",
             {"sensor_type": stype, "shape": "none", "severity": None, "seed": seed,
              "length": STREAM_LEN, "inject_at": INJECT_AT},
             {"events": []})
        for stype in spec.SENSOR_TYPES for seed in range(40)
    ]


# ── Machine diagnostics ──────────────────────────────────────────────────────

def diagnosis() -> list[Case]:
    cases = []
    for fault in FAULTS:
        for i in range(40):
            r = rng_for("r3-diag", fault, i)
            snap = {
                "temperature": round(r.uniform(40, 70), 2),
                "vibration": round(r.uniform(0.3, 1.5), 3),
                "pressure": round(r.uniform(3, 7), 2),
                "flow": round(r.uniform(80, 180), 1),
                "current": round(r.uniform(4, 12), 2),
            }
            if fault == "bearing_wear":
                snap.update(vibration=round(r.uniform(3.5, 8), 3), temperature=round(r.uniform(60, 85), 2))
            elif fault == "overheating":
                snap.update(temperature=round(r.uniform(95, 125), 2))
            elif fault == "cavitation":
                snap.update(pressure=round(r.uniform(0.3, 1.2), 2), flow=round(r.uniform(20, 50), 1),
                            vibration=round(r.uniform(1.5, 2.8), 3))
            elif fault == "overload":
                snap.update(current=round(r.uniform(17.5, 24), 2), temperature=round(r.uniform(70, 88), 2))
            else:
                snap[r.choice(list(snap))] = r.choice([None, -999.0, 9999.0])
            cases.append(Case(f"r3-diag-{fault}-{i:02d}", 3, APP_DIAG, "diagnosis",
                              {"snapshot": snap}, {"fault": fault}))
    return cases


# ── Alert levels with hysteresis ─────────────────────────────────────────────

def alert_hysteresis() -> list[Case]:
    """Expected levels come from where the value is placed, not from the reference code.

    critical: above crit_hi, or previously critical and within the hysteresis band below it
    warn:     above warn_hi, or previously warn/critical and within the band below warn_hi
    ok:       otherwise
    """
    cases = []
    for stype in spec.SENSOR_TYPES:
        warn_hi, crit_hi, hyst = spec.alert_thresholds(stype)
        normal_lo = spec.SENSOR_TYPES[stype]["normal"][0]
        eps = hyst * 0.05
        for level in ("ok", "warn", "critical"):
            for i in range(20):
                r = rng_for("r3-alert", stype, level, i)
                hold = i % 2 == 1
                if level == "critical":
                    if hold:
                        prev, value = "critical", r.uniform(crit_hi - hyst + eps, crit_hi - eps)
                    else:
                        prev, value = r.choice(["ok", "warn", "critical"]), r.uniform(crit_hi + eps, crit_hi + 5 * hyst)
                elif level == "warn":
                    if hold:
                        prev, value = r.choice(["warn", "critical"]), r.uniform(warn_hi - hyst + eps, warn_hi - eps)
                    else:
                        prev, value = r.choice(["ok", "warn", "critical"]), r.uniform(warn_hi + eps, crit_hi - hyst - eps)
                else:
                    if hold:
                        prev, value = "ok", r.uniform(warn_hi - hyst + eps, warn_hi - eps)
                    else:
                        prev, value = r.choice(["ok", "warn", "critical"]), r.uniform(normal_lo, warn_hi - hyst - eps)
                cases.append(Case(f"r3-alert-{stype}-{level}-{i:02d}", 3, APP_IOT, "alert_hysteresis",
                                  {"sensor_type": stype, "prev": prev, "value": round(value, 6), "hold": hold},
                                  {"state": level}))
    return cases


def all_cases() -> list[Case]:
    return reading_validation() + anomaly() + normal_stream() + diagnosis() + alert_hysteresis()
