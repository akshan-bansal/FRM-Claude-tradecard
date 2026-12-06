"""What the agent owns: settings, installed apps, process state, live sensors and alerts.

Settings and the app registry persist as JSON in the state folder (written atomically).
Process state, sensors and alerts live in memory and reset on restart.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path

from portos_agent import contract
from portos_agent.logic.control import validate_config
from portos_agent.logic.sensors import LEVEL_RANK, StreamDetector, alert_state

log = logging.getLogger("portos_agent")
MAX_ALERTS = 500


class DeviceState:
    def __init__(self, state_dir: Path):
        self.dir = Path(state_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()

        self.config = dict(contract.CONFIG_DEFAULTS)
        for key, value in (self._load("config.json") or {}).items():
            if validate_config(key, value)["code"] == "ok":
                self.config[key] = value
            else:
                log.warning("ignoring invalid stored setting %s=%r", key, value)

        self.apps = self._load("apps.json") or {app: {"version": "1.0.0", "previous": None} for app in contract.APPS}
        self.process = {"state": "idle", "guard_open": False}
        self.sensors: dict[str, dict] = {}
        self.alerts: list[dict] = []
        self._detectors: dict[str, StreamDetector] = {}
        self._next_alert = 1

    # ── persistence ──────────────────────────────────────────────────────────
    def _load(self, name: str):
        path = self.dir / name
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, json.JSONDecodeError) as err:
            backup = path.with_suffix(f".corrupt-{int(time.time())}")
            os.replace(path, backup)
            log.error("could not read %s (%s); moved it to %s and started from defaults", path, err, backup.name)
            return None

    def _save(self, name: str, data) -> None:
        tmp = self.dir / f"{name}.tmp"
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.dir / name)

    def save_config(self) -> None:
        self._save("config.json", self.config)

    def save_apps(self) -> None:
        self._save("apps.json", self.apps)

    def set_config(self, changes: dict) -> None:
        with self.lock:
            self.config.update(changes)
            if any(k.startswith("sensors.") for k in changes):
                self._detectors.clear()          # new detector settings: relearn baselines
            self.save_config()

    # ── sensors and alerts ───────────────────────────────────────────────────
    def detector_params(self) -> dict:
        c = self.config
        return {"warmup": c["sensors.warmup_samples"], "spike_z": c["sensors.spike_z"],
                "drift_sigma": c["sensors.drift_sigma"], "burst_ratio": c["sensors.burst_ratio"],
                "stuck_samples": c["sensors.stuck_samples"]}

    def ingest(self, reading: dict) -> list[dict]:
        """Record one validated reading. Returns the alerts it raised."""
        sid, stype, value = reading["sensor_id"], reading["type"], float(reading["value"])
        raised = []
        with self.lock:
            prev = self.sensors.get(sid, {}).get("level", "ok")
            level = alert_state(stype, prev, value)["state"]
            if LEVEL_RANK[level] > LEVEL_RANK[prev]:
                raised.append(self._raise(sid, "threshold", level,
                                          f"{sid} {stype} at {value:g} {reading['unit']}", reading["ts"]))
            detector = self._detectors.get(sid)
            if detector is None:
                detector = self._detectors[sid] = StreamDetector(**self.detector_params())
            for event in detector.update(value):
                kind = event["type"].replace("_", " ")
                raised.append(self._raise(sid, f"anomaly:{event['type']}", "warn", f"{sid}: {kind} detected",
                                          reading["ts"]))
            self.sensors[sid] = {"sensor_id": sid, "type": stype, "value": value, "unit": reading["unit"],
                                 "ts": reading["ts"], "level": level,
                                 "baseline_ready": detector.baseline is not None}
        return raised

    def _raise(self, sensor_id: str, kind: str, level: str, message: str, ts: float) -> dict:
        alert = {"id": f"ALR-{self._next_alert:04d}", "sensor_id": sensor_id, "kind": kind, "level": level,
                 "message": message, "ts": ts, "acked": False}
        self._next_alert += 1
        self.alerts.append(alert)
        del self.alerts[:-MAX_ALERTS]
        log.warning("alert %s %s: %s", alert["id"], level, message)
        return alert

    def ack(self, alert_id: str, by: str) -> dict | None:
        with self.lock:
            for alert in self.alerts:
                if alert["id"] == alert_id:
                    alert.update(acked=True, acked_by=by, acked_at=time.time())
                    return dict(alert)
        return None
