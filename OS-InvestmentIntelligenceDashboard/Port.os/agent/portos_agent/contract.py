"""The device's own copy of the Port.os contract: scopes, apps, sensors, process rules and settings.

The test suite in ../genmachine-tests keeps an independent copy (genmachine/spec.py) and checks
that this agent agrees with it.
"""
from __future__ import annotations

import re

# ── Access ───────────────────────────────────────────────────────────────────
SCOPE_RANK = {"viewer": 0, "operator": 1, "admin": 2}
# Process-control role a token acts as. Admins act as maintenance staff.
ROLE_FOR_SCOPE = {"viewer": "viewer", "operator": "operator", "admin": "maintenance"}

# ── Apps ─────────────────────────────────────────────────────────────────────
APPS = [
    "voice_assistant", "ocr_scanner", "object_detection", "security_monitor", "iot_monitor", "anomaly_detect",
    "machine_diagnostics", "local_ai_chat", "edge_ai_analytics", "data_dashboard", "remote_mgmt",
    "process_control", "app_store",
]
CORE_APPS = {"remote_mgmt", "app_store"}          # removing these would cut off management
APP_ID = re.compile(r"^[a-z][a-z0-9_]{1,40}$")
SEMVER = re.compile(r"^\d{1,4}\.\d{1,4}\.\d{1,4}$")

# ── Sensors ──────────────────────────────────────────────────────────────────
SENSOR_TYPES = {
    "temperature": {"unit": "°C", "normal": (15.0, 80.0), "physical": (-40.0, 150.0)},
    "vibration": {"unit": "g", "normal": (0.0, 2.5), "physical": (0.0, 16.0)},
    "pressure": {"unit": "bar", "normal": (1.0, 8.0), "physical": (0.0, 16.0)},
    "flow": {"unit": "L/min", "normal": (0.0, 200.0), "physical": (0.0, 400.0)},
    "current": {"unit": "A", "normal": (0.0, 15.0), "physical": (0.0, 32.0)},
}
STALE_AFTER_S = 300


def alert_thresholds(sensor_type: str) -> tuple[float, float, float]:
    """(warn above, critical above, hysteresis band) for a sensor type."""
    lo, hi = SENSOR_TYPES[sensor_type]["normal"]
    phys_hi = SENSOR_TYPES[sensor_type]["physical"][1]
    return hi, hi + 0.5 * (phys_hi - hi), 0.03 * (hi - lo)


DIAG_LIMITS = {
    "overload_current_a": 17.0,
    "overheat_temp_c": 90.0,
    "cavitation_pressure_bar": 1.5,
    "cavitation_flow_lpm": 60.0,
    "bearing_vibration_g": 3.0,
}

# ── Process control ──────────────────────────────────────────────────────────
PROCESS_STATES = ("idle", "running", "paused", "fault", "estop")
PROCESS_COMMANDS = ("start", "stop", "pause", "resume", "reset", "estop")
ROLE_RANK = {"viewer": 0, "operator": 1, "maintenance": 2}
# (state, command) -> (next state, minimum role, blocked while a guard door is open).
# E-stop is not listed: it is accepted from every state, for every role.
TRANSITIONS = {
    ("idle", "start"): ("running", "operator", True),
    ("running", "stop"): ("idle", "operator", False),
    ("paused", "stop"): ("idle", "operator", False),
    ("running", "pause"): ("paused", "operator", False),
    ("paused", "resume"): ("running", "operator", True),
    ("fault", "reset"): ("idle", "operator", False),
    ("estop", "reset"): ("idle", "maintenance", True),
}

# ── Network ──────────────────────────────────────────────────────────────────
WIFI_MAX_LOSS = 0.10

# ── Settings ─────────────────────────────────────────────────────────────────
CONFIG_SCHEMA = {
    "voice.wake_threshold": ("float", 0.1, 0.99),
    "voice.stt_model": ("enum", ["tiny.en", "base.en", "small.en"]),
    "voice.tts_voice": ("enum", ["en_US-amy-medium", "en_GB-alan-medium"]),
    "voice.volume_pct": ("int", 0, 100),
    "voice.vad_silence_ms": ("int", 200, 3000),
    "voice.max_command_s": ("int", 2, 20),
    "vision.camera_fps": ("int", 1, 30),
    "vision.resolution": ("enum", ["640x480", "1280x720"]),
    "vision.detect_confidence": ("float", 0.1, 0.95),
    "vision.ocr_lang": ("enum", ["eng", "deu", "spa", "fra", "hin"]),
    "vision.loiter_seconds": ("int", 5, 600),
    "vision.motion_sensitivity": ("float", 0.0, 1.0),
    "sensors.poll_ms": ("int", 50, 60000),
    "sensors.warmup_samples": ("int", 50, 5000),
    "sensors.spike_z": ("float", 3.0, 12.0),
    "sensors.drift_sigma": ("float", 1.0, 10.0),
    "sensors.burst_ratio": ("float", 1.2, 6.0),
    "sensors.stuck_samples": ("int", 5, 500),
    "sensors.retention_days": ("int", 1, 365),
    "sensors.mqtt_qos": ("int", 0, 2),
    "llm.model": ("enum", ["qwen2.5:0.5b", "qwen2.5:1.5b", "llama3.2:1b", "gemma3:1b"]),
    "llm.num_ctx": ("int", 512, 8192),
    "llm.max_tokens": ("int", 16, 1024),
    "llm.temperature": ("float", 0.0, 1.5),
    "llm.threads": ("int", 1, 4),
    "llm.timeout_s": ("int", 5, 600),
    "display.brightness_pct": ("int", 5, 100),
    "display.sleep_after_s": ("int", 0, 86400),
    "display.theme": ("enum", ["dark", "light", "auto"]),
    "display.touch_calibration": ("enum", ["default", "custom"]),
    "network.preferred_link": ("enum", ["gbe", "wifi"]),
    "network.failover_loss_pct": ("float", 0.5, 50.0),
    "network.gbe_stable_s": ("int", 0, 600),
    "network.wifi_min_rssi_dbm": ("int", -95, -30),
    "system.timezone_offset_min": ("int", -720, 840),
    "system.log_level": ("enum", ["debug", "info", "warning", "error"]),
    "system.watchdog_s": ("int", 10, 3600),
    "system.fan_curve": ("enum", ["quiet", "balanced", "performance"]),
    "appstore.channel": ("enum", ["stable", "beta"]),
    "appstore.auto_update": ("enum", ["off", "security", "all"]),
}

CONFIG_DEFAULTS = {
    "voice.wake_threshold": 0.6,
    "voice.stt_model": "base.en",
    "voice.tts_voice": "en_US-amy-medium",
    "voice.volume_pct": 70,
    "voice.vad_silence_ms": 800,
    "voice.max_command_s": 8,
    "vision.camera_fps": 10,
    "vision.resolution": "1280x720",
    "vision.detect_confidence": 0.5,
    "vision.ocr_lang": "eng",
    "vision.loiter_seconds": 30,
    "vision.motion_sensitivity": 0.5,
    "sensors.poll_ms": 1000,
    "sensors.warmup_samples": 200,
    "sensors.spike_z": 6.0,
    "sensors.drift_sigma": 2.0,
    "sensors.burst_ratio": 2.0,
    "sensors.stuck_samples": 20,
    "sensors.retention_days": 30,
    "sensors.mqtt_qos": 1,
    "llm.model": "qwen2.5:1.5b",
    "llm.num_ctx": 2048,
    "llm.max_tokens": 256,
    "llm.temperature": 0.3,
    "llm.threads": 4,
    "llm.timeout_s": 120,
    "display.brightness_pct": 80,
    "display.sleep_after_s": 600,
    "display.theme": "auto",
    "display.touch_calibration": "default",
    "network.preferred_link": "gbe",
    "network.failover_loss_pct": 5.0,
    "network.gbe_stable_s": 30,
    "network.wifi_min_rssi_dbm": -75,
    "system.timezone_offset_min": 0,
    "system.log_level": "info",
    "system.watchdog_s": 60,
    "system.fan_curve": "balanced",
    "appstore.channel": "stable",
    "appstore.auto_update": "security",
}
