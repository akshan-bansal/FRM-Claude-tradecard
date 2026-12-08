"""Device specification shared by the test cases and the reference logic.

These tables are the contract. The case generators derive expected outcomes
from them, and a device implementation passes when it agrees with them.
"""
from __future__ import annotations

# ── Sensors (realm 3) ────────────────────────────────────────────────────────
# normal:   healthy operating band (alerting starts above it)
# physical: what the transducer can report at all (validation rejects outside it)
SENSOR_TYPES = {
    "temperature": {"unit": "°C", "normal": (15.0, 80.0), "physical": (-40.0, 150.0)},
    "vibration": {"unit": "g", "normal": (0.0, 2.5), "physical": (0.0, 16.0)},
    "pressure": {"unit": "bar", "normal": (1.0, 8.0), "physical": (0.0, 16.0)},
    "flow": {"unit": "L/min", "normal": (0.0, 200.0), "physical": (0.0, 400.0)},
    "current": {"unit": "A", "normal": (0.0, 15.0), "physical": (0.0, 32.0)},
}
SENSOR_PREFIX = {"temperature": "TEMP", "vibration": "VIBE", "pressure": "PRES", "flow": "FLOW", "current": "CURR"}


def alert_thresholds(sensor_type: str) -> tuple[float, float, float]:
    """Return (warn_hi, crit_hi, hysteresis) for a sensor type."""
    lo, hi = SENSOR_TYPES[sensor_type]["normal"]
    phys_hi = SENSOR_TYPES[sensor_type]["physical"][1]
    return hi, hi + 0.5 * (phys_hi - hi), 0.03 * (hi - lo)


# Machine diagnostics rules, checked in this order after sensor sanity.
DIAG_LIMITS = {
    "overload_current_a": 17.0,
    "overheat_temp_c": 90.0,
    "cavitation_pressure_bar": 1.5,
    "cavitation_flow_lpm": 60.0,
    "bearing_vibration_g": 3.0,
}

# ── Process control (realm 5) ────────────────────────────────────────────────
PROCESS_STATES = ["idle", "running", "paused", "fault", "estop"]
PROCESS_COMMANDS = ["start", "stop", "pause", "resume", "reset", "estop"]
ROLE_RANK = {"viewer": 0, "operator": 1, "maintenance": 2}

# (state, command) -> (next_state, minimum role, blocked while a guard door is open)
# E-stop is not listed: it is always allowed, for every role, from every state.
TRANSITIONS = {
    ("idle", "start"): ("running", "operator", True),
    ("running", "stop"): ("idle", "operator", False),
    ("paused", "stop"): ("idle", "operator", False),
    ("running", "pause"): ("paused", "operator", False),
    ("paused", "resume"): ("running", "operator", True),
    ("fault", "reset"): ("idle", "operator", False),
    ("estop", "reset"): ("idle", "maintenance", True),
}

# ── Network failover (realm 5) ───────────────────────────────────────────────
FAILOVER = {
    "gbe_max_loss": 0.05,
    "wifi_max_loss": 0.10,
    "wifi_min_rssi_dbm": -75,
    "gbe_stable_s": 30,       # GbE must be stable this long before leaving Wi-Fi for it
}

# ── Management API (realm 5) ─────────────────────────────────────────────────
SCOPE_RANK = {"viewer": 0, "operator": 1, "admin": 2}

# path -> {method: (success status, minimum scope)}
API_ROUTES = {
    "/v1/status": {"GET": (200, "viewer")},
    "/v1/sensors": {"GET": (200, "viewer")},
    "/v1/alerts": {"GET": (200, "viewer")},
    "/v1/alerts/ack": {"POST": (200, "operator")},
    "/v1/metrics": {"GET": (200, "viewer")},
    "/v1/apps": {"GET": (200, "viewer")},
    "/v1/apps/install": {"POST": (202, "admin")},
    "/v1/apps/update": {"POST": (202, "admin")},
    "/v1/apps/rollback": {"POST": (202, "admin")},
    "/v1/apps/ocr_scanner": {"GET": (200, "viewer"), "DELETE": (204, "admin")},
    "/v1/config": {"GET": (200, "viewer"), "PUT": (200, "admin")},
    "/v1/process/command": {"POST": (200, "operator")},
    "/v1/process/state": {"GET": (200, "viewer")},
    "/v1/system/reboot": {"POST": (202, "admin")},
    "/v1/system/ota": {"POST": (202, "admin")},
    "/v1/network": {"GET": (200, "viewer"), "PUT": (200, "admin")},
    "/v1/logs": {"GET": (200, "operator")},
    "/v1/diagnostics/run": {"POST": (200, "operator")},
    "/v1/models": {"GET": (200, "viewer")},
    "/v1/voice/test": {"POST": (200, "operator")},
}

# Request bodies the device tests send with POST and PUT. Under the dry-run header the agent
# validates them, then answers with the route's success status without changing anything.
API_EXAMPLES = {
    ("POST", "/v1/alerts/ack"): {"alert_id": "ALR-0001"},
    ("POST", "/v1/apps/install"): {"app": "ocr_scanner", "version": "1.4.0", "size_mb": 40},
    ("POST", "/v1/apps/update"): {"app": "ocr_scanner", "version": "1.5.0", "size_mb": 40},
    ("POST", "/v1/apps/rollback"): {"app": "ocr_scanner"},
    ("PUT", "/v1/config"): {"key": "display.brightness_pct", "value": 80},
    ("POST", "/v1/process/command"): {"command": "estop"},
    ("POST", "/v1/system/reboot"): {},
    ("POST", "/v1/system/ota"): {"version": "2.1.5"},
    ("PUT", "/v1/network"): {"preferred_link": "gbe"},
    ("POST", "/v1/diagnostics/run"): {"command": "uptime"},
    ("POST", "/v1/voice/test"): {"text": "Port.os voice test."},
}

# ── Configuration schema (realm 5) ───────────────────────────────────────────
# ("int" | "float", lo, hi) or ("enum", [choices])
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
