"""Voice command -> intent router (Voice Assistant)."""
from __future__ import annotations

import re

# First matching rule wins. Phrases are matched against normalized text
# (lowercase, hyphens as spaces, punctuation removed).
RULES = [
    ("process.estop", ["emergency stop", "e stop", "estop"]),
    ("process.pause", ["pause"]),
    ("process.resume", ["resume", "continue the line"]),
    ("alert.list", ["alert", "alarm", "warning"]),
    ("app.open:ocr_scanner", ["scan", "read the label", "ocr"]),
    ("app.open:security_monitor", ["security", "intrusion"]),
    ("app.open:anomaly_detect", ["anomal"]),
    ("app.open:object_detection", ["detect", "camera"]),
    ("app.open:machine_diagnostics", ["diagnos"]),
    ("app.open:data_dashboard", ["dashboard", "chart"]),
    ("sensor.read", ["temperature", "vibration", "pressure", "flow", "current", "how hot"]),
    ("system.status", ["status", "uptime", "how is the system"]),
    ("network.status", ["network", "wifi", "wi fi", "ethernet", "ip address"]),
]

REPLIES = {
    "process.estop": "Emergency stop sent.",
    "process.pause": "Pausing the line.",
    "process.resume": "Resuming the line.",
    "alert.list": "Here are the active alerts.",
    "sensor.read": "Reading the sensor now.",
    "system.status": "All systems are running normally.",
    "network.status": "The network is connected.",
}


def _normalize(text: str) -> str:
    text = text.lower().replace("-", " ")
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    return " ".join(text.split())


def route_intent(text: str) -> dict:
    norm = _normalize(text)
    for intent, phrases in RULES:
        if any(p in norm for p in phrases):
            reply = REPLIES.get(intent, "Opening " + intent.split(":", 1)[-1].replace("_", " ") + ".")
            return {"intent": intent, "reply": reply}
    return {"intent": "unknown", "reply": "Sorry, I did not catch that."}
