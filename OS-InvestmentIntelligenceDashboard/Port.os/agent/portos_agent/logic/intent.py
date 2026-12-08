"""Voice Assistant: spoken command -> intent and a short spoken reply."""
from __future__ import annotations

import re

# First matching rule wins. Phrases match normalized text: lowercase, hyphens as spaces, no punctuation.
RULES = [
    ("process.estop", ("emergency stop", "e stop", "estop")),
    ("process.pause", ("pause",)),
    ("process.resume", ("resume", "continue the line")),
    ("alert.list", ("alert", "alarm", "warning")),
    ("app.open:ocr_scanner", ("scan", "read the label", "ocr")),
    ("app.open:security_monitor", ("security", "intrusion")),
    ("app.open:anomaly_detect", ("anomal",)),
    ("app.open:object_detection", ("detect", "camera")),
    ("app.open:machine_diagnostics", ("diagnos",)),
    ("app.open:data_dashboard", ("dashboard", "chart")),
    ("sensor.read", ("temperature", "vibration", "pressure", "flow", "current", "how hot")),
    ("system.status", ("status", "uptime", "how is the system")),
    ("network.status", ("network", "wifi", "wi fi", "ethernet", "ip address")),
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


def normalize(text: str) -> str:
    text = re.sub(r"[^a-z0-9' ]+", " ", text.lower().replace("-", " "))
    return " ".join(text.split())


def _reply(intent: str) -> str:
    app = intent.split(":", 1)[-1].replace("_", " ")
    return REPLIES.get(intent, f"Opening {app}.")


def route_intent(text: str, model_threshold: float = 0.6) -> dict:
    """Keyword rules first. Phrasings the rules miss go to the trained intent model, if it is confident."""
    norm = normalize(text)
    for intent, phrases in RULES:
        if any(p in norm for p in phrases):
            return {"intent": intent, "reply": _reply(intent), "source": "rules"}
    from portos_agent import models

    clf = models.get("intent")
    if clf is not None:
        pred = clf.predict(text)
        if pred["label"] != "unknown" and pred["confidence"] >= model_threshold:
            return {"intent": pred["label"], "reply": _reply(pred["label"]), "source": "model",
                    "confidence": pred["confidence"]}
    return {"intent": "unknown", "reply": "Sorry, I did not catch that.", "source": "none"}
