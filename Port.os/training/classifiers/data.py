"""Template data for the two classifiers, drawn across all ten sectors.

alert triage: alert text -> URGENT | WARNING | INFO
intent:       spoken command -> one of 13 intents, or unknown

Templates give breadth, not realism: the held-out-sector score shows how vocabulary transfers,
and Claude-written data (claude_data.py) adds the phrasing variety templates lack.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sectors import SECTORS  # noqa: E402

ALERT_LABELS = ["URGENT", "WARNING", "INFO"]

_ALERT_TEMPLATES = {
    "URGENT": [
        "{asset}: {urgent}.",
        "ALARM {area} - {urgent} at {asset}.",
        "{urgent} on {asset}. Clear {area} and follow the emergency procedure.",
        "{metric} on {asset} at {high} {unit}, beyond the trip limit.",
        "Emergency: {urgent} ({area}).",
        "{asset} tripped: {urgent}.",
        "Critical alarm, {area}: {urgent}.",
    ],
    "WARNING": [
        "{asset}: {warning}.",
        "{metric} on {asset} at {mid} {unit}, approaching the alarm limit.",
        "Advisory for {area}: {warning} on {asset}.",
        "{warning} ({asset}); schedule maintenance this shift.",
        "Trend alert: {metric} on {asset} up {pct}% over 6 hours.",
        "Check {asset} soon: {warning}.",
    ],
    "INFO": [
        "{asset}: {info}.",
        "{info} on {asset} at {time}.",
        "{area}: {info}.",
        "{metric} on {asset} normal at {low} {unit}.",
        "Notice: {info} ({asset}).",
        "Status update, {area}: {info}.",
    ],
}

# Short alert phrasings in four other languages, written independently of the test suite's.
_FOREIGN = {
    "URGENT": ["Alarma: incendio detectado en {area}", "Fuga de gas detectada en {asset}",
               "Paro de emergencia accionado en {asset}", "Notabschaltung an {asset} ausgelöst",
               "Gasleck an {asset} erkannt", "Brand in {area} erkannt", "Coupure d'urgence déclenchée sur {asset}",
               "Fuite de gaz détectée sur {asset}", "Incendie détecté dans {area}", "{asset} पर आपातकालीन शटडाउन",
               "{asset} पर गैस रिसाव", "{area} में आग लगी है"],
    "WARNING": ["Temperatura en aumento en {asset}", "Vibración alta en {asset}", "Temperatur steigt an {asset}",
                "Erhöhte Vibration an {asset}", "Température en hausse sur {asset}", "Vibrations élevées sur {asset}",
                "{asset} का तापमान बढ़ रहा है", "{asset} पर कंपन अधिक है", "Presión baja en {asset}",
                "Druck sinkt an {asset}", "Pression basse sur {asset}", "{asset} में दबाव कम है"],
    "INFO": ["Mantenimiento completado en {asset}", "Comienza el turno en {area}", "Wartung an {asset} abgeschlossen",
             "Schichtbeginn in {area}", "Maintenance terminée sur {asset}", "Début de poste dans {area}",
             "{asset} का रखरखाव पूरा हुआ", "{area} में शिफ्ट की शुरुआत", "Lote terminado en {asset}",
             "Charge an {asset} fertig", "Lot terminé sur {asset}", "{asset} पर बैच पूरा हुआ"],
}

INTENT_LABELS = ["system.status", "network.status", "sensor.read", "alert.list", "process.pause", "process.resume",
                 "process.estop", "app.open:ocr_scanner", "app.open:object_detection", "app.open:security_monitor",
                 "app.open:anomaly_detect", "app.open:machine_diagnostics", "app.open:data_dashboard", "unknown"]

_INTENT_TEMPLATES = {
    "system.status": ["what is the system status", "give me a status report for {area}", "how is everything running in {area}",
                      "system health check", "is the genmachine okay", "how long has the system been up",
                      "status of the box please", "are all systems normal"],
    "network.status": ["is the network up", "check the ethernet link", "what's the wifi signal like in {area}",
                       "are we online", "what is my ip address", "is the plant network connection okay",
                       "did we lose the network", "check connectivity"],
    "sensor.read": ["what is the {metric} on {asset}", "read the {metric} for {asset}", "tell me the {metric} at {asset}",
                    "current {metric} on {asset}", "give me the latest {metric} reading from {asset}",
                    "what's {asset} reading for {metric}", "how high is the {metric} on {asset}", "{metric} on {asset} please"],
    "alert.list": ["any alarms on {asset}", "read out the active alerts", "what warnings do we have in {area}",
                   "list open alarms", "anything urgent right now", "show me the alarm list",
                   "are there alerts for {asset}", "what's alarming in {area}"],
    "process.pause": ["pause {asset}", "hold {asset} for a moment", "put {asset} on hold", "pause the line in {area}",
                      "pause production on {asset}", "can you pause {asset}"],
    "process.resume": ["resume {asset}", "take {asset} off hold", "continue running {asset}", "resume the line in {area}",
                       "carry on with {asset}", "unpause {asset}"],
    "process.estop": ["emergency stop {asset}", "e-stop now", "kill {asset} immediately", "emergency stop everything",
                      "emergency shutdown on {asset}", "hit the e-stop on {asset}", "estop {asset} now",
                      "stop everything it's an emergency"],
    "app.open:ocr_scanner": ["scan this label", "read the nameplate on {asset}", "scan the barcode on this pallet",
                             "open the scanner", "read the serial number on {asset}", "scan the tag on {asset}"],
    "app.open:object_detection": ["turn on the camera", "start object detection in {area}", "count the pallets on camera",
                                  "detect forklifts in {area}", "what does the camera see in {area}",
                                  "open object detection"],
    "app.open:security_monitor": ["open the security monitor", "show intrusion events for {area}",
                                  "who entered the restricted zone", "check the zone alarms",
                                  "any trespassers near {asset}", "show the security log for {area}"],
    "app.open:anomaly_detect": ["show anomalies on {asset}", "is anything behaving abnormally", "open anomaly detection",
                                "any unusual readings from {asset}", "check {asset} for strange behavior",
                                "has {asset} been acting weird"],
    "app.open:machine_diagnostics": ["run diagnostics on {asset}", "what's wrong with {asset}", "diagnose {asset}",
                                     "why did {asset} fault", "open machine diagnostics", "troubleshoot {asset}"],
    "app.open:data_dashboard": ["open the dashboard", "show me a chart of {metric} on {asset}", "plot {metric} for {area}",
                                "graph today's {metric}", "show the trend for {asset}", "chart {metric} over the week"],
    "unknown": ["{asset} needs cleaning after lunch", "who parked in bay four", "the coffee machine is broken again",
                "remind me to call the supplier", "the night shift left early", "nice weather today",
                "{area} is really loud today", "has anyone seen my gloves", "hey jen", "okay machinist",
                "the new guy starts monday", "lunch is at twelve"],
}


def _fill(r: random.Random, template: str, sector: dict) -> str:
    metric, unit, lo, hi = r.choice(sector["metrics"])
    span = hi - lo
    fmt = (lambda v: f"{v:.0f}") if span >= 20 else (lambda v: f"{v:.1f}")
    return template.format(
        asset=r.choice(sector["assets"]), area=r.choice(sector["areas"]), metric=metric, unit=unit,
        urgent=r.choice(sector["urgent"]), warning=r.choice(sector["warning"]), info=r.choice(sector["info"]),
        high=fmt(hi + span * r.uniform(0.02, 0.2)), mid=fmt(lo + span * r.uniform(0.75, 0.95)),
        low=fmt(lo + span * r.uniform(0.2, 0.6)), pct=r.randint(8, 40),
        time=f"{r.randint(0, 23):02d}:{r.randint(0, 59):02d}").replace(" ,", ",").replace(" .", ".").replace("  ", " ")


def _typos(r: random.Random, text: str, rate: float = 0.25) -> str:
    words = text.split()
    for k, w in enumerate(words):
        if len(w) >= 4 and w.isalpha() and r.random() < rate:
            j = r.randint(1, len(w) - 3)
            words[k] = w[:j] + w[j + 1] + w[j] + w[j + 2:]
    return " ".join(words)


def _speechify(r: random.Random, text: str) -> str:
    """Make a command look like a speech-to-text transcript: no punctuation, sometimes a dropped short word."""
    words = [w.strip(".,?!") for w in text.lower().split()]
    if len(words) > 3 and r.random() < 0.3:
        short = [i for i, w in enumerate(words) if w in ("the", "a", "on", "for", "me", "please")]
        if short:
            del words[r.choice(short)]
    return " ".join(w for w in words if w)


def alert_rows(per_class: int = 300, seed: int = 0) -> list[dict]:
    rows = []
    for key, sector in SECTORS.items():
        r = random.Random(f"alerts|{key}|{seed}")
        for label in ALERT_LABELS:
            seen: set[str] = set()
            attempts = 0
            while len(seen) < per_class and attempts < per_class * 20:
                attempts += 1
                roll = r.random()
                if roll < 0.08:
                    text = _fill(r, r.choice(_FOREIGN[label]), sector)
                else:
                    text = _fill(r, r.choice(_ALERT_TEMPLATES[label]), sector)
                    if roll < 0.25:
                        text = _typos(r, text)
                    elif roll < 0.33:
                        text = text.upper()
                if text not in seen:
                    seen.add(text)
                    rows.append({"text": text, "label": label, "sector": key, "source": "template"})
    return rows


def intent_rows(per_class: int = 60, seed: int = 0) -> list[dict]:
    rows = []
    for key, sector in SECTORS.items():
        r = random.Random(f"intents|{key}|{seed}")
        for label in INTENT_LABELS:
            seen: set[str] = set()
            attempts = 0
            while len(seen) < per_class and attempts < per_class * 30:
                attempts += 1
                text = _speechify(r, _fill(r, r.choice(_INTENT_TEMPLATES[label]), sector))
                if r.random() < 0.15:
                    text = _typos(r, text, 0.2)
                if text not in seen:
                    seen.add(text)
                    rows.append({"text": text, "label": label, "sector": key, "source": "template"})
    return rows
