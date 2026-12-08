"""Realm 1 · Voice & Audio — app: Voice Assistant (500 cases).

  wake_positive      180   3 wake words x 4 SNR x 3 distances x 5 speakers
  wake_negative       60   near-miss phrases and shop-floor chatter
  transcription      120   40 commands x 3 noise profiles
  intent_routing      40   transcript -> intent -> app action
  tts                 80   40 replies x 2 voices
  command_latency     20   STT + routing + TTS on the device
"""
from __future__ import annotations

import itertools

from genmachine import budgets
from genmachine.cases import Case, rng_for

APP = "Voice Assistant"

WAKE_WORDS = ["hey gen", "ok machine", "gen wake"]
SNR_DB = [30, 20, 10, 5]
DISTANCES_M = [0.5, 1.0, 2.0]
SPEAKERS = ["female_a", "female_b", "male_a", "male_b", "accented_a"]
NOISE_PROFILES = ["quiet_office", "hvac_hum", "factory_floor"]
VOICES = ["en_US-amy-medium", "en_GB-alan-medium"]

NEAR_MISSES = [
    "hey jen", "hey ben", "hey again", "a gem", "hey gentlemen",
    "okay machinist", "ok machete", "the machine", "oh mashing", "ok marching",
    "gen weight", "gem wake", "then wake", "general wake up", "ten wakes",
    "hey gin", "okay mission", "gen make", "hey gem", "ok machines",
]
_CHATTER_SUBJECTS = [
    "the forklift", "line two", "the night shift", "pump four",
    "the new pallet", "the compressor", "quality control", "the press",
]
_CHATTER_PREDICATES = [
    "is running late today", "needs a new filter", "was cleaned this morning",
    "sounds louder than usual", "passed inspection",
]

# (spoken command, expected intent)
COMMANDS = [
    ("what is the system status", "system.status"),
    ("give me a status report", "system.status"),
    ("how long is the uptime", "system.status"),
    ("how is the system doing", "system.status"),
    ("is the network connected", "network.status"),
    ("check the wifi signal", "network.status"),
    ("is ethernet up", "network.status"),
    ("what is my ip address", "network.status"),
    ("what is the temperature on line two", "sensor.read"),
    ("read the vibration on pump four", "sensor.read"),
    ("what is the pressure in circuit b", "sensor.read"),
    ("show the flow rate on line one", "sensor.read"),
    ("what current is motor three drawing", "sensor.read"),
    ("how hot is the motor", "sensor.read"),
    ("are there any alerts", "alert.list"),
    ("list active alarms", "alert.list"),
    ("read me the latest alert", "alert.list"),
    ("any alarms on line three", "alert.list"),
    ("do we have warnings", "alert.list"),
    ("pause line two", "process.pause"),
    ("pause the conveyor", "process.pause"),
    ("resume line two", "process.resume"),
    ("continue the line", "process.resume"),
    ("resume the conveyor", "process.resume"),
    ("emergency stop", "process.estop"),
    ("trigger the e-stop on press four", "process.estop"),
    ("estop now", "process.estop"),
    ("scan this label", "app.open:ocr_scanner"),
    ("read the label on the crate", "app.open:ocr_scanner"),
    ("open ocr", "app.open:ocr_scanner"),
    ("start object detection", "app.open:object_detection"),
    ("turn on the camera", "app.open:object_detection"),
    ("open the security monitor", "app.open:security_monitor"),
    ("show intrusion events", "app.open:security_monitor"),
    ("show me anomalies", "app.open:anomaly_detect"),
    ("open anomaly detection", "app.open:anomaly_detect"),
    ("run diagnostics on pump four", "app.open:machine_diagnostics"),
    ("open machine diagnostics", "app.open:machine_diagnostics"),
    ("open the dashboard", "app.open:data_dashboard"),
    ("show the energy chart", "app.open:data_dashboard"),
]

_TTS_TEMPLATES = [
    "The temperature on line {line} is {temp} degrees.",
    "Pump {unit} vibration is {vib} g, which is within limits.",
    "There are {count} active alerts. The newest one is on press {unit}.",
    "Line {line} is paused. Say resume line {line} to continue.",
    "The network is connected over ethernet with {loss} percent packet loss.",
    "Diagnostics on pump {unit} finished with no faults found.",
    "Batch {batch} is complete. {count} units passed inspection.",
    "Warning. Compressor {unit} current is {amps} amps, close to its limit.",
]


def _stt_id(i: int, noise: str) -> str:
    return f"r1-stt-{i:02d}-{noise}"


def wake_positive() -> list[Case]:
    cases = []
    for word, snr, dist, spk in itertools.product(WAKE_WORDS, SNR_DB, DISTANCES_M, SPEAKERS):
        cid = f"r1-wake-{word.replace(' ', '_')}-{snr}db-{dist}m-{spk}"
        must = snr >= budgets.WAKE_MUST_DETECT_MIN_SNR_DB and dist <= budgets.WAKE_MUST_DETECT_MAX_DISTANCE_M
        cases.append(Case(cid, 1, APP, "wake_positive",
                          {"phrase": word, "snr_db": snr, "distance_m": dist, "speaker": spk, "audio_ref": cid},
                          {"detected": True, "must_detect": must}))
    return cases


def wake_negative() -> list[Case]:
    chatter = [f"{s} {p}" for s, p in itertools.product(_CHATTER_SUBJECTS, _CHATTER_PREDICATES)]
    cases = []
    for i, phrase in enumerate(NEAR_MISSES + chatter):
        cid = f"r1-nowake-{i:02d}"
        cases.append(Case(cid, 1, APP, "wake_negative",
                          {"phrase": phrase, "snr_db": 20, "distance_m": 1.0,
                           "speaker": SPEAKERS[i % len(SPEAKERS)], "audio_ref": cid},
                          {"detected": False}))
    return cases


def transcription() -> list[Case]:
    cases = []
    for i, (text, intent) in enumerate(COMMANDS):
        for noise in NOISE_PROFILES:
            cid = _stt_id(i, noise)
            cases.append(Case(cid, 1, APP, "transcription",
                              {"text": text, "noise": noise, "audio_ref": cid},
                              {"wer_max": budgets.WER_MAX[noise]}))
    return cases


def intent_routing() -> list[Case]:
    return [
        Case(f"r1-intent-{i:02d}", 1, APP, "intent_routing",
             {"text": text, "noise": "quiet_office", "audio_ref": _stt_id(i, "quiet_office")},
             {"intent": intent})
        for i, (text, intent) in enumerate(COMMANDS)
    ]


def _tts_lines() -> list[str]:
    lines = []
    for i in range(40):
        r = rng_for("r1-tts-line", i)
        lines.append(_TTS_TEMPLATES[i % len(_TTS_TEMPLATES)].format(
            line=r.randint(1, 6), temp=r.randint(18, 95), unit=r.randint(1, 9),
            vib=f"{r.uniform(0.2, 2.4):.1f}", count=r.randint(2, 40), loss=r.randint(0, 3),
            batch=r.randint(1000, 9999), amps=f"{r.uniform(12, 14.8):.1f}"))
    return lines


def tts() -> list[Case]:
    cases = []
    for i, line in enumerate(_tts_lines()):
        for voice in VOICES:
            cases.append(Case(f"r1-tts-{i:02d}-{voice}", 1, APP, "tts",
                              {"text": line, "voice": voice},
                              {"chars_per_sec": budgets.TTS_CHARS_PER_SEC}))
    return cases


def command_latency() -> list[Case]:
    return [
        Case(f"r1-latency-{i:02d}", 1, APP, "command_latency",
             {"text": text, "noise": "quiet_office", "audio_ref": _stt_id(i, "quiet_office"), "voice": VOICES[0]},
             {"budget_ms": budgets.COMMAND_LATENCY_MS})
        for i, (text, _intent) in enumerate(COMMANDS[:20])
    ]


def all_cases() -> list[Case]:
    return wake_positive() + wake_negative() + transcription() + intent_routing() + tts() + command_latency()


def corpus_items() -> list[tuple[str, str]]:
    """Audio the device run needs: (relative path, what to record)."""
    items = []
    for c in wake_positive() + wake_negative():
        p = c.params
        items.append((f"voice/{p['audio_ref']}.wav",
                      f"Say '{p['phrase']}' - speaker {p['speaker']}, {p['distance_m']} m, {p['snr_db']} dB SNR"))
    for c in transcription():
        p = c.params
        items.append((f"voice/{p['audio_ref']}.wav", f"Say '{p['text']}' - 1 m, noise profile {p['noise']}"))
    return items
