"""Realm 2 · Vision & Perception — apps: OCR Scanner, Object Detection, Security Monitor (1,200 cases).

  ocr_text        300   50 plates/labels x 3 lighting x 2 skew angles
  meter_reading   100   7-segment and LCD panel readings, exact match
  detection       600   8 classes x 5 scenes x 3 lighting x 5 distances
  barcode         100   4 symbologies x 25 payloads
  zone_security   100   4 zones x 25 tracked-person events
"""
from __future__ import annotations

import itertools
import math

from genmachine import budgets
from genmachine.cases import Case, rng_for

APP_OCR = "OCR Scanner"
APP_DET = "Object Detection"
APP_SEC = "Security Monitor"

FRAME_W, FRAME_H = 1280, 720
LIGHTING = ["bright", "normal", "dim"]
SKEW_DEG = [0, 8]
# class: (height in px at 1 m, width / height)
CLASSES = {
    "person": (600, 0.4),
    "forklift": (700, 1.2),
    "pallet": (250, 1.6),
    "fire_extinguisher": (300, 0.4),
    "safety_helmet": (120, 1.3),
    "hi_vis_vest": (300, 0.8),
    "gas_cylinder": (450, 0.3),
    "toolbox": (150, 1.5),
}
SCENES = ["warehouse_aisle", "loading_dock", "assembly_line", "workshop", "outdoor_yard"]
DISTANCES_M = [1, 3, 6, 10, 15]
BARCODE_FORMATS = ["QR_CODE", "EAN_13", "CODE_128", "DATA_MATRIX"]

# Convex polygons in camera pixel coordinates.
ZONES = {
    "press_cell": {"kind": "restricted", "polygon": [[100, 100], [500, 100], [500, 400], [100, 400]]},
    "robot_envelope": {"kind": "restricted", "polygon": [[700, 150], [950, 120], [1100, 300], [950, 500], [720, 420]]},
    "loading_bay": {"kind": "watch", "polygon": [[150, 480], [600, 480], [600, 700], [150, 700]]},
    "server_cage": {"kind": "restricted", "polygon": [[1000, 550], [1250, 550], [1250, 710], [1000, 710]]},
}


# ── OCR ──────────────────────────────────────────────────────────────────────

def _ocr_texts() -> list[str]:
    r = rng_for("r2-ocr-texts")
    texts = []
    for _ in range(10):
        texts.append(f"MOTOR 3PH {r.choice(['1.5', '2.2', '4', '5.5', '7.5', '11', '15'])} KW "
                     f"{r.choice([230, 400, 415, 480])} V 50 HZ")
        texts.append(f"BATCH 2026-{r.randint(1, 12):02d}{r.randint(1, 28):02d}-{r.choice('ABCDEFGH')}")
        texts.append(f"SERIAL GM-{r.randint(100000, 999999)}")
        texts.append(f"PUMP P-{r.randint(1, 40):02d} MAX {r.choice([6, 8, 10, 16])} BAR")
        texts.append(f"LOT {r.randint(1000, 9999)} EXP {r.randint(1, 12):02d}/{r.randint(27, 31)}")
    return texts


def ocr_text() -> list[Case]:
    cases = []
    for i, text in enumerate(_ocr_texts()):
        for light, skew in itertools.product(LIGHTING, SKEW_DEG):
            limit = (budgets.OCR_CER_BASE
                     + (budgets.OCR_CER_DIM_EXTRA if light == "dim" else 0.0)
                     + (budgets.OCR_CER_SKEW_EXTRA if skew else 0.0))
            cid = f"r2-ocr-{i:02d}-{light}-{skew}deg"
            cases.append(Case(cid, 2, APP_OCR, "ocr_text",
                              {"lighting": light, "skew_deg": skew, "image_ref": cid},
                              {"text": text, "cer_max": round(limit, 3)}))
    return cases


def meter_reading() -> list[Case]:
    cases = []
    for i in range(100):
        r = rng_for("r2-meter", i)
        form = i % 3
        if form == 0:
            text = f"{r.uniform(0, 999.9):06.1f}"
        elif form == 1:
            text = f"{r.randint(0, 9999):04d}"
        else:
            text = f"-{r.uniform(0.1, 40):.1f}"
        cid = f"r2-meter-{i:03d}"
        cases.append(Case(cid, 2, APP_OCR, "meter_reading",
                          {"display": ("7seg", "lcd")[i % 2], "image_ref": cid},
                          {"text": text}))
    return cases


# ── Object detection ─────────────────────────────────────────────────────────

def detection() -> list[Case]:
    cases = []
    for cls, scene, light, dist in itertools.product(CLASSES, SCENES, LIGHTING, DISTANCES_M):
        r = rng_for("r2-det", cls, scene, light, dist)
        h_1m, aspect = CLASSES[cls]
        h = min(700.0, max(8.0, h_1m / dist))
        w = min(1260.0, h * aspect)
        x, y = r.uniform(0, FRAME_W - w), r.uniform(0, FRAME_H - h)
        must = (dist <= budgets.DETECT_MUST_MAX_DISTANCE_M
                and not (light == "dim" and dist > budgets.DETECT_DIM_MUST_MAX_DISTANCE_M))
        cid = f"r2-det-{cls}-{scene}-{light}-{dist}m"
        cases.append(Case(cid, 2, APP_DET, "detection",
                          {"cls": cls, "scene": scene, "lighting": light, "distance_m": dist,
                           "bbox": [round(x, 1), round(y, 1), round(w, 1), round(h, 1)], "image_ref": cid},
                          {"must_detect": must}))
    return cases


# ── Barcodes ─────────────────────────────────────────────────────────────────

def _ean13(r) -> str:
    digits = [r.randint(0, 9) for _ in range(12)]
    total = sum(d * (3 if i % 2 else 1) for i, d in enumerate(digits))
    return "".join(map(str, digits)) + str((10 - total % 10) % 10)


def barcode() -> list[Case]:
    cases = []
    for fmt in BARCODE_FORMATS:
        for i in range(25):
            r = rng_for("r2-barcode", fmt, i)
            data = {
                "QR_CODE": lambda: f"GM://asset/{r.randint(10000, 99999)}",
                "EAN_13": lambda: _ean13(r),
                "CODE_128": lambda: f"PLT-{r.randint(100000, 999999)}",
                "DATA_MATRIX": lambda: f"LOT{r.randint(1000, 9999)}-{r.choice('ABCDEF')}{r.randint(10, 99)}",
            }[fmt]()
            cid = f"r2-barcode-{fmt.lower()}-{i:02d}"
            cases.append(Case(cid, 2, APP_OCR, "barcode", {"format": fmt, "image_ref": cid},
                              {"data": data, "format": fmt}))
    return cases


# ── Zone security ────────────────────────────────────────────────────────────

def _centroid(poly):
    return sum(p[0] for p in poly) / len(poly), sum(p[1] for p in poly) / len(poly)


def _inside_point(r, poly):
    """Strictly inside a convex polygon: a convex combination with positive weights."""
    w = [r.uniform(0.1, 1.0) for _ in poly]
    s = sum(w)
    return (round(sum(wi * p[0] for wi, p in zip(w, poly)) / s, 1),
            round(sum(wi * p[1] for wi, p in zip(w, poly)) / s, 1))


def _outside_point(r, poly):
    """Outside the polygon's circumscribed circle around its centroid."""
    cx, cy = _centroid(poly)
    radius = max(math.dist((cx, cy), p) for p in poly)
    ang, d = r.uniform(0, 2 * math.pi), radius * r.uniform(1.3, 1.8)
    return round(cx + d * math.cos(ang), 1), round(cy + d * math.sin(ang), 1)


def _dwell(r, poly, seconds, t0):
    return [[t0 + 2 * k, *_inside_point(r, poly)] for k in range(seconds // 2 + 1)]


def _crossing(r, poly, t0):
    cx, cy = _centroid(poly)
    ax, ay = _outside_point(r, poly)
    bx, by = 2 * cx - ax, 2 * cy - ay
    return [[t0 + k, round(ax + (bx - ax) * k / 10, 1), round(ay + (by - ay) * k / 10, 1)] for k in range(11)]


def zone_security() -> list[Case]:
    cases = []
    for name, zone in ZONES.items():
        poly, kind = zone["polygon"], zone["kind"]
        for i in range(25):
            r = rng_for("r2-zone", name, i)
            t0 = r.randint(0, 3600)
            variant = i % 5
            out_a, out_b = _outside_point(r, poly), _outside_point(r, poly)
            if kind == "restricted":
                if variant == 0:
                    event, track, auth, alert = "inside_unauthorized", _dwell(r, poly, r.randint(4, 30), t0), False, "intrusion"
                elif variant == 1:
                    event, track, auth, alert = "inside_authorized", _dwell(r, poly, r.randint(4, 30), t0), True, None
                elif variant == 2:
                    event, track, auth, alert = "outside", [[t0, *out_a], [t0 + 2, *out_b]], False, None
                elif variant == 3:
                    event, track, auth, alert = "crossing_unauthorized", _crossing(r, poly, t0), False, "intrusion"
                else:
                    track = [[t0, *out_a], [t0 + 1, *out_b], [t0 + 2, *_inside_point(r, poly)],
                             [t0 + 3, *_outside_point(r, poly)]]
                    event, auth, alert = "brief_entry_unauthorized", False, "intrusion"
            else:
                if variant == 0:
                    event, auth, alert = "dwell_long_unauthorized", False, "loitering"
                    track = [[t0 - 2, *out_a]] + _dwell(r, poly, r.randint(40, 90), t0)
                elif variant == 1:
                    event, auth, alert = "dwell_short_unauthorized", False, None
                    track = [[t0 - 2, *out_a]] + _dwell(r, poly, r.randint(6, 20), t0)
                elif variant == 2:
                    event, track, auth, alert = "outside", [[t0, *out_a], [t0 + 2, *out_b]], False, None
                elif variant == 3:
                    event, track, auth, alert = "crossing_unauthorized", _crossing(r, poly, t0), False, None
                else:
                    event, auth, alert = "dwell_long_authorized", True, None
                    track = _dwell(r, poly, r.randint(40, 90), t0)
            cases.append(Case(f"r2-zone-{name}-{i:02d}", 2, APP_SEC, "zone_security",
                              {"zone_name": name, "zone": zone, "track": track, "authorized": auth, "event": event},
                              {"alert": alert}))
    return cases


def all_cases() -> list[Case]:
    return ocr_text() + meter_reading() + detection() + barcode() + zone_security()


def corpus_items() -> list[tuple[str, str]]:
    """Images the device run needs: (relative path, what to capture)."""
    items = []
    for c in ocr_text():
        p = c.params
        items.append((f"vision/{p['image_ref']}.png",
                      f"Photo of text '{c.expect['text']}' - {p['lighting']} light, {p['skew_deg']} deg skew"))
    for c in meter_reading():
        items.append((f"vision/{c.params['image_ref']}.png",
                      f"{c.params['display']} display showing {c.expect['text']}"))
    for c in detection():
        p = c.params
        items.append((f"vision/{p['image_ref']}.png",
                      f"{p['cls']} in {p['scene']}, {p['lighting']} light, {p['distance_m']} m"))
        items.append((f"vision/{p['image_ref']}.json", "Ground truth: {\"class\": ..., \"bbox\": [x, y, w, h]}"))
    for c in barcode():
        items.append((f"vision/{c.params['image_ref']}.png", f"{c.expect['format']} encoding {c.expect['data']}"))
    return items
