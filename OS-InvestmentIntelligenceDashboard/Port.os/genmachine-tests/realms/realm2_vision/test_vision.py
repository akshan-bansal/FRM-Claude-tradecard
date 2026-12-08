"""Realm 2 · Vision & Perception — OCR Scanner, Object Detection, Security Monitor. 1,200 tests."""
import re

import pytest

from genmachine import budgets
from genmachine.cases import as_params
from genmachine.cases import vision as V
from genmachine.graders import cer, iou

pytestmark = pytest.mark.realm2


@pytest.mark.parametrize("case", as_params(V.ocr_text()))
def test_ocr_text(case, vision):
    read = vision.ocr(case)
    error = cer(case.expect["text"], read)
    assert error <= case.expect["cer_max"], (
        f"CER {error:.3f} > {case.expect['cer_max']} ({case.params['lighting']}, {case.params['skew_deg']} deg): "
        f"read {read!r}")


@pytest.mark.parametrize("case", as_params(V.meter_reading()))
def test_meter_reading(case, vision):
    read = re.sub(r"\s+", "", vision.ocr(case))
    assert read == case.expect["text"], f"read {read!r}, panel shows {case.expect['text']!r}"


@pytest.mark.parametrize("case", as_params(V.detection()))
def test_object_detection(case, vision):
    truth = vision.ground_truth(case)
    detections = vision.detect(case)
    best = max((iou(d["bbox"], truth["bbox"]) for d in detections if d["class"] == truth["class"]), default=0.0)
    p = case.params
    if best < budgets.DETECT_IOU_MIN and not case.expect["must_detect"]:
        pytest.xfail(f"best-effort tier: {p['lighting']} light at {p['distance_m']} m")
    assert best >= budgets.DETECT_IOU_MIN, f"{truth['class']}: best IoU {best:.2f} (needs {budgets.DETECT_IOU_MIN})"


def _norm_format(name: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", name.upper())


@pytest.mark.parametrize("case", as_params(V.barcode()))
def test_barcode_decode(case, vision):
    result = vision.barcode(case)
    assert result is not None, f"no {case.expect['format']} symbol decoded"
    assert result["data"] == case.expect["data"], f"decoded {result['data']!r}"
    assert _norm_format(result["format"]) == _norm_format(case.expect["format"])


@pytest.mark.parametrize("case", as_params(V.zone_security()))
def test_zone_security(case, logic):
    p = case.params
    out = logic.call("evaluate_zone", zone=p["zone"], track=p["track"], authorized=p["authorized"])
    assert out["alert"] == case.expect["alert"], (
        f"{p['zone_name']} / {p['event']}: got {out['alert']}, expected {case.expect['alert']}")
