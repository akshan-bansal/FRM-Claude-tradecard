"""Realm 3 · Data & Sensors — IoT Monitor, Anomaly Detect, Machine Diagnostics. 2,000 tests."""
import pytest

from genmachine.cases import as_params
from genmachine.cases import sensors as S

pytestmark = pytest.mark.realm3


@pytest.mark.parametrize("case", as_params(S.reading_validation()))
def test_reading_validation(case, logic):
    out = logic.call("validate_reading", reading=case.params["reading"], now=case.params["now"])
    assert out["code"] == case.expect["code"], f"{case.params['reading']} -> {out['code']}"


@pytest.mark.parametrize("case", as_params(S.anomaly()))
def test_anomaly_detected(case, logic):
    values = S.make_stream(case.params)
    events = logic.call("detect_anomalies", values=values, sensor_type=case.params["sensor_type"])["events"]
    start = case.params["inject_at"]
    early = [e for e in events if e["index"] < start]
    assert not early, f"false alarm before the anomaly began: {early[:3]}"
    hits = [e for e in events if e["type"] == case.expect["type"]]
    assert hits, f"no {case.expect['type']} event; got {events[:5]}"
    lag = hits[0]["index"] - start
    assert lag <= case.expect["max_lag"], f"{case.expect['type']} flagged {lag} samples late"


@pytest.mark.parametrize("case", as_params(S.normal_stream()))
def test_normal_stream_is_quiet(case, logic):
    events = logic.call("detect_anomalies", values=S.make_stream(case.params),
                        sensor_type=case.params["sensor_type"])["events"]
    assert events == [], f"false alarms on a healthy stream: {events[:5]}"


@pytest.mark.parametrize("case", as_params(S.diagnosis()))
def test_fault_diagnosis(case, logic):
    out = logic.call("diagnose", snapshot=case.params["snapshot"])
    assert out["fault"] == case.expect["fault"], f"{case.params['snapshot']} -> {out['fault']}"


@pytest.mark.parametrize("case", as_params(S.alert_hysteresis()))
def test_alert_hysteresis(case, logic):
    p = case.params
    out = logic.call("alert_state", sensor_type=p["sensor_type"], prev=p["prev"], value=p["value"])
    assert out["state"] == case.expect["state"], (
        f"{p['sensor_type']} {p['value']:.3f} after {p['prev']} -> {out['state']}")
