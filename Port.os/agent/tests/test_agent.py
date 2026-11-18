"""Agent behaviour the contract suite does not cover: dry run, actuation, persistence, live alerts."""
from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request

import pytest

from portos_agent.server import Agent, make_server
from portos_agent.state import DeviceState
from portos_agent.system import Actuator
from portos_agent.tokens import TEST_SECRET, Tokens


class RecordingActuator(Actuator):
    """Actuation on, but records commands instead of running them."""

    def _execute(self, action, argv, stdin):
        self._record(action, argv, "executed", 0)
        return {"returncode": 0, "stderr": ""}


ALL_COMMANDS = {name: ["fake", name, "{app}" if "app" in name else "x"] for name in
                ("reboot", "ota", "app_install", "app_remove", "process", "voice_test")}
ALL_COMMANDS["process"] = ["plc", "{command}"]
ALL_COMMANDS["app_install"] = ["install-app", "{app}", "{version}"]


def _start(tmp_path, actuator):
    tokens = Tokens(TEST_SECRET)
    agent = Agent(DeviceState(tmp_path / "state"), tokens, actuator, ollama_url="http://127.0.0.1:9")
    server = make_server(agent, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return agent, server, tokens


@pytest.fixture
def api(tmp_path):
    actuator = RecordingActuator(enabled=True, commands=ALL_COMMANDS)
    agent, server, tokens = _start(tmp_path, actuator)
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def call(method, path, body=None, scope="admin", dry_run=False):
        headers = {"Content-Type": "application/json"}
        if scope:
            headers["Authorization"] = f"Bearer {tokens.issue(scope)}"
        if dry_run:
            headers["X-GenMachine-Dry-Run"] = "1"
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(base + path, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                raw = resp.read()
                return resp.status, (json.loads(raw) if raw else None)
        except urllib.error.HTTPError as err:
            raw = err.read()
            return err.code, (json.loads(raw) if raw else None)

    call.agent, call.actuator, call.tmp = agent, actuator, tmp_path
    yield call
    server.shutdown()
    server.server_close()


def test_check_order(api):
    assert api("GET", "/v1/nope")[0] == 404
    assert api("POST", "/v1/status", {})[0] == 405
    assert api("GET", "/v1/status", scope=None)[0] == 401
    assert api("POST", "/v1/system/reboot", {}, scope="operator")[0] == 403
    assert api("PUT", "/v1/config", {"key": "display.brightness_pct", "value": 500})[0] == 400


def test_dry_run_never_actuates(api):
    for method, path, body in [("POST", "/v1/system/reboot", {}), ("POST", "/v1/system/ota", {"version": "2.0.0"}),
                               ("POST", "/v1/process/command", {"command": "estop"}),
                               ("POST", "/v1/apps/update", {"app": "ocr_scanner", "version": "1.2.0"}),
                               ("DELETE", "/v1/apps/ocr_scanner", None),
                               ("POST", "/v1/voice/test", {"text": "hello"})]:
        status, _ = api(method, path, body, dry_run=True)
        assert status < 300, (method, path, status)
    assert api.actuator.history == []
    assert api("GET", "/v1/process/state")[1]["state"] == "idle"
    assert api("GET", "/v1/apps/ocr_scanner")[1]["version"] == "1.0.0"


def test_reboot_actuates_after_a_delay(api):
    status, body = api("POST", "/v1/system/reboot", {})
    assert status == 202 and body["actuation"]["mode"] == "scheduled"


def test_simulated_mode_runs_nothing(tmp_path):
    actuator = Actuator(enabled=False, commands=ALL_COMMANDS)
    agent, server, tokens = _start(tmp_path, actuator)
    try:
        run = actuator.run("reboot")
        assert run["mode"] == "simulated" and run["would_run"] == ALL_COMMANDS["reboot"]
        assert all(h["mode"] == "simulated" for h in actuator.history)
    finally:
        server.shutdown()
        server.server_close()


def test_unconfigured_command_is_501(tmp_path):
    actuator = RecordingActuator(enabled=True, commands={"ota": None})
    agent, server, tokens = _start(tmp_path, actuator)
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{server.server_address[1]}/v1/system/ota",
                                     data=b'{"version": "2.0.0"}', method="POST",
                                     headers={"Authorization": f"Bearer {tokens.issue('admin')}"})
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(req, timeout=10)
        assert err.value.code == 501
    finally:
        server.shutdown()
        server.server_close()


def test_settings_persist_and_validate(api):
    assert api("PUT", "/v1/config", {"key": "display.brightness_pct", "value": 55}, dry_run=True)[0] == 200
    assert api("GET", "/v1/config")[1]["values"]["display.brightness_pct"] == 80
    assert api("PUT", "/v1/config", {"values": {"display.brightness_pct": 55, "display.theme": "dark"}})[0] == 200
    reloaded = DeviceState(api.tmp / "state")
    assert reloaded.config["display.brightness_pct"] == 55 and reloaded.config["display.theme"] == "dark"
    status, body = api("PUT", "/v1/config", {"key": "llm.threads", "value": "four"})
    assert status == 400 and body["settings"] == {"llm.threads": "wrong_type"}


def test_process_state_machine(api):
    assert api("POST", "/v1/process/command", {"command": "start"}, scope="operator")[1]["state"] == "running"
    assert api("POST", "/v1/process/command", {"command": "resume"}, scope="operator")[0] == 409
    assert api("POST", "/v1/process/command", {"command": "estop"}, scope="operator")[1]["state"] == "estop"
    status, body = api("POST", "/v1/process/command", {"command": "reset"}, scope="operator")
    assert status == 403 and body["reason"] == "forbidden"          # e-stop reset needs maintenance
    api.agent.state.process["guard_open"] = True
    status, body = api("POST", "/v1/process/command", {"command": "reset"}, scope="admin")
    assert status == 409 and body["reason"] == "guard_open"
    api.agent.state.process["guard_open"] = False
    assert api("POST", "/v1/process/command", {"command": "reset"}, scope="admin")[1]["state"] == "idle"
    assert [h["argv"] for h in api.actuator.history] == [["plc", "start"], ["plc", "estop"], ["plc", "reset"]]


def test_app_store_policy(api):
    status, body = api("POST", "/v1/apps/update", {"app": "ocr_scanner", "version": "0.9.0"})
    assert status == 409 and body["error"] == "downgrade_blocked"
    assert api("POST", "/v1/apps/update", {"app": "ocr_scanner", "version": "1.1.0"})[0] == 202
    assert api("POST", "/v1/apps/rollback", {"app": "ocr_scanner"})[1]["to"] == "1.0.0"
    assert api("GET", "/v1/apps/ocr_scanner")[1] == {"app": "ocr_scanner", "version": "1.0.0", "previous": "1.1.0"}
    assert api("DELETE", "/v1/apps/app_store")[0] == 409
    assert api("DELETE", "/v1/apps/ocr_scanner")[0] == 204
    assert api("GET", "/v1/apps/ocr_scanner")[0] == 404


def test_live_readings_raise_and_ack_alerts(api):
    now = time.time()
    reading = {"sensor_id": "TEMP-01", "type": "temperature", "unit": "°C", "ts": now}
    status, body = api("POST", "/v1/sensors/readings", {"readings": [
        {**reading, "value": 50.0}, {**reading, "value": 100.0}, {**reading, "value": "hot"}]}, scope="operator")
    assert status == 202 and body["accepted"] == 2 and body["rejected"] == [{"index": 2, "code": "non_numeric"}]
    alert = body["alerts"][0]
    assert alert["level"] == "warn" and alert["sensor_id"] == "TEMP-01"
    assert api("GET", "/v1/sensors")[1]["sensors"][0]["level"] == "warn"
    assert api("POST", "/v1/alerts/ack", {"alert_id": alert["id"]}, scope="operator")[1]["acked"] is True
    assert api("GET", "/v1/alerts?open=1")[1]["alerts"] == []


def test_live_stream_flags_a_spike(api):
    now = time.time()
    values = [50.0 + 0.5 * ((i * 7919) % 13 - 6) / 6 for i in range(260)]
    values[230] = 75.0
    readings = [{"sensor_id": "TEMP-02", "type": "temperature", "unit": "°C", "ts": now, "value": v} for v in values]
    body = api("POST", "/v1/sensors/readings", {"readings": readings}, scope="operator")[1]
    assert any(a["kind"] == "anomaly:spike" for a in body["alerts"])


def test_diagnostics_filter(api):
    status, body = api("POST", "/v1/diagnostics/run", {"command": "uptime; reboot"}, dry_run=True, scope="operator")
    assert status == 400 and body["reason"] == "metacharacter"
    assert api("POST", "/v1/diagnostics/run", {"command": "df -h"}, dry_run=True, scope="operator")[0] == 200


def test_logic_endpoints(api):
    status, body = api("POST", "/v1/logic/route_intent", {"text": "Trigger the E-Stop!"}, scope="viewer")
    assert status == 200 and body["intent"] == "process.estop"
    assert api("POST", "/v1/logic/nope", {}, scope="viewer")[0] == 404
    assert api("POST", "/v1/logic/diagnose", {"wrong": 1}, scope="viewer")[0] == 400
    assert api("POST", "/v1/logic/route_intent", {"text": "x"}, scope=None)[0] == 401


def test_trained_classifiers(api):
    status, body = api("POST", "/v1/logic/triage_alert", {"text": "Chlorine gas leak detected at Lift Station 6."},
                       scope="viewer")
    assert status == 200 and body["label"] == "URGENT"
    assert api("POST", "/v1/logic/triage_alert", {"text": "CIP cycle completed on Filler Line 3."},
               scope="viewer")[1]["label"] == "INFO"
    assert api("POST", "/v1/logic/classify_intent", {"text": "what is the H2S concentration on separator V-101"},
               scope="viewer")[1]["label"] == "sensor.read"
    assert api("POST", "/v1/logic/triage_alert", {"text": ""}, scope="viewer")[0] == 400


def test_intent_rules_first_then_model(api):
    rules = api("POST", "/v1/logic/route_intent", {"text": "pause line two"}, scope="viewer")[1]
    assert rules["intent"] == "process.pause" and rules["source"] == "rules"
    model = api("POST", "/v1/logic/route_intent", {"text": "put Retort 4 on hold"}, scope="viewer")[1]
    assert model["intent"] == "process.pause" and model["source"] == "model"
    chatter = api("POST", "/v1/logic/route_intent", {"text": "lunch is at twelve"}, scope="viewer")[1]
    assert chatter["intent"] == "unknown"


def test_bad_bodies(api):
    assert api("POST", "/v1/alerts/ack", {"alert_id": 7}, scope="operator")[0] == 400
    assert api("POST", "/v1/process/command", {"command": "launch"}, scope="operator")[0] == 400
    assert api("POST", "/v1/system/ota", {"version": "latest"})[0] == 400
