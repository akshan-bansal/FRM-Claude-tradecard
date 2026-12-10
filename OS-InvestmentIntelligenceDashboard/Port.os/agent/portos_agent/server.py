"""HTTP API of the Port.os agent.

Every request goes through the same checks, in this order:
  404 unknown path · 405 wrong method · 401 bad token · 403 scope too low · 400 invalid body.
Then one of three things happens:
  dry run   (header X-GenMachine-Dry-Run: 1)  validate and answer with a plan; change nothing, run nothing
  simulate  (agent started without --actuate) update the agent's state; log external commands instead
  actuate   (agent started with --actuate)    update state and run the configured external commands
"""
from __future__ import annotations

import json
import logging
import re
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from portos_agent import __version__, bridge, card_check, contract, system
from portos_agent.logic import control, intent, security, sensors
from portos_agent.state import DeviceState
from portos_agent.tokens import Tokens

log = logging.getLogger("portos_agent")
DRY_RUN_HEADER = "X-GenMachine-Dry-Run"
MAX_BODY = 1 << 20
MAX_READINGS = 1000
POLICY_STATUS = {"downgrade_blocked": 409, "nothing_to_rollback": 409, "insufficient_storage": 507,
                 "signature_invalid": 422, "download_failed": 502, "invalid_version": 400, "unknown_op": 400}


class ApiError(Exception):
    def __init__(self, status: int, message: str, **extra):
        super().__init__(message)
        self.status = status
        self.body = {"error": message, **extra}


class LogBuffer(logging.Handler):
    """Keeps the agent's recent log lines for GET /v1/logs on hosts without journald."""

    def __init__(self, capacity: int = 2000):
        super().__init__()
        self.lines: deque = deque(maxlen=capacity)
        self.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))

    def emit(self, record):
        self.lines.append(self.format(record))


@dataclass
class Request:
    method: str
    path: str
    query: dict
    body: dict
    claims: dict
    dry_run: bool
    params: dict = field(default_factory=dict)


def _text(body: dict, key: str, pattern: re.Pattern | None = None, max_len: int = 200) -> str:
    value = body.get(key)
    if not isinstance(value, str) or not value or len(value) > max_len:
        raise ApiError(400, f"'{key}' must be a non-empty string of at most {max_len} characters")
    if pattern is not None and not pattern.match(value):
        raise ApiError(400, f"'{key}' has an invalid format: {value!r}")
    return value


class Agent:
    def __init__(self, state: DeviceState, tokens: Tokens, actuator: system.Actuator,
                 ollama_url: str = "http://127.0.0.1:11434", log_buffer: LogBuffer | None = None,
                 webhud: bridge.WebHUDClient | None = None):
        self.state, self.tokens, self.actuator = state, tokens, actuator
        self.webhud = webhud                  # the TradeCard WebHUD's read-only bridge; None when not configured
        self.ollama_url = ollama_url.rstrip("/")
        self.log_buffer = log_buffer or LogBuffer()
        self.started = time.time()
        self.routes = {
            "/v1/status": {"GET": (self.status, "viewer", 200)},
            "/v1/sensors": {"GET": (self.list_sensors, "viewer", 200)},
            "/v1/sensors/readings": {"POST": (self.ingest, "operator", 202)},
            "/v1/alerts": {"GET": (self.list_alerts, "viewer", 200)},
            "/v1/alerts/ack": {"POST": (self.ack_alert, "operator", 200)},
            "/v1/metrics": {"GET": (self.metrics, "viewer", 200)},
            "/v1/apps": {"GET": (self.list_apps, "viewer", 200)},
            "/v1/apps/install": {"POST": (lambda r: self.app_op("install", r), "admin", 202)},
            "/v1/apps/update": {"POST": (lambda r: self.app_op("update", r), "admin", 202)},
            "/v1/apps/rollback": {"POST": (lambda r: self.app_op("rollback", r), "admin", 202)},
            "/v1/config": {"GET": (self.config_get, "viewer", 200), "PUT": (self.config_put, "admin", 200)},
            "/v1/process/command": {"POST": (self.process_command, "operator", 200)},
            "/v1/process/state": {"GET": (self.process_state, "viewer", 200)},
            "/v1/system/reboot": {"POST": (self.reboot, "admin", 202)},
            "/v1/system/ota": {"POST": (self.ota, "admin", 202)},
            "/v1/network": {"GET": (self.network_get, "viewer", 200), "PUT": (self.network_put, "admin", 200)},
            "/v1/logs": {"GET": (self.logs, "operator", 200)},
            "/v1/diagnostics/run": {"POST": (self.diagnostics, "operator", 200)},
            "/v1/models": {"GET": (self.models, "viewer", 200)},
            "/v1/voice/test": {"POST": (self.voice_test, "operator", 200)},
            "/v1/bridge/prompts": {"GET": (self.bridge_prompts, "viewer", 200)},
            "/v1/bridge/check": {"POST": (self.bridge_check, "viewer", 200)},
        }
        self.patterns = [
            (re.compile(r"^/v1/apps/(?P<app>[a-z][a-z0-9_]{1,40})$"),
             {"GET": (self.app_get, "viewer", 200), "DELETE": (self.app_delete, "admin", 204)}),
            (re.compile(r"^/v1/logic/(?P<fn>[a-z_]{1,40})$"), {"POST": (self.logic, "viewer", 200)}),
        ]
        self.logic_functions = {
            "route_intent": intent.route_intent,
            "evaluate_zone": lambda **kw: security.evaluate_zone(
                loiter_seconds=self.state.config["vision.loiter_seconds"], **kw),
            "validate_reading": sensors.validate_reading,
            "detect_anomalies": lambda **kw: sensors.detect_anomalies(**self.state.detector_params(), **kw),
            "diagnose": sensors.diagnose,
            "alert_state": sensors.alert_state,
            "process_command": control.process_command,
            "select_link": lambda **kw: control.select_link(**self._failover_params(), **kw),
            "appstore_op": control.appstore_op,
            "validate_config": control.validate_config,
            "sanitize_command": control.sanitize_command,
            "triage_alert": lambda text: self._classify("alert_triage", text),
            "classify_intent": lambda text: self._classify("intent", text),
        }

    # ── dispatch ─────────────────────────────────────────────────────────────
    def resolve(self, path: str):
        if path in self.routes:
            return self.routes[path], {}
        for rx, methods in self.patterns:
            m = rx.match(path)
            if m:
                return methods, m.groupdict()
        return None, {}

    def handle(self, method: str, raw_path: str, headers, raw_body: bytes) -> tuple[int, dict | None, dict]:
        url = urlsplit(raw_path)
        methods, params = self.resolve(url.path)
        if methods is None:
            return 404, {"error": f"no such endpoint: {url.path}"}, {}
        if method not in methods:
            return 405, {"error": f"{method} is not allowed on {url.path}"}, {"Allow": ", ".join(sorted(methods))}
        handler, scope, success = methods[method]
        auth = headers.get("Authorization") or ""
        claims = self.tokens.verify(auth[7:].strip() if auth.startswith("Bearer ") else None)
        if claims is None:
            return 401, {"error": "missing, malformed, forged or expired token"}, {"WWW-Authenticate": "Bearer"}
        if contract.SCOPE_RANK[claims["scope"]] < contract.SCOPE_RANK[scope]:
            return 403, {"error": f"this needs the {scope} scope; the token has {claims['scope']}"}, {}
        try:
            body = self._parse(raw_body) if method in ("POST", "PUT") else {}
            req = Request(method, url.path, parse_qs(url.query), body, claims,
                          headers.get(DRY_RUN_HEADER) == "1", params)
            result = handler(req)
        except ApiError as err:
            return err.status, err.body, {}
        except system.NotConfigured as err:
            return 501, {"error": f"no '{err}' command is configured; add one to commands.json"}, {}
        except Exception:
            log.exception("%s %s failed", method, url.path)
            return 500, {"error": "internal error; see the agent log"}, {}
        status, payload = result if isinstance(result, tuple) else (success, result)
        return status, payload, {}

    @staticmethod
    def _parse(raw: bytes) -> dict:
        if not raw.strip():
            return {}
        try:
            data = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise ApiError(400, "the body is not valid JSON")
        if not isinstance(data, dict):
            raise ApiError(400, "the body must be a JSON object")
        return data

    @staticmethod
    def _classify(model_name: str, text) -> dict:
        from portos_agent import models

        if not isinstance(text, str) or not text.strip():
            raise ApiError(400, "'text' must be a non-empty string")
        clf = models.get(model_name)
        if clf is None:
            raise ApiError(503, f"the {model_name} model is not trained; run training/classifiers/train.py")
        return clf.predict(text)

    def _failover_params(self) -> dict:
        c = self.state.config
        return {"gbe_max_loss": c["network.failover_loss_pct"] / 100, "wifi_min_rssi": c["network.wifi_min_rssi_dbm"],
                "stable_after_s": c["network.gbe_stable_s"]}

    def _checked(self, run: dict, what: str, **context) -> dict:
        if run["mode"] == "executed" and run.get("returncode") != 0:
            raise ApiError(502, f"{what} failed", actuation=run, **context)
        return run

    # ── system ───────────────────────────────────────────────────────────────
    def status(self, req):
        return {"status": "ok", "agent": "portos-agent", "version": __version__,
                "uptime_s": round(time.time() - self.started), "actuate": self.actuator.enabled,
                "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    def metrics(self, req):
        with self.state.lock:
            agent = {"uptime_s": round(time.time() - self.started), "sensors": len(self.state.sensors),
                     "open_alerts": sum(not a["acked"] for a in self.state.alerts)}
        return {**system.metrics(self.state.dir), "agent": agent}

    def reboot(self, req):
        if req.dry_run:
            return {"dry_run": True, "action": "reboot"}
        return {"action": "reboot", "actuation": self.actuator.run("reboot", delay_s=2.0)}

    def ota(self, req):
        version = _text(req.body, "version", contract.SEMVER, 20)
        if req.dry_run:
            return {"dry_run": True, "action": "ota", "version": version}
        run = self._checked(self.actuator.run("ota", version=version), "the OTA update")
        return {"action": "ota", "version": version, "actuation": run}

    def logs(self, req):
        unit = (req.query.get("unit") or ["genmachine-agent"])[0]
        lines = (req.query.get("lines") or ["200"])[0]
        if not control.SERVICE.match(unit):
            raise ApiError(400, "unit must be a genmachine-* service")
        if not lines.isdigit() or not 1 <= int(lines) <= 1000:
            raise ApiError(400, "lines must be between 1 and 1000")
        journal = system.journal(unit, int(lines))
        if journal is not None:
            return {"source": "journal", "unit": unit, "lines": journal}
        if unit != "genmachine-agent":
            raise ApiError(503, "journalctl is not available on this host")
        return {"source": "agent", "unit": unit, "lines": list(self.log_buffer.lines)[-int(lines):]}

    def diagnostics(self, req):
        command = _text(req.body, "command", max_len=300)
        verdict = control.sanitize_command(command)
        if not verdict["allowed"]:
            raise ApiError(400, "command refused", reason=verdict["reason"])
        if req.dry_run:
            return {"dry_run": True, "command": command, "allowed": True}
        result = system.run_diagnostic(command.split())
        if result is None:
            raise ApiError(503, f"{command.split()[0]} is not installed on this host")
        return {"command": command, **result}

    def models(self, req):
        configured = self.state.config["llm.model"]
        try:
            with urllib.request.urlopen(f"{self.ollama_url}/api/tags", timeout=2) as resp:
                names = [m.get("name", "") for m in json.loads(resp.read()).get("models", [])]
            ollama = "ready"
        except (urllib.error.URLError, OSError, ValueError):
            names, ollama = [], "unreachable"
        loaded = any(n == configured or n.startswith(configured + ":") for n in names)
        return {"ollama": ollama, "configured": configured, "available": loaded, "models": names}

    def voice_test(self, req):
        text = _text(req.body, "text", max_len=200)
        if req.dry_run:
            return {"dry_run": True, "action": "voice_test", "text": text}
        run = self.actuator.run("voice_test", stdin=text, voice=self.state.config["voice.tts_voice"])
        return {"action": "voice_test", "actuation": self._checked(run, "the voice test")}

    # ── sensors and alerts ───────────────────────────────────────────────────
    def list_sensors(self, req):
        with self.state.lock:
            return {"sensors": sorted(self.state.sensors.values(), key=lambda s: s["sensor_id"])}

    def ingest(self, req):
        readings = req.body.get("readings", [req.body] if "sensor_id" in req.body else None)
        if not isinstance(readings, list) or not readings:
            raise ApiError(400, "send one reading, or {\"readings\": [...]}")
        if len(readings) > MAX_READINGS:
            raise ApiError(413, f"at most {MAX_READINGS} readings per request")
        now, accepted, rejected = time.time(), [], []
        for i, reading in enumerate(readings):
            code = sensors.validate_reading(reading, now)["code"] if isinstance(reading, dict) else "not_an_object"
            if code == "ok":
                accepted.append(reading)
            else:
                rejected.append({"index": i, "code": code})
        if req.dry_run:
            return {"dry_run": True, "accepted": len(accepted), "rejected": rejected}
        raised = [alert for reading in accepted for alert in self.state.ingest(reading)]
        return {"accepted": len(accepted), "rejected": rejected, "alerts": raised}

    def list_alerts(self, req):
        open_only = (req.query.get("open") or ["0"])[0] in ("1", "true")
        with self.state.lock:
            alerts = [dict(a) for a in reversed(self.state.alerts) if not (open_only and a["acked"])]
        return {"alerts": alerts}

    def ack_alert(self, req):
        alert_id = _text(req.body, "alert_id", re.compile(r"^ALR-\d{4,}$"), 20)
        if req.dry_run:
            return {"dry_run": True, "action": "ack", "alert_id": alert_id}
        alert = self.state.ack(alert_id, by=req.claims["scope"])
        if alert is None:
            raise ApiError(404, f"no alert {alert_id}")
        return alert

    # ── apps ─────────────────────────────────────────────────────────────────
    def list_apps(self, req):
        with self.state.lock:
            return {"apps": dict(self.state.apps)}

    def app_get(self, req):
        app = req.params["app"]
        with self.state.lock:
            entry = self.state.apps.get(app)
        if entry is None:
            raise ApiError(404, f"{app} is not installed")
        return {"app": app, **entry}

    def app_delete(self, req):
        app = req.params["app"]
        with self.state.lock:
            if app not in self.state.apps:
                raise ApiError(404, f"{app} is not installed")
            if app in contract.CORE_APPS:
                raise ApiError(409, f"{app} is a core app and cannot be removed")
            if req.dry_run:
                return 204, None
            self._checked(self.actuator.run("app_remove", app=app), "removing the app")
            del self.state.apps[app]
            self.state.save_apps()
        return 204, None

    def app_op(self, op: str, req):
        app = _text(req.body, "app", contract.APP_ID, 41)
        size = req.body.get("size_mb", 0)
        if isinstance(size, bool) or not isinstance(size, (int, float)) or size < 0:
            raise ApiError(400, "'size_mb' must be a non-negative number")
        with self.state.lock:
            entry = self.state.apps.get(app)
            installed = entry["version"] if entry else None
            if op != "install" and entry is None:
                raise ApiError(404, f"{app} is not installed")
            target = entry.get("previous") if op == "rollback" else _text(req.body, "version", contract.SEMVER, 20)
            # The installer command downloads and verifies the package; the agent enforces version and space policy.
            verdict = control.appstore_op(op, app, installed, target, size_mb=size,
                                          free_mb=system.free_mb(self.state.dir), signature_ok=True,
                                          network_ok=True)["result"]
            plan = {"op": op, "app": app, "from": installed, "to": target, "result": verdict}
            if req.dry_run:
                return {"dry_run": True, **plan}
            if verdict != "success":
                raise ApiError(POLICY_STATUS.get(verdict, 409), verdict, **plan)
            run = self._checked(self.actuator.run("app_install", app=app, version=target), "the installer", **plan)
            self.state.apps[app] = {"version": target, "previous": installed}
            self.state.save_apps()
        return {**plan, "actuation": run}

    # ── settings and network ─────────────────────────────────────────────────
    def config_get(self, req):
        with self.state.lock:
            return {"values": dict(self.state.config)}

    def _apply_settings(self, req, changes: dict):
        errors = {k: control.validate_config(k, v)["code"] for k, v in changes.items()}
        errors = {k: code for k, code in errors.items() if code != "ok"}
        if errors:
            raise ApiError(400, "invalid settings", settings=errors)
        if req.dry_run:
            return {"dry_run": True, "changes": changes}
        self.state.set_config(changes)
        return {"values": changes}

    def config_put(self, req):
        if isinstance(req.body.get("values"), dict):
            changes = req.body["values"]
        elif "key" in req.body:
            changes = {_text(req.body, "key", max_len=80): req.body.get("value")}
        else:
            raise ApiError(400, "send {\"key\": ..., \"value\": ...} or {\"values\": {...}}")
        if not changes:
            raise ApiError(400, "no settings given")
        return self._apply_settings(req, changes)

    def network_get(self, req):
        return {"preferred_link": self.state.config["network.preferred_link"], "links": system.links()}

    def network_put(self, req):
        if "preferred_link" not in req.body:
            raise ApiError(400, "send {\"preferred_link\": \"gbe\" | \"wifi\"}")
        return self._apply_settings(req, {"network.preferred_link": req.body["preferred_link"]})

    # ── process control ──────────────────────────────────────────────────────
    def process_state(self, req):
        with self.state.lock:
            return dict(self.state.process)

    def process_command(self, req):
        command = req.body.get("command")
        if command not in contract.PROCESS_COMMANDS:
            raise ApiError(400, f"'command' must be one of {', '.join(contract.PROCESS_COMMANDS)}")
        role = contract.ROLE_FOR_SCOPE[req.claims["scope"]]
        with self.state.lock:
            current = self.state.process["state"]
            verdict = control.process_command(current, command, role, self.state.process["guard_open"])
            if req.dry_run:
                return {"dry_run": True, "from": current, **verdict}
            if not verdict["allowed"]:
                return (403 if verdict["reason"] == "forbidden" else 409), {"from": current, **verdict}
            run = self._checked(self.actuator.run("process", command=command), "the process driver")
            self.state.process["state"] = verdict["state"]
        log.warning("process %s -> %s by %s (%s)", current, verdict["state"], role, command)
        return {"from": current, **verdict, "actuation": run}

    # ── TradeCard bridge (read-only) ─────────────────────────────────────────
    def _webhud(self) -> bridge.WebHUDClient:
        if self.webhud is None:
            raise ApiError(503, "no TradeCard WebHUD is configured; start the agent with --webhud-url and the "
                                "bridge token in PORTOS_WEBHUD_TOKEN or --webhud-token-file")
        return self.webhud

    def bridge_prompts(self, req):
        since = (req.query.get("since") or [None])[0]
        limit = (req.query.get("limit") or [None])[0]
        if since is not None and (not since or len(since) > 64):
            raise ApiError(400, "since must be a cursor of at most 64 characters")
        if limit is not None and (not limit.isdigit() or not 1 <= int(limit) <= 500):
            raise ApiError(400, "limit must be between 1 and 500")
        webhud = self._webhud()
        try:
            page = webhud.prompts(since=since, limit=int(limit) if limit else None)
        except bridge.BridgeError as err:
            raise ApiError(502, str(err), webhud=webhud.base_url) from None
        return {**page.to_dict(), "webhud": webhud.base_url, "shim": webhud.base_url}   # "shim": its key before 2026-12-10

    def bridge_check(self, req):
        try:
            reading = card_check.CardReading.from_dict(req.body)
        except card_check.ReadingError as err:
            raise ApiError(400, str(err)) from None
        webhud = self._webhud()
        try:
            pending = webhud.pending()
        except bridge.BridgeError as err:
            raise ApiError(502, str(err), webhud=webhud.base_url) from None
        result = card_check.check_card(reading, pending)
        if not result.ok:
            log.warning("card check failed: %s (closest %s, differs on %s)", result.reason, result.closest,
                        ", ".join(result.mismatches) or "nothing")
        return {**result.to_dict(), "webhud": webhud.base_url, "shim": webhud.base_url}

    # ── decision logic ───────────────────────────────────────────────────────
    def logic(self, req):
        fn = self.logic_functions.get(req.params["fn"])
        if fn is None:
            raise ApiError(404, f"no logic function {req.params['fn']}")
        try:
            return fn(**req.body)
        except TypeError as err:
            raise ApiError(400, f"bad arguments for {req.params['fn']}: {err}")


def make_server(agent: Agent, host: str = "127.0.0.1", port: int = 8700) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        server_version = f"portos-agent/{__version__}"
        sys_version = ""
        protocol_version = "HTTP/1.1"
        timeout = 30

        def _serve(self):
            start = time.perf_counter()
            length = self.headers.get("Content-Length") or "0"
            if not length.isdigit() or int(length) > MAX_BODY:
                status, payload, extra = 413, {"error": "the body is too large or its length is invalid"}, {}
                self.close_connection = True
            else:
                raw = self.rfile.read(int(length)) if int(length) else b""
                status, payload, extra = agent.handle(self.command, self.path, self.headers, raw)
            data = b"" if payload is None or status == 204 else json.dumps(payload).encode()
            self.send_response(status)
            for key, value in extra.items():
                self.send_header(key, value)
            if data:
                self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if data:
                self.wfile.write(data)
            log.info("%s %s %d %.1fms", self.command, self.path.split("?")[0], status,
                     (time.perf_counter() - start) * 1000)

        do_GET = do_POST = do_PUT = do_DELETE = _serve

        def log_message(self, fmt, *args):  # access lines are logged in _serve
            pass

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server
