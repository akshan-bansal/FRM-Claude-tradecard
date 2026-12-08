"""Realm 5 · Control & Integration — Remote Mgmt, Process Control, App Store. 800 tests."""
from __future__ import annotations

import pytest

from genmachine.cases import as_params
from genmachine.cases import control as C
from genmachine.tokens import make_token

pytestmark = pytest.mark.realm5


def _token(case) -> str | None:
    state = case.params.get("token_state", "valid_admin")
    return {
        "valid_admin": lambda: make_token("admin"),
        "viewer": lambda: make_token("viewer"),
        "expired": lambda: make_token("admin", ttl_s=-60),
        "missing": lambda: None,
        "malformed": lambda: case.params["malformed"],
    }[state]()


@pytest.mark.parametrize("case", as_params(C.api_contract()))
def test_api_contract(case, http):
    status = http.request(case.params["method"], case.params["path"], _token(case))
    assert status == case.expect["status"], f"{case.params['method']} {case.params['path']} -> {status}"


@pytest.mark.parametrize("case", as_params(C.auth()))
def test_auth(case, http):
    status = http.request(case.params["method"], case.params["path"], _token(case))
    assert status == case.expect["status"], (
        f"{case.params['token_state']} token on {case.params['path']} -> {status}, expected {case.expect['status']}")


@pytest.mark.parametrize("case", as_params(C.process_command()))
def test_process_command(case, logic):
    out = logic.call("process_command", **case.params)
    assert out == case.expect, f"{case.params} -> {out}"


@pytest.mark.parametrize("case", as_params(C.network_failover()))
def test_network_failover(case, logic):
    out = logic.call("select_link", **case.params)
    assert out["link"] == case.expect["link"], f"{case.params} -> {out['link']}"


@pytest.mark.parametrize("case", as_params(C.app_store()))
def test_app_store(case, logic):
    out = logic.call("appstore_op", **case.params)
    assert out["result"] == case.expect["result"], f"{case.id} -> {out['result']}"


@pytest.mark.parametrize("case", as_params(C.config()))
def test_config_validation(case, logic):
    out = logic.call("validate_config", key=case.params["key"], value=case.params["value"])
    assert out["code"] == case.expect["code"], f"{case.params['key']} = {case.params['value']!r} -> {out['code']}"


@pytest.mark.parametrize("case", as_params(C.command_filter()))
def test_diagnostics_command_filter(case, logic):
    out = logic.call("sanitize_command", command=case.params["command"])
    verdict = "allowed" if out["allowed"] else f"refused ({out.get('reason')})"
    assert out["allowed"] == case.expect["allowed"], f"{case.params['command']!r} was {verdict}"
