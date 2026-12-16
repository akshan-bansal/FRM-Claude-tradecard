"""Local-only run guard: order-placing and loop commands refuse outside a declared local machine."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from trading_live_claude.cli import app
from trading_live_claude.run_guard import (
    LOCAL_ONLY_COMMANDS,
    RUN_LOCATION_ENV_VAR,
    RunLocationError,
    check_run_location,
)


def test_guarded_command_refused_when_unset() -> None:
    with pytest.raises(RunLocationError, match="local-only"):
        check_run_location("paper", env={})


@pytest.mark.parametrize("value", ["", "cloud", "LOCAL-ish", "1", "true"])
def test_guarded_command_refused_for_any_value_other_than_local(value: str) -> None:
    with pytest.raises(RunLocationError):
        check_run_location("live", env={RUN_LOCATION_ENV_VAR: value})


@pytest.mark.parametrize("value", ["local", "LOCAL", "  local  "])
def test_guarded_command_allowed_when_declared_local(value: str) -> None:
    check_run_location("autonomous", env={RUN_LOCATION_ENV_VAR: value})


@pytest.mark.parametrize("command", [None, "status", "backtest", "signal", "doctor", "risk-report"])
def test_read_only_commands_never_guarded(command: str | None) -> None:
    check_run_location(command, env={})


def test_every_listed_command_is_a_real_cli_command() -> None:
    names = {
        info.name or (info.callback.__name__ if info.callback else "").replace("_", "-")
        for info in app.registered_commands
    }
    names |= {"autonomous"}  # sub-typer group, registered by add_typer
    assert names >= LOCAL_ONLY_COMMANDS


def test_cli_paper_refused_without_declaration(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(RUN_LOCATION_ENV_VAR, raising=False)
    result = CliRunner().invoke(app, ["paper"])
    assert result.exit_code != 0
    assert isinstance(result.exception, RunLocationError)


def test_cli_status_still_runs_without_declaration(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(RUN_LOCATION_ENV_VAR, raising=False)
    result = CliRunner().invoke(app, ["status"])
    assert not isinstance(result.exception, RunLocationError)
