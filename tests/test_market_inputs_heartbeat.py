"""The heartbeat reads the newest shadow market inputs from the journals and shows them with their age."""
from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from trading_live_claude.intel.notification import format_heartbeat, format_market_inputs
from trading_live_claude.intel.overlay import IntelSnapshot
from trading_live_claude.monitor.market_inputs_feed import latest_market_inputs

NOW = datetime(2026, 12, 10, 15, 0, tzinfo=UTC)


def _row(value: float | None, *, pct: float | None = None, as_of: str = "2026-12-09", reason: str = "",
         names: int = 0) -> dict[str, Any]:
    detail = {"names": [f"S{i}" for i in range(names)]} if names else {}
    return {"value": value, "percentile": pct, "as_of": as_of, "history": 252, "detail": detail, "reason": reason}


def _payload(minutes_ago: float = 12.0, **rows: dict[str, Any]) -> dict[str, Any]:
    inputs = {"vix_term": _row(0.91, pct=0.34), "hyg_ief_z": _row(-1.2), "lqd_ief_z": _row(-0.4),
              "corr_lambda1": _row(0.42, pct=0.88, names=8)} | rows
    return {"as_of": (NOW - timedelta(minutes=minutes_ago)).isoformat(), "inputs": inputs}


def test_the_readings_are_shown_with_their_age_and_bar_date() -> None:
    assert format_market_inputs(_payload(), now=NOW) == [
        "VIX/VIX3M 0.91 (pct 0.34)", "HYG/IEF z -1.2", "LQD/IEF z -0.4", "λ1/N 0.42 over 8 names (pct 0.88)",
        "computed 12 min ago, bars to 2026-12-09"]


def test_a_reading_past_its_line_gets_a_plain_state_and_nothing_else_does() -> None:
    lines = format_market_inputs(_payload(vix_term=_row(1.08, pct=0.99), hyg_ief_z=_row(-2.3),
                                          corr_lambda1=_row(0.71, pct=0.95, names=6)), now=NOW)
    assert lines[0] == "VIX/VIX3M 1.08 (pct 0.99) — VIX curve inverted"
    assert lines[1] == "HYG/IEF z -2.3 — credit lagging treasuries"
    assert lines[2] == "LQD/IEF z -0.4"
    assert lines[3] == "λ1/N 0.71 over 6 names (pct 0.95) — names moving as one"
    assert not any(w in " ".join(lines) for w in ("buy", "sell", "reduce", "should"))   # describes, never directs


def test_a_missing_reading_shows_its_reason_and_a_short_history_has_no_percentile() -> None:
    lines = format_market_inputs(_payload(vix_term=_row(None, reason="^VIX: no IB in tests"),
                                          corr_lambda1=_row(0.4, names=4)), now=NOW)
    assert lines[0] == "VIX/VIX3M n/a: ^VIX: no IB in tests"
    assert lines[3] == "λ1/N 0.40 over 4 names"


def test_past_a_day_they_are_called_stale() -> None:
    fresh = format_market_inputs(_payload(minutes_ago=23 * 60), now=NOW)
    stale = format_market_inputs(_payload(minutes_ago=25 * 60), now=NOW)
    assert fresh[-1] == "computed 23.0 h ago, bars to 2026-12-09"
    assert stale[-1] == "STALE: no session has refreshed them in 25.0 h."
    assert format_market_inputs(_payload(minutes_ago=3 * 24 * 60), now=NOW)[-1].endswith("3.0 days.")


def test_bars_of_different_dates_show_the_span() -> None:
    lines = format_market_inputs(_payload(vix_term=_row(0.9, pct=0.3, as_of="2026-12-08")), now=NOW)
    assert lines[-1] == "computed 12 min ago, bars to 2026-12-08..2026-12-09"


def test_none_recorded_is_said_plainly() -> None:
    assert format_market_inputs(None) == ["none recorded: no session has journaled the market inputs yet."]


def _heartbeat(**kw: Any) -> str:
    _, body = format_heartbeat(snapshot=IntelSnapshot(strategic_risk=40.0), theses=[], poll=1, polls_total=96,
                               edges=10, strategic_risk_gate=67.0, conflict_gate=4, interval_hours=6.0, **kw)
    return body


def test_the_heartbeat_carries_the_section_only_when_given() -> None:
    assert "Market inputs" not in _heartbeat()
    body = _heartbeat(market_inputs_lines=format_market_inputs(_payload(), now=NOW))
    assert "Market inputs (shadow; recorded for measurement, read by no gate):" in body
    assert "  · VIX/VIX3M 0.91 (pct 0.34)" in body
    assert "  · none recorded" in _heartbeat(market_inputs_lines=format_market_inputs(None))


def test_the_newest_payload_wins_across_both_journals(tmp_path: Path) -> None:
    overlay, own = tmp_path / "intel_overlay.jsonl", tmp_path / "market_inputs.jsonl"
    older, newer = _payload(minutes_ago=60), _payload(minutes_ago=5)
    overlay.write_text("\n".join([
        json.dumps({"as_of": "x", "snapshot": {}, "market_inputs": older}),
        json.dumps({"as_of": "y", "snapshot": {}}),                       # a row without them
        '{"as_of": "z", "market_inputs": {"inputs": {',                   # a torn last line
    ]) + "\n", encoding="utf-8")
    own.write_text(json.dumps({"as_of": "w", "market_inputs": newer}) + "\n", encoding="utf-8")
    assert latest_market_inputs([overlay, own]) == newer
    assert latest_market_inputs([overlay]) == older
    assert latest_market_inputs([tmp_path / "absent.jsonl"]) is None
