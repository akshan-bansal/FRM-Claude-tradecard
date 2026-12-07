"""SignalPolicy (signal-system plan, Phase 0.3): one description of which legs run on a strategy.

It must say what the flags already say. These tests pin that equivalence; there is no calibrated
table behind it.
"""
from __future__ import annotations

import pytest

from trading_live_claude.signals.policy import (
    LEG_NAMES,
    SignalPolicy,
    resolve_policies,
    resolve_policy,
)
from trading_live_claude.strategies import STRATEGIES


def test_all_legs_off_means_strategy_exit_only() -> None:
    p = resolve_policy("bollinger")
    assert p.legs == () and p.family == "mean_reversion"
    assert p.describe() == "bollinger [mean_reversion]: strategy exit only"


def test_the_interim_qt_config_exempts_ts_momentum_from_the_exits() -> None:
    kw = dict(profit_lock=True, profit_lock_exempt=("ts_momentum",), candle_exit=True,
              candle_exit_exempt=("ts_momentum",), overbought_exit=True, overbought_exit_exempt=("ts_momentum",))
    assert resolve_policy("bollinger", **kw).legs == ("profit_lock", "candle_exit", "overbought_exit")  # type: ignore[arg-type]
    assert resolve_policy("ts_momentum", **kw).legs == ()  # type: ignore[arg-type]


def test_an_exempt_leg_is_dropped_alone() -> None:
    p = resolve_policy("rsi_meanrevert", profit_lock=True, candle_exit=True, candle_exit_exempt=("rsi_meanrevert",))
    assert p.legs == ("profit_lock",)


def test_v4_needs_the_strategy_named_in_oversold_entry_only() -> None:
    assert resolve_policy("ts_momentum", oversold_entry=True, oversold_entry_only=("ts_momentum",)).oversold_entry
    assert not resolve_policy("bollinger", oversold_entry=True, oversold_entry_only=("ts_momentum",)).oversold_entry
    assert not resolve_policy("ts_momentum", oversold_entry=False, oversold_entry_only=("ts_momentum",)).oversold_entry


@pytest.mark.parametrize("name", sorted(STRATEGIES))
def test_matches_the_live_loops_own_tests_for_every_strategy(name: str) -> None:
    # The live loop runs an exit leg when it is on and ``strat.name not in exempt``, and V4 when
    # ``strat.name in oversold_entry_only``. The policy must agree for every registered strategy.
    exempt = frozenset({"ts_momentum", "bollinger"})
    only = frozenset({"ts_momentum", "dual_ma"})
    p = resolve_policy(name, profit_lock=True, profit_lock_exempt=exempt, candle_exit=True,
                       candle_exit_exempt=exempt, overbought_exit=True, overbought_exit_exempt=exempt,
                       oversold_entry=True, oversold_entry_only=only)
    assert p.profit_lock == (name not in exempt)
    assert p.candle_exit == (name not in exempt)
    assert p.overbought_exit == (name not in exempt)
    assert p.oversold_entry == (name in only)


def test_resolve_policies_dedupes_in_first_seen_order_and_records_the_source() -> None:
    out = resolve_policies(["bollinger", "ts_momentum", "bollinger"], profit_lock=True)
    assert list(out) == ["bollinger", "ts_momentum"]
    assert all(p.source == "flags" for p in out.values())


def test_payload_names_every_leg_flag() -> None:
    pl = resolve_policy("bollinger", profit_lock=True).to_payload()
    assert pl["legs"] == ["profit_lock"] and all(leg in pl for leg in LEG_NAMES)
    assert isinstance(SignalPolicy(**{k: v for k, v in pl.items() if k != "legs"}), SignalPolicy)  # type: ignore[arg-type]
