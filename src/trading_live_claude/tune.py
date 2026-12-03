"""Auto-tune: backtest a strategy x symbol grid, score by Sharpe / |max DD|, pick winners.

The CLI command `trading tune` calls into this. Results are written to
`config/trading.yaml` so the autonomous daemon can pick them up on next restart.
"""
from __future__ import annotations

import math
from collections.abc import Hashable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .analysis.calibration import calibrate_for
from .analysis.classification import confusion
from .analysis.labeling import forward_return, label_events
from .analysis.lens_audit import MAX_EVENTS, LensResult, future_by_group, reliability_by_group
from .backtest import BacktestEngine
from .backtest.metrics import Metrics
from .backtest.sharpe_inference import TrialDeflation, deflate_trials
from .brokers.base import Broker
from .config import write_trading_yaml
from .data import CandleCache, MarketData
from .logging_setup import get_logger
from .scoring.objective import ObjectiveAdapter, ObjectiveInput
from .strategies import STRATEGIES
from .strategies.base import StrategyContext

log = get_logger(__name__)

# Default tuning objective: Sortino / |max drawdown| — downside-risk-adjusted return.
# Swap to "sharpe_over_dd", "precision", "f_beta", … via the scoring.objective registry.
DEFAULT_OBJECTIVE = "sortino_over_dd"


@dataclass
class TuneResult:
    strategy: str
    symbol: str
    sharpe: float
    max_drawdown: float
    cagr: float
    win_rate: float
    num_trades: int
    score: float
    sortino: float = 0.0
    precision: float | None = None
    recall: float | None = None

    @classmethod
    def from_backtest(
        cls,
        strategy: str,
        symbol: str,
        m: Metrics,
        *,
        precision: float | None = None,
        recall: float | None = None,
        objective: str = DEFAULT_OBJECTIVE,
    ) -> TuneResult:
        # Score comes from the swappable objective adapter, so the optimization
        # target is a config string rather than a hardcoded ratio (default Sortino/DD).
        oi = ObjectiveInput(
            sharpe=float(m.sharpe),
            max_drawdown=float(m.max_drawdown),
            sortino=float(m.sortino),
            cagr=float(m.cagr),
            win_rate=float(m.win_rate),
            num_trades=int(m.num_trades),
            precision=precision,
            recall=recall,
        )
        score = ObjectiveAdapter.from_name(objective).score(oi)
        return cls(
            strategy=strategy,
            symbol=symbol,
            sharpe=float(m.sharpe),
            max_drawdown=float(m.max_drawdown),
            cagr=float(m.cagr),
            win_rate=float(m.win_rate),
            num_trades=int(m.num_trades),
            score=float(score),
            sortino=float(m.sortino),
            precision=precision,
            recall=recall,
        )


def deflate_grid(returns: dict[tuple[str, str], pd.Series]) -> TrialDeflation | None:
    """Each trial's PSR and deflated Sharpe, against every trial the grid ran.

    ``returns`` maps ``(strategy, symbol)`` to that backtest's per-bar returns, time-indexed. The
    verdicts live in the returned ``rows`` keyed the same way, never on ``TuneResult``: the
    persisted scoreboard does not grow (``tests/test_tune_lens.py``). ``None`` under two trials.
    """
    keyed: dict[Hashable, pd.Series] = {k: v for k, v in returns.items() if len(v.dropna()) >= 2}
    if len(keyed) < 2:
        return None
    return deflate_trials(keyed)


# Curated universe: broad ETFs first (lower idiosyncratic risk), megacaps second.
DEFAULT_TUNE_UNIVERSE: tuple[str, ...] = (
    "XIC.TO", "VFV.TO", "XEF.TO", "XIU.TO", "ZAG.TO",
    "VOO", "SPY", "QQQ", "IWM", "VTI",
    "AAPL", "MSFT", "GOOGL", "NVDA", "AMZN",
    "RY.TO", "TD.TO", "ENB.TO",
)

DEFAULT_TUNE_STRATEGIES: tuple[str, ...] = (
    "bollinger", "rsi_meanrevert", "ema_crossover", "macd", "momentum_breakout",
)

DEFAULT_LABEL_HORIZON = 10  # bars; the forward window run_tune labels (and the lens audit reads)


# --------------------------------------------------------------------------- lens audit (advisory)
#
# An optional second opinion printed beside the scoreboard (``trading tune --lens-audit``). It is a
# ruler, not a gate: it never reorders ``results``, never feeds ``pick_config`` / ``apply_tune`` and
# adds no field to ``TuneResult`` (``asdict`` of that is what gets persisted to trading.yaml).

ENTRY_FEATURES: tuple[str, ...] = ("ret_5", "ret_20", "ret_60", "vol_20")
# Daily bars: 10 trading days can span ~14 calendar days. 1.6 calendar days per bar is a
# conservative upper bound, so a label window is never treated as closed before it really is.
AUDIT_DAYS_PER_BAR = 1.6

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class CandidateEvents:
    """Entry-bar observations for one (strategy, symbol), kept only for the optional lens audit."""

    strategy: str
    symbol: str
    day: FloatArray  # calendar day number of each entry bar
    features: FloatArray  # n x len(ENTRY_FEATURES), all known at the bar's close
    outcome: FloatArray  # forward return over the label horizon


@dataclass(frozen=True)
class LensVerdicts:
    """What the audit says about one scoreboard row. ``None`` means too little data to say."""

    reliability: LensResult | None  # read from the same strategy's entries on other symbols
    future: LensResult | None  # read from this symbol's own matured history
    n_events: int
    thinned_by: int = 1


def entry_events(
    strategy: str, symbol: str, df: pd.DataFrame, entry: pd.Series, *, horizon: int
) -> CandidateEvents | None:
    """Entry bars with backward-looking features and the realized forward return.

    Features use only data up to and including the bar (trailing returns, trailing volatility),
    the same anchor ``label_events`` uses, so nothing here looks ahead. Bars whose forward window
    runs off the end, or whose trailing window is incomplete, are dropped, never zero-filled.
    """
    if "time" not in df.columns:
        return None  # cannot align events across symbols without dates
    close = df["close"].astype(float)
    feats = pd.DataFrame({
        "ret_5": close.pct_change(5),
        "ret_20": close.pct_change(20),
        "ret_60": close.pct_change(60),
        "vol_20": close.pct_change().rolling(20).std(),
    })
    fwd = forward_return(close, horizon)
    fired = entry.astype(float).clip(0, 1).round().astype(bool)
    ok = fired & feats.notna().all(axis=1) & fwd.notna()
    if not bool(ok.any()):
        return None
    days = (pd.to_datetime(df["time"], utc=True) - pd.Timestamp("1970-01-01", tz="UTC")).dt.days
    return CandidateEvents(
        strategy=strategy,
        symbol=symbol,
        day=days[ok].to_numpy(dtype=float),
        features=feats[ok].to_numpy(dtype=float),
        outcome=fwd[ok].to_numpy(dtype=float),
    )


def _thin(events: list[CandidateEvents], limit: int) -> tuple[list[CandidateEvents], int]:
    """Keep every k-th event per symbol until the total fits the lens module's dense-matrix limit."""
    stride = 1
    while sum(-(-len(e.outcome) // stride) for e in events) > limit:
        stride += 1
    if stride == 1:
        return events, 1
    return [
        replace(e, day=e.day[::stride], features=e.features[::stride], outcome=e.outcome[::stride])
        for e in events
    ], stride


def audit_candidates(
    events: Iterable[CandidateEvents],
    *,
    label_horizon: int = DEFAULT_LABEL_HORIZON,
    n_perm: int = 500,
    seed: int = 7,
) -> dict[tuple[str, str], LensVerdicts]:
    """Lens verdicts per (strategy, symbol), one attention matrix per strategy.

    Events for a strategy are pooled across its symbols; each symbol is then scored separately
    (read only from the other symbols for reliability, only from its own matured past for future).
    A strategy or symbol with too little data gets ``None`` for that lens, never a made-up verdict.
    """
    by_strategy: dict[str, list[CandidateEvents]] = {}
    for e in events:
        by_strategy.setdefault(e.strategy, []).append(e)
    horizon_days = math.ceil(label_horizon * AUDIT_DAYS_PER_BAR)

    out: dict[tuple[str, str], LensVerdicts] = {}
    for strategy in sorted(by_strategy):
        # sorted by symbol so the answer does not depend on which backtest thread finished first
        evs, stride = _thin(sorted(by_strategy[strategy], key=lambda e: e.symbol), MAX_EVENTS)
        x = np.vstack([e.features for e in evs])
        y = np.concatenate([e.outcome for e in evs])
        t = np.concatenate([e.day for e in evs])
        g = np.concatenate([np.full(len(e.outcome), e.symbol) for e in evs])
        rel: dict[object, LensResult] = {}
        fut: dict[object, LensResult] = {}
        try:
            rel = reliability_by_group(x, y, g, time=t, label_horizon=horizon_days,
                                       n_perm=n_perm, seed=seed)
        except ValueError as exc:
            log.info("tune.lens_audit.reliability_skipped", strategy=strategy, reason=str(exc))
        try:
            fut = future_by_group(x, y, g, time=t, label_horizon=horizon_days,
                                  n_perm=n_perm, seed=seed)
        except ValueError as exc:
            log.info("tune.lens_audit.future_skipped", strategy=strategy, reason=str(exc))
        for e in evs:
            out[(strategy, e.symbol)] = LensVerdicts(
                rel.get(e.symbol), fut.get(e.symbol), len(e.outcome), stride)
    return out


def lens_cell(r: LensResult | None) -> str:
    """One table cell: a yes/no verdict with the numbers behind it, or n/a."""
    if r is None:
        return "n/a"
    return f"{'yes' if r.supported else 'no'} (rho {r.spearman:+.2f}, p {r.p_value:.2f})"


def run_tune(
    broker: Broker,
    cache: CandleCache,
    *,
    symbols: Iterable[str] = DEFAULT_TUNE_UNIVERSE,
    strategies: Iterable[str] = DEFAULT_TUNE_STRATEGIES,
    years: float = 5.0,
    parallel: int = 4,
    objective: str = DEFAULT_OBJECTIVE,
    label_horizon: int = DEFAULT_LABEL_HORIZON,
    label_up_threshold: float = 0.03,
    audit_sink: list[CandidateEvents] | None = None,
    deflation_sink: list[TrialDeflation] | None = None,
) -> list[TuneResult]:
    """Run every (strategy, symbol) combo and return ranked results.

    Each combo is scored on ``objective`` (a name in ``scoring.objective``) and
    carries its signal-quality precision/recall computed against forward-return
    labels, so the scoreboard shows both stages' health next to P&L.

    ``audit_sink``, when given, collects each successful combo's entry-bar events for the optional
    lens audit. It is write-only from here: results, ranking and scores are identical with or
    without it.

    ``deflation_sink``, when given, receives one :class:`TrialDeflation`: every row's Sharpe
    deflated against the best that luck would produce from this many (correlation-netted) trials,
    keyed by ``(strategy, symbol)``. Like the audit sink it is write-only: ranking, scores and the
    persisted scoreboard are identical with or without it.
    """
    market = MarketData(broker, cache=cache)
    engine = BacktestEngine()
    trial_returns: dict[tuple[str, str], pd.Series] = {}

    def _one(strategy_name: str, symbol: str) -> TuneResult | None:
        try:
            df = market.history(symbol=symbol, years=years, interval="1d")
            if df.empty or len(df) < 252:
                return None
            # Asset-class calibrated instance: Bollinger bands widen for crypto, tighten
            # for FX; windows scale with the symbol's mean-reversion half-life. Strategies
            # without a calibrator (kalman_pairs, arima_garch, …) fall through to defaults.
            if strategy_name not in STRATEGIES:
                return None
            strat = calibrate_for(strategy_name, symbol)
            signals = strat.generate_signals(df, StrategyContext(symbol=symbol))
            labels = label_events(df, horizon=label_horizon, up_threshold=label_up_threshold)
            rep = confusion(signals["entry"], labels)
            result = engine.run(strategy=strat, df=df, symbol=symbol, timeframe="1d")
            row = TuneResult.from_backtest(
                strategy_name,
                symbol,
                result.metrics,
                precision=rep.precision,
                recall=rep.recall,
                objective=objective,
            )
            if deflation_sink is not None:
                rets = result.returns
                if "time" in df.columns and len(df) == len(rets):
                    rets = pd.Series(rets.to_numpy(), index=pd.to_datetime(df["time"]).to_numpy())
                trial_returns[(strategy_name, symbol)] = rets  # one key per worker
            if audit_sink is not None:
                # Own handler: a fault in the optional audit must never cost a candidate its row.
                try:
                    ev = entry_events(strategy_name, symbol, df, signals["entry"], horizon=label_horizon)
                except Exception as audit_exc:
                    log.warning("tune.lens_audit.events_failed", strategy=strategy_name,
                                symbol=symbol, error=str(audit_exc))
                else:
                    if ev is not None:
                        audit_sink.append(ev)  # list.append is atomic under the GIL
            return row
        except Exception as e:
            log.warning("tune.combo.failed", strategy=strategy_name, symbol=symbol, error=str(e))
            return None

    out: list[TuneResult] = []
    with ThreadPoolExecutor(max_workers=parallel) as pool:
        futures = [pool.submit(_one, s, sym) for s in strategies for sym in symbols]
        for fut in as_completed(futures):
            r = fut.result()
            if r is not None:
                out.append(r)
    out.sort(key=lambda r: r.score, reverse=True)
    if deflation_sink is not None:
        try:
            td = deflate_grid(trial_returns)
        except Exception as exc:  # advisory: a fault here must never cost the tune its scoreboard
            log.warning("tune.deflation.failed", error=str(exc))
            td = None
        if td is not None:
            log.info("tune.deflation", n_trials=td.n_trials, n_effective=round(td.n_effective, 1),
                     sr_benchmark_per_bar=round(td.sr_benchmark, 4))
            deflation_sink.append(td)
    return out


def best_strategy_per_symbol(results: list[TuneResult], *, min_trades: int = 5) -> dict[str, str]:
    """Map each symbol to its highest-scoring strategy (for per-symbol monitoring).

    Only combos with at least ``min_trades`` are eligible, so a symbol isn't assigned
    a strategy that barely traded. Symbols with no eligible combo are omitted.
    """
    best: dict[str, TuneResult] = {}
    for r in results:
        if r.num_trades < min_trades:
            continue
        cur = best.get(r.symbol)
        if cur is None or r.score > cur.score:
            best[r.symbol] = r
    return {symbol: r.strategy for symbol, r in best.items()}


def _dsr_of(r: TuneResult, deflation: TrialDeflation | None) -> float:
    row = deflation.rows.get((r.strategy, r.symbol)) if deflation is not None else None
    return float(row.dsr) if row is not None else math.nan


def pick_config(results: list[TuneResult], *, min_trades: int = 15, max_drawdown_cap: float = -0.20,
                dsr_min: float | None = None,
                deflation: TrialDeflation | None = None) -> dict[str, object] | None:
    """From ranked results pick: best strategy, top 3 symbols for that strategy.

    Filters: require >= min_trades and max_drawdown >= max_drawdown_cap (i.e. not worse than -20%).
    ``dsr_min`` (opt-in; None = off, the default) also requires each row's deflated Sharpe, from
    ``deflation`` (``run_tune(deflation_sink=...)``), to reach it: a row whose Sharpe is not
    separable from the best that luck gives from this many trials is not eligible. A row with no
    DSR (unmeasurable) is not eligible either. The ranking itself is unchanged.
    Returns the trading.yaml update dict, or None if nothing passes filters.
    """
    if dsr_min is not None and deflation is None:
        raise ValueError("dsr_min needs the grid's deflation (run_tune(deflation_sink=...))")
    eligible = [r for r in results if r.num_trades >= min_trades and r.max_drawdown >= max_drawdown_cap]
    if dsr_min is not None:
        eligible = [r for r in eligible if _dsr_of(r, deflation) >= dsr_min]
    if not eligible:
        return None
    winner = eligible[0]
    # Pick top-3 symbols that also use this strategy.
    same_strategy = [r for r in eligible if r.strategy == winner.strategy][:3]
    picked_symbols = [r.symbol for r in same_strategy] or [winner.symbol]

    update: dict[str, object] = {
        "default_strategy": winner.strategy,
        "default_symbols": ",".join(picked_symbols),
        "autonomous_strategy": winner.strategy,
        "autonomous_symbols": ",".join(picked_symbols),
        "last_tune": {
            "ran_at": datetime.now(UTC).isoformat(),
            "winner": asdict(winner),
            "picked_symbols": picked_symbols,
            "scoreboard": [asdict(r) for r in eligible[:20]],
        },
    }
    if dsr_min is not None and deflation is not None:
        last = update["last_tune"]
        assert isinstance(last, dict)
        last["dsr_filter"] = {
            "dsr_min": dsr_min, "n_trials": deflation.n_trials,
            "n_effective": deflation.n_effective, "sr_benchmark_per_bar": deflation.sr_benchmark,
            "picked_dsr": {r.symbol: _dsr_of(r, deflation) for r in same_strategy},
        }
    return update


def apply_tune(results: list[TuneResult], *, dry_run: bool = False, dsr_min: float | None = None,
               deflation: TrialDeflation | None = None) -> dict[str, object] | None:
    update = pick_config(results, dsr_min=dsr_min, deflation=deflation)
    if update is None:
        return None
    if not dry_run:
        write_trading_yaml(update)
    return update


# --------------------------------------------------------------------------- DSR filter walk-forward
#
# Does requiring a deflated Sharpe pick better out of sample than the plain ranking? Each fold runs
# the grid on a training window, picks with and without the filter exactly as pick_config does, and
# trades the pick (equal weight across its symbols) on the next, unseen window. A policy that picks
# nothing holds cash for that fold, which is the filter's whole point and is scored as such.

POLICIES: tuple[str, ...] = ("baseline", "dsr")


@dataclass(frozen=True)
class FilterFold:
    train_start: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    n_trials: int
    picks: dict[str, tuple[str, tuple[str, ...]] | None]  # policy -> (strategy, symbols) or None
    oos_return: dict[str, float]                              # policy -> total return over the test window


@dataclass(frozen=True)
class FilterWalkForward:
    folds: list[FilterFold]
    summary: dict[str, dict[str, float]]  # policy -> {total_return, sharpe, abstained, folds}
    dsr_min: float


def _window(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    t = pd.to_datetime(df["time"], utc=True)
    return df.loc[(t >= start) & (t < end)].reset_index(drop=True)


def walk_forward_dsr_filter(
    frames: dict[str, pd.DataFrame], strategies: Iterable[str], *, dsr_min: float = 0.95,
    folds: int = 4, train_days: int = 3 * 365, test_days: int = 182, min_trades: int = 15,
    max_drawdown_cap: float = -0.20, objective: str = DEFAULT_OBJECTIVE, warmup_bars: int = 252,
) -> FilterWalkForward:
    """Walk the tune selection forward with and without the DSR filter. Frames need ``time`` + OHLCV.

    Folds are consecutive ``test_days`` windows ending at the last bar any frame has, each trained
    on the ``train_days`` before it. Pure over the frames: no broker, no file writes.
    """
    strategies = [s for s in strategies if s in STRATEGIES]
    end = max(pd.to_datetime(df["time"], utc=True).max() for df in frames.values() if not df.empty)
    engine = BacktestEngine()
    out: list[FilterFold] = []
    oos: dict[str, list[float]] = {p: [] for p in POLICIES}
    for f in range(folds):
        test_end = end + pd.Timedelta(days=1) - pd.Timedelta(days=test_days * (folds - 1 - f))
        test_start = test_end - pd.Timedelta(days=test_days)
        train_start = test_start - pd.Timedelta(days=train_days)
        results: list[TuneResult] = []
        rets: dict[tuple[str, str], pd.Series] = {}
        for sym, df in frames.items():
            train = _window(df, train_start, test_start)
            if len(train) < 252:
                continue
            for name in strategies:
                try:
                    res = engine.run(calibrate_for(name, sym), train, symbol=sym)
                except Exception as e:
                    log.warning("tune.wf.train_failed", strategy=name, symbol=sym, error=str(e))
                    continue
                results.append(TuneResult.from_backtest(name, sym, res.metrics, objective=objective))
                rets[(name, sym)] = pd.Series(res.returns.to_numpy(),
                                              index=pd.to_datetime(train["time"], utc=True).to_numpy())
        results.sort(key=lambda r: r.score, reverse=True)
        td = deflate_grid(rets)
        picks: dict[str, tuple[str, tuple[str, ...]] | None] = {}
        fold_ret: dict[str, float] = {}
        for policy in POLICIES:
            if policy == "baseline":
                upd = pick_config(results, min_trades=min_trades, max_drawdown_cap=max_drawdown_cap)
            elif td is None:            # under two trials there is nothing to deflate against
                upd = None
            else:
                upd = pick_config(results, min_trades=min_trades, max_drawdown_cap=max_drawdown_cap,
                                  dsr_min=dsr_min, deflation=td)
            if upd is None:
                picks[policy] = None
                fold_ret[policy] = 0.0
                n_days = max(1, len(pd.bdate_range(test_start, test_end)) - 1)
                oos[policy].extend([0.0] * n_days)
                continue
            strat = str(upd["default_strategy"])
            syms = tuple(str(upd["default_symbols"]).split(","))
            picks[policy] = (strat, syms)
            legs = []
            for sym in syms:
                df = frames[sym]
                t = pd.to_datetime(df["time"], utc=True)
                hist = df.loc[t < test_end].reset_index(drop=True)
                n_warm = int((pd.to_datetime(hist["time"], utc=True) < test_start).sum())
                if n_warm == 0 or n_warm >= len(hist):
                    continue
                warm = min(n_warm, warmup_bars)
                hist = hist.iloc[n_warm - warm:].reset_index(drop=True)
                res = engine.run(calibrate_for(strat, sym), hist, symbol=sym, warmup_bars=warm)
                legs.append(pd.Series(res.returns.to_numpy(),
                                      index=pd.to_datetime(hist["time"], utc=True).iloc[warm:].dt.normalize().to_numpy()))
            book = pd.concat(legs, axis=1).mean(axis=1).fillna(0.0) if legs else pd.Series(dtype=float)
            fold_ret[policy] = float((1.0 + book).prod() - 1.0) if len(book) else 0.0
            oos[policy].extend(book.tolist())
        out.append(FilterFold(train_start, test_start, test_end, len(results), picks, fold_ret))
    summary: dict[str, dict[str, float]] = {}
    for policy in POLICIES:
        r = np.asarray(oos[policy], dtype=float)
        sd = float(r.std(ddof=1)) if r.size > 1 else 0.0
        summary[policy] = {
            "total_return": float(np.prod([1.0 + f.oos_return[policy] for f in out]) - 1.0),
            "sharpe": float(r.mean() / sd * math.sqrt(252.0)) if sd > 0 else 0.0,
            "abstained": float(sum(f.picks[policy] is None for f in out)),
            "folds": float(len(out)),
        }
    return FilterWalkForward(out, summary, dsr_min)

