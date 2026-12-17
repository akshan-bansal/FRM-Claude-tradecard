"""Framework walkthrough, KEY: data -> stock analysis -> correlations -> simulation -> risk -> execution.

Instructor answer key. The student copy is framework_walkthrough_hollow.py, generated from this file.
Blocks between ``BEGIN-FILL`` and ``END-FILL`` are the exercises.

Runs offline on synthetic prices. It never touches a live broker, and the router writes its journals
to a temporary directory, so nothing lands in the repo's ``state/`` (which is ground truth).

    PYTHONPATH=src python docs/teaching/framework_walkthrough_key.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from trading_live_claude.analysis.rmt import denoise_correlation
from trading_live_claude.brokers.models import Order, OrderAction, Quote
from trading_live_claude.brokers.paper import PaperBroker
from trading_live_claude.execution.journal import OrderJournal
from trading_live_claude.execution.router import OrderIntent, Router
from trading_live_claude.risk.heat import PortfolioHeat
from trading_live_claude.risk.kill_switch import KillSwitch
from trading_live_claude.risk.sizing import PositionSizer, SizingResult
from trading_live_claude.risk.var import historical_var
from trading_live_claude.signals.indicators import sma

SYMBOLS = ("AAA", "BBB", "CCC", "DDD")
N_BARS = 756  # about three trading years of daily bars
SEED = 7
STARTING_EQUITY = 100_000.0
FAST, SLOW = 10, 50
ACCOUNT = "PAPER-001"


# ---------------------------------------------------------------------------
# Step 0 (given). Synthetic market: one shared factor plus idiosyncratic noise.
# The shared factor is what makes the names correlated, which Step 3 needs.
# ---------------------------------------------------------------------------
def synthetic_closes(seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    market = rng.normal(0.0003, 0.010, N_BARS)
    cols: dict[str, np.ndarray] = {}
    for i, sym in enumerate(SYMBOLS):
        beta = 0.6 + 0.2 * i
        idio = rng.normal(0.0, 0.012, N_BARS)
        cols[sym] = 50.0 * (1 + 0.5 * i) * np.exp(np.cumsum(beta * market + idio))
    index = pd.bdate_range("2023-01-02", periods=N_BARS, freq="B")
    return pd.DataFrame(cols, index=index)


# ---------------------------------------------------------------------------
# Step 1. DATA IMPORT: make the raw candles safe to analyse.
# ---------------------------------------------------------------------------
def clean_closes(closes: pd.DataFrame) -> pd.DataFrame:
    # BEGIN-FILL: Step 1 | Sort the index by date. Forward-fill gaps of at most 2 bars. Drop any row that is still missing. Assert every price is positive, then return the frame.
    out = closes.sort_index().ffill(limit=2).dropna()
    assert (out > 0).all().all(), "prices must be positive"
    return out
    # END-FILL


def check_step1(raw: pd.DataFrame, clean: pd.DataFrame) -> None:
    assert clean.index.is_monotonic_increasing, "index must be sorted"
    assert not clean.isna().any().any(), "no gaps may survive cleaning"
    assert len(clean) >= len(raw) - 3, "a one-bar gap should be filled, not dropped wholesale"
    print(f"  step 1 ok: {len(clean)} bars x {clean.shape[1]} symbols")


# ---------------------------------------------------------------------------
# Step 2. STOCK ANALYSIS: a signal that is only ever acted on in the future.
# ---------------------------------------------------------------------------
def sma_cross_entry(close: pd.Series, fast: int = FAST, slow: int = SLOW) -> pd.Series:
    # BEGIN-FILL: Step 2 | Compute the boolean sma(fast) > sma(slow). SHIFT it by one bar, so the decision made on bar t's close is acted on at bar t+1. Fill the leading NaN with False and return a bool Series.
    cross = sma(close, fast) > sma(close, slow)
    entry = cross.shift(1, fill_value=False)
    return entry.fillna(False).astype(bool)
    # END-FILL


def check_no_lookahead(close: pd.Series) -> None:
    """Poke the final bar. No earlier entry may change, because none should depend on it."""
    base = sma_cross_entry(close)
    poked = close.copy()
    poked.iloc[-1] *= 10.0
    assert base.equals(sma_cross_entry(poked)), "entry depends on a future bar: lookahead bias"


def analyse_stock(close: pd.Series) -> dict[str, float]:
    ret = close.pct_change().dropna()
    entry = sma_cross_entry(close)
    return {
        "ann_vol": float(ret.std() * np.sqrt(252)),
        "time_invested": float(entry.mean()),
        "buy_hold_ret": float(close.iloc[-1] / close.iloc[0] - 1),
    }


def check_step2(closes: pd.DataFrame) -> None:
    for sym in closes.columns:
        check_no_lookahead(closes[sym])
    print("  step 2 ok: no lookahead on any symbol")


# ---------------------------------------------------------------------------
# Step 3. CORRELATIONS: sample correlation is noisy; denoise it.
# ---------------------------------------------------------------------------
def denoise(returns: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    # BEGIN-FILL: Step 3 | corr = returns.corr(). Run denoise_correlation(corr.to_numpy(), n_obs=len(returns)). Wrap res.clean_corr back into a DataFrame with corr's labels. Count the eigenvalues above res.threshold (these are the real structure). Return (clean_frame, n_signal).
    corr = returns.corr()
    res = denoise_correlation(corr.to_numpy(), n_obs=len(returns))
    clean = pd.DataFrame(res.clean_corr, index=corr.index, columns=corr.columns)
    n_signal = int((res.eigenvalues > res.threshold).sum())
    return clean, n_signal
    # END-FILL


def check_step3(returns: pd.DataFrame, clean: pd.DataFrame, n_signal: int) -> None:
    assert np.allclose(np.diag(clean.to_numpy()), 1.0), "a correlation matrix has a unit diagonal"
    assert n_signal >= 1, "the shared factor should show up as at least one signal eigenvalue"
    raw = returns.corr().to_numpy()
    off = ~np.eye(len(raw), dtype=bool)
    print(
        f"  step 3 ok: {n_signal} signal eigenvalue(s); "
        f"mean off-diagonal corr raw={raw[off].mean():.3f} denoised={clean.to_numpy()[off].mean():.3f}"
    )


# ---------------------------------------------------------------------------
# Step 4. SIMULATION: what could this strategy do over the next month?
# ---------------------------------------------------------------------------
def strategy_returns(closes: pd.DataFrame) -> pd.Series:
    """Given: an equal-weight book, each name earning its return only on bars it is invested."""
    rets = closes.pct_change().fillna(0.0)
    held = pd.DataFrame({s: sma_cross_entry(closes[s]) for s in closes.columns}).astype(float)
    return (held * rets).mean(axis=1).rename("strategy")


def block_bootstrap(
    returns: pd.Series, n_paths: int, horizon: int, block: int = 10, seed: int = SEED
) -> np.ndarray:
    # BEGIN-FILL: Step 4a | Build n_paths paths of length horizon. Each path is stitched from random contiguous blocks of `block` historical returns, so volatility clustering survives. Use rng = np.random.default_rng(seed). Starts are drawn in [0, len(x) - block]. Return an array of shape (n_paths, horizon).
    x = returns.to_numpy()
    rng = np.random.default_rng(seed)
    n_blocks = -(-horizon // block)  # ceiling division
    starts = rng.integers(0, len(x) - block + 1, size=(n_paths, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_paths, -1)[:, :horizon]
    return np.asarray(x[idx], dtype=float)
    # END-FILL


def path_stats(paths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # BEGIN-FILL: Step 4b | wealth = cumprod(1 + r) along axis 1. terminal = wealth[:, -1] - 1. Max drawdown per path is the worst (wealth / running peak - 1), reported as a POSITIVE number. Return (terminal, max_drawdown).
    wealth = np.cumprod(1.0 + paths, axis=1)
    peak = np.maximum.accumulate(wealth, axis=1)
    terminal = wealth[:, -1] - 1.0
    max_dd = -(wealth / peak - 1.0).min(axis=1)
    return terminal, max_dd
    # END-FILL


def check_step4(terminal: np.ndarray, max_dd: np.ndarray, n_paths: int) -> None:
    assert terminal.shape == (n_paths,) and max_dd.shape == (n_paths,)
    assert (max_dd >= 0).all(), "drawdown is reported as a positive number"
    print(
        f"  step 4 ok: median 1-month return {np.median(terminal):+.2%}, "
        f"5th pct {np.percentile(terminal, 5):+.2%}, median max DD {np.median(max_dd):.2%}"
    )


# ---------------------------------------------------------------------------
# Step 5. RISK: how much can we lose, and how big may one position be?
# ---------------------------------------------------------------------------
def risk_report(
    strat: pd.Series, terminal: np.ndarray, closes: pd.DataFrame, sym: str, equity: float
) -> dict[str, object]:
    # BEGIN-FILL: Step 5 | var_daily = historical_var(strat, 0.95). var_month_sim = -np.percentile(terminal, 5). atr_proxy = mean absolute daily price move over 14 bars (we have closes only). sizing = PositionSizer(risk_pct=0.01, atr_multiple=2.0).size(equity=equity, entry=last close, atr_value=atr_proxy, conviction=1.0). heat_ok = PortfolioHeat(cap_pct=0.05).admits(equity=equity, existing_risk=0.0, additional_risk=sizing.dollar_risk). Return a dict with those values under the keys used below.
    var_daily = historical_var(strat, 0.95)
    var_month_sim = float(-np.percentile(terminal, 5))
    px = float(closes[sym].iloc[-1])
    atr_proxy = float(closes[sym].diff().abs().rolling(14).mean().iloc[-1])
    sizing: SizingResult = PositionSizer(risk_pct=0.01, atr_multiple=2.0).size(
        equity=equity, entry=px, atr_value=atr_proxy, conviction=1.0
    )
    heat_ok = PortfolioHeat(cap_pct=0.05).admits(
        equity=equity, existing_risk=0.0, additional_risk=sizing.dollar_risk
    )
    return {
        "var_daily": var_daily,
        "var_month_sim": var_month_sim,
        "sizing": sizing,
        "heat_ok": heat_ok,
    }
    # END-FILL


def check_step5(report: dict[str, object], horizon: int) -> None:
    var_daily = report["var_daily"]
    var_month_sim = report["var_month_sim"]
    sizing = report["sizing"]
    assert isinstance(var_daily, float) and isinstance(var_month_sim, float)
    assert isinstance(sizing, SizingResult) and sizing.shares > 0
    assert report["heat_ok"] is True, "one position should fit inside a 5% heat cap"
    print(
        f"  step 5 ok: 1-day VaR95={var_daily:.2%}; sqrt-time scaled to {horizon}d="
        f"{var_daily * horizon**0.5:.2%} vs simulated {horizon}d 5th pct loss={var_month_sim:.2%}"
    )
    print(
        f"           sizing: {sizing.shares:.0f} sh at {sizing.entry:.2f}, "
        f"stop {sizing.stop:.2f}, dollar risk {sizing.dollar_risk:,.0f}"
    )


# ---------------------------------------------------------------------------
# Step 6. EXECUTION: the only road to an order is Router.submit.
# ---------------------------------------------------------------------------
class SyntheticFeed:
    """The market-data half of a broker, offline. It can quote. It has no way to place an order."""

    name = "synthetic"
    venue = "synthetic"

    def __init__(self, closes: pd.DataFrame) -> None:
        self._closes = closes
        self._ids = {s: i + 1 for i, s in enumerate(closes.columns)}

    def quote(self, symbol: str) -> Quote:
        px = float(self._closes[symbol].iloc[-1])
        return Quote(
            symbol=symbol,
            symbolId=self._ids[symbol],
            bidPrice=px * 0.9995,
            askPrice=px * 1.0005,
            lastTradePrice=px,
        )

    def quotes(self, symbols: list[str]) -> list[Quote]:
        return [self.quote(s) for s in symbols]


def submit_paper_buy(
    feed: SyntheticFeed,
    sym: str,
    shares: float,
    stop: float,
    state_dir: Path,
    equity: float,
) -> Order | None:
    # BEGIN-FILL: Step 6 | Build a PaperBroker(feed, starting_equity=equity, journal_dir=state_dir / "paper", fill_model="touch"). Build Router(mode="paper", broker=broker, journal=OrderJournal(state_dir / "journal"), kill_switch=KillSwitch(state_dir / "halt", paper=True), heat=PortfolioHeat(cap_pct=0.05)). Build an OrderIntent for a BUY of `shares` at the feed's last price, with stop=stop, account_number=ACCOUNT, strategy="sma_cross_demo", risk_dollars=(entry - stop) * shares. Call router.submit(intent, equity=equity, existing_risk=0.0, open_positions=0) and return its result (an Order, or None if the gates rejected it).
    broker = PaperBroker(
        feed,  # duck-typed: PaperBroker only calls quote()
        starting_equity=equity,
        journal_dir=state_dir / "paper",
        fill_model="touch",
    )
    router = Router(
        mode="paper",
        broker=broker,
        journal=OrderJournal(state_dir / "journal"),
        kill_switch=KillSwitch(state_dir / "halt", paper=True),
        heat=PortfolioHeat(cap_pct=0.05),
    )
    entry = float(feed.quote(sym).lastTradePrice or 0.0)
    intent = OrderIntent(
        symbol=sym,
        action=OrderAction.BUY,
        shares=shares,
        entry=entry,
        stop=stop,
        target=None,
        strategy="sma_cross_demo",
        risk_dollars=(entry - stop) * shares,
        account_number=ACCOUNT,
    )
    return router.submit(intent, equity=equity, existing_risk=0.0, open_positions=0)
    # END-FILL


def check_step6(order: Order | None) -> None:
    assert order is not None, "a sized, in-budget paper BUY should pass the gates"
    print(
        f"  step 6 ok: paper order id={order.id} {order.action} {order.totalQuantity:.0f} {order.symbol}"
    )


# ---------------------------------------------------------------------------
# Driver (given). Each step feeds the next; a failed check says which step broke.
# ---------------------------------------------------------------------------
def main() -> None:
    raw = synthetic_closes()
    raw.iloc[120, 1] = np.nan  # one-bar gap, so Step 1 has something to do

    print("Step 1 — data import")
    closes = clean_closes(raw)
    check_step1(raw, closes)

    print("Step 2 — stock analysis")
    check_step2(closes)
    for sym in closes.columns:
        stats = analyse_stock(closes[sym])
        print(
            f"  {sym}: vol {stats['ann_vol']:.1%}, invested {stats['time_invested']:.0%} "
            f"of bars, buy&hold {stats['buy_hold_ret']:+.1%}"
        )

    print("Step 3 — correlations")
    returns = closes.pct_change().dropna()
    clean, n_signal = denoise(returns)
    check_step3(returns, clean, n_signal)

    print("Step 4 — simulation")
    strat = strategy_returns(closes).dropna()
    horizon, n_paths = 21, 5_000
    paths = block_bootstrap(strat, n_paths=n_paths, horizon=horizon)
    terminal, max_dd = path_stats(paths)
    check_step4(terminal, max_dd, n_paths)

    print("Step 5 — risk")
    sym = SYMBOLS[0]
    report = risk_report(strat, terminal, closes, sym, STARTING_EQUITY)
    check_step5(report, horizon)

    print("Step 6 — execution (paper router, temporary state)")
    sizing = report["sizing"]
    assert isinstance(sizing, SizingResult)
    with tempfile.TemporaryDirectory() as tmp:
        feed = SyntheticFeed(closes)
        order = submit_paper_buy(feed, sym, sizing.shares, sizing.stop, Path(tmp), STARTING_EQUITY)
        check_step6(order)

    print("All six steps pass.")


if __name__ == "__main__":
    main()
