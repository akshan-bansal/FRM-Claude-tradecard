"""Phase 5: judge shadow thesis signals by what followed them. It decides ELIGIBILITY, never promotion.

``NEXT_SESSION.md`` section 17. :mod:`~trading_live_claude.intel.thesis_signal` records what each thesis would have
said, in shadow, in the ledger's ``thesis`` stream. This module scores those records against prices that came
after them and says which (thesis, action) pairs have earned the user's attention. **A pass makes a pair eligible;
only the user's approval promotes it** (phase 6 is what would act, and it does not exist yet). Nothing on the order
path imports this module.

What counts as evidence:

* **Forward rows only.** A row marked ``replay`` was produced for a past moment and is never evidence; it is
  counted and set aside. :func:`evaluate_replay` scores replays for information, and nothing there is eligible.
* **Recorded before its outcome.** The ledger row's own timestamp must fall before the outcome window opens.
* **The chain holds.** If the ``thesis`` stream fails verification, nothing is judged.
* **Matured by ``now``.** The window's closing bar must exist and be dated no later than ``now``.

The outcome (user decision 2026-12-06): the window opens at the first daily close dated AFTER the signal's day,
so no starting price can predate the signal, and runs ``horizon_days`` bars (:func:`analysis.labeling.forward_return`).
Each action predicts a direction: ``confirm`` and ``entry`` gain when the price rises, ``veto`` and ``exit`` when it
falls. ``watch`` predicts none and is never promotable. Repeats of one thesis on one symbol whose windows open on
the same bar are one observation, since they share one outcome.

The test for each (thesis, action, horizon): the mean signed forward return against a date-rotation null, as in
:mod:`analysis.risk_lens`. Every observation's outcome is moved the same number of dates along the pair's own date
axis, at least one horizon, wrapping round. Each symbol's drift and the cross-section survive; only the timing is
broken, so a thesis that merely names a symbol in a bull market does not pass. One-sided p is
``(1 + #{null >= observed}) / (n_perm + 1)``.

Many pairs are tested, so p-values are corrected by Benjamini-Hochberg over every pair tested in one evaluation
(user decision 2026-12-06), and the report states how many were tested. Bars, set by the user on 2026-12-06:

* a pair is tested once it has :attr:`PromotionBars.min_dates` distinct window-opening dates (20);
* ``confirm`` / ``veto`` / ``exit`` are eligible at BH q <= :attr:`PromotionBars.fdr` (0.20) with a favourable mean;
* ``entry`` is held strictest: q <= :attr:`PromotionBars.entry_fdr` (0.10, half the FDR), twice the dates (40), and
  a favourable mean on the later half of its observations as well as on the whole.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any, Literal

import numpy as np
import pandas as pd

from trading_live_claude.analysis.labeling import forward_return
from trading_live_claude.intel.graph_store import stamp_to_us
from trading_live_claude.intel.thesis_signal import DIRECTION_TABLE_VERSION

PROMOTABLE: tuple[str, ...] = ("confirm", "veto", "exit", "entry")
# +1: the action is right when the price rises over the window; -1: when it falls.
FAVOURABLE: Mapping[str, float] = {"confirm": 1.0, "entry": 1.0, "veto": -1.0, "exit": -1.0}


@dataclass(frozen=True)
class PromotionBars:
    """What a pair must clear to be eligible. Defaults are the user's decisions of 2026-12-06."""

    fdr: float = 0.20
    entry_fdr: float = 0.10
    min_dates: int = 20
    entry_min_dates: int = 40
    entry_later_half: bool = True
    n_perm: int = 2000
    seed: int = 7

    def __post_init__(self) -> None:
        if not (0.0 < self.entry_fdr <= self.fdr < 1.0):
            raise ValueError("need 0 < entry_fdr <= fdr < 1: entry is held to the stricter bar")
        if not (2 <= self.min_dates <= self.entry_min_dates):
            raise ValueError("need 2 <= min_dates <= entry_min_dates")


DEFAULT_BARS = PromotionBars()


@dataclass(frozen=True)
class Observation:
    """One scored signal: the window it opened and what the price did."""

    thesis: str
    action: str
    symbol: str
    horizon_days: int
    start: date
    forward_return: float
    signed_return: float
    signal_id: str


@dataclass(frozen=True)
class PairResult:
    thesis: str
    action: str
    horizon_days: int
    n_obs: int
    n_dates: int
    mean_signed: float
    hit_rate: float
    later_half_mean: float | None
    p: float | None            # None = not tested (too few dates, or too short a date axis)
    q: float | None
    eligible: bool
    why: str


@dataclass(frozen=True)
class GateReport:
    as_of: str
    source: Literal["forward", "replay"]
    chain_ok: bool
    chain_detail: str
    bars: PromotionBars
    counts: Mapping[str, int]
    results: tuple[PairResult, ...] = ()

    @property
    def n_tested(self) -> int:
        return sum(r.p is not None for r in self.results)

    @property
    def eligible(self) -> tuple[PairResult, ...]:
        return tuple(r for r in self.results if r.eligible)


@dataclass
class _Counts:
    rows: int = 0
    replay_excluded: int = 0
    forward_excluded: int = 0
    other_table: int = 0
    watch: int = 0
    late: int = 0
    no_prices: int = 0
    immature: int = 0
    duplicate_window: int = 0
    scored: int = 0
    extra: dict[str, int] = field(default_factory=dict)


def _daily(close: pd.Series) -> pd.Series:
    """A close series indexed by calendar date, oldest first, one value per date."""
    s = close.dropna()
    idx = pd.DatetimeIndex(pd.to_datetime(s.index, utc=True))
    out = pd.Series(s.to_numpy(dtype=float), index=[d.date() for d in idx])
    return out[~out.index.duplicated(keep="last")].sort_index()


def _utc_date(stamp: str) -> date | None:
    us = stamp_to_us(stamp)
    if us is None:
        return None
    return datetime.fromtimestamp(us / 1e6, tz=UTC).date()


def _forward(series: pd.Series, horizon: int, now: date) -> pd.Series:
    """Forward returns from each date, kept only where the closing bar exists and is dated <= ``now``."""
    fwd = forward_return(series, horizon)
    ends = list(series.index[horizon:]) + [None] * min(horizon, len(series))
    return fwd[[e is not None and e <= now for e in ends]].dropna()


def observations(rows: Iterable[Mapping[str, Any]], closes: Mapping[str, pd.Series], *, now: datetime,
                 source: Literal["forward", "replay"] = "forward",
                 table: str = DIRECTION_TABLE_VERSION) -> tuple[list[Observation], _Counts]:
    """Score ledger payloads (``ThesisBook.signals(include_replay=True)``) against daily closes known by ``now``.

    Only rows stamped with the direction table ``table`` are scored. A table change can flip what a thesis said about
    a theme, so rows from two tables would pool opposite calls under one (thesis, action) pair.
    """
    counts = _Counts()
    today = now.astimezone(UTC).date()
    daily = {sym: _daily(s) for sym, s in closes.items()}
    fwd_cache: dict[tuple[str, int], pd.Series] = {}
    seen: set[tuple[str, str, int, str, date]] = set()
    out: list[Observation] = []
    for row in rows:
        counts.rows += 1
        replay = bool(row.get("replay"))
        if replay != (source == "replay"):
            if replay:
                counts.replay_excluded += 1
            else:
                counts.forward_excluded += 1
            continue
        if str(row.get("direction_table") or "") != table:
            counts.other_table += 1
            continue
        action = str(row.get("action") or "")
        if action not in FAVOURABLE:
            counts.watch += 1
            continue
        symbol, thesis = str(row.get("symbol") or ""), str(row.get("thesis") or "")
        horizon = int(row.get("horizon_days") or 0)
        signal_day = _utc_date(str(row.get("as_of") or ""))
        series = daily.get(symbol)
        if signal_day is None or horizon < 1 or series is None or series.empty:
            counts.no_prices += 1
            continue
        later = series.index[[d > signal_day for d in series.index]]
        if len(later) == 0:
            counts.immature += 1
            continue
        start = later[0]
        recorded = _utc_date(str(row.get("recorded_at") or ""))
        if source == "forward" and (recorded is None or recorded >= start):
            counts.late += 1      # not provably on the record before its window opened
            continue
        if (symbol, horizon) not in fwd_cache:
            fwd_cache[(symbol, horizon)] = _forward(series, horizon, today)
        fwd = fwd_cache[(symbol, horizon)]
        if start not in fwd.index:
            counts.immature += 1
            continue
        key = (thesis, action, horizon, symbol, start)
        if key in seen:
            counts.duplicate_window += 1
            continue
        seen.add(key)
        r = float(fwd[start])
        out.append(Observation(thesis=thesis, action=action, symbol=symbol, horizon_days=horizon, start=start,
                               forward_return=r, signed_return=FAVOURABLE[action] * r,
                               signal_id=str(row.get("signal_id") or "")))
        counts.scored += 1
    return out, counts


def rotation_p(obs: Sequence[Observation], closes: Mapping[str, pd.Series], *, now: datetime, n_perm: int,
               seed: int) -> float | None:
    """One-sided p of the mean signed return against the date-rotation null; None when the axis is too short."""
    if not obs:
        return None
    horizon = obs[0].horizon_days
    today = now.astimezone(UTC).date()
    fwd = {s: _forward(_daily(closes[s]), horizon, today) for s in {o.symbol for o in obs}}
    axis = sorted({d for f in fwd.values() for d in f.index})
    n = len(axis)
    if n <= 2 * horizon:
        return None
    pos = {d: i for i, d in enumerate(axis)}
    sign = np.array([FAVOURABLE[o.action] for o in obs])
    at = np.array([pos[o.start] for o in obs])
    lookup = {s: f.to_dict() for s, f in fwd.items()}
    observed = float(np.mean([o.signed_return for o in obs]))
    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(n_perm):
        k = int(rng.integers(horizon, n - horizon + 1))
        vals = [lookup[o.symbol].get(axis[(i + k) % n]) for o, i in zip(obs, at, strict=True)]
        got = np.array([np.nan if v is None else v for v in vals], dtype=float) * sign
        if np.isfinite(got).any() and float(np.nanmean(got)) >= observed:
            exceed += 1
    return (1 + exceed) / (n_perm + 1)


def bh_qvalues(p: Sequence[float]) -> list[float]:
    """Benjamini-Hochberg adjusted p-values (step-up, monotone), in the input's order."""
    m = len(p)
    if m == 0:
        return []
    order = np.argsort(p)
    ranked = np.asarray(p, dtype=float)[order] * m / np.arange(1, m + 1)
    q_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(q_sorted, 1.0)
    return [float(x) for x in out]


def _later_half_mean(obs: Sequence[Observation]) -> float | None:
    dates = sorted({o.start for o in obs})
    if len(dates) < 2:
        return None
    cut = dates[len(dates) // 2]
    later = [o.signed_return for o in obs if o.start >= cut]
    return float(np.mean(later)) if later else None


def judge(obs: Sequence[Observation], closes: Mapping[str, pd.Series], *, now: datetime,
          bars: PromotionBars = DEFAULT_BARS, source: Literal["forward", "replay"] = "forward"
          ) -> list[PairResult]:
    """Test every (thesis, action, horizon) pair, correct by BH over those tested, and apply the bars."""
    groups: dict[tuple[str, str, int], list[Observation]] = defaultdict(list)
    for o in obs:
        groups[(o.thesis, o.action, o.horizon_days)].append(o)
    pending: list[tuple[tuple[str, str, int], list[Observation], float | None, str]] = []
    for key in sorted(groups):
        g = groups[key]
        n_dates = len({o.start for o in g})
        if n_dates < bars.min_dates:
            pending.append((key, g, None, f"too few dates: {n_dates} < {bars.min_dates}"))
            continue
        p = rotation_p(g, closes, now=now, n_perm=bars.n_perm, seed=bars.seed)
        pending.append((key, g, p, "" if p is not None else "date axis too short for the rotation null"))
    tested = [p for _, _, p, _ in pending if p is not None]
    qs = iter(bh_qvalues(tested))
    out: list[PairResult] = []
    for (thesis, action, horizon), g, p, why in pending:
        q = next(qs) if p is not None else None
        signed = [o.signed_return for o in g]
        mean = float(np.mean(signed))
        hit = float(np.mean([s > 0 for s in signed]))
        n_dates = len({o.start for o in g})
        later = _later_half_mean(g)
        eligible = False
        if q is not None:
            entry = action == "entry"
            need_q = bars.entry_fdr if entry else bars.fdr
            need_dates = bars.entry_min_dates if entry else bars.min_dates
            fails = []
            if source == "replay":
                fails.append("replay rows are never evidence")
            if q > need_q:
                fails.append(f"q {q:.3f} > {need_q:.2f}")
            if mean <= 0:
                fails.append("mean signed return is not favourable")
            if n_dates < need_dates:
                fails.append(f"{n_dates} dates < {need_dates}")
            if entry and bars.entry_later_half and not (later is not None and later > 0):
                fails.append("later half is not favourable")
            eligible = not fails
            why = "eligible: awaits the user's approval" if eligible else "; ".join(fails)
        out.append(PairResult(thesis=thesis, action=action, horizon_days=horizon, n_obs=len(g), n_dates=n_dates,
                              mean_signed=mean, hit_rate=hit, later_half_mean=later, p=p, q=q, eligible=eligible,
                              why=why))
    return out


def evaluate(rows: Iterable[Mapping[str, Any]], closes: Mapping[str, pd.Series], *, now: datetime,
             chain: tuple[bool, str], bars: PromotionBars = DEFAULT_BARS,
             source: Literal["forward", "replay"] = "forward", table: str = DIRECTION_TABLE_VERSION) -> GateReport:
    """The gate. ``rows`` are ``ThesisBook.signals(before=now, include_replay=True)``; ``chain`` is its ``verify()``."""
    ok, detail = chain
    if not ok:
        return GateReport(as_of=now.isoformat(), source=source, chain_ok=False, chain_detail=detail, bars=bars,
                          counts={"rows": 0})
    obs, counts = observations(rows, closes, now=now, source=source, table=table)
    results = judge(obs, closes, now=now, bars=bars, source=source)
    tally = {k: v for k, v in vars(counts).items() if k != "extra"}
    return GateReport(as_of=now.isoformat(), source=source, chain_ok=True, chain_detail=detail, bars=bars,
                      counts=tally, results=tuple(results))


def evaluate_book(book: Any, closes: Mapping[str, pd.Series], *, now: datetime | None = None,
                  bars: PromotionBars = DEFAULT_BARS) -> GateReport:
    """:func:`evaluate` over a :class:`~trading_live_claude.intel.thesis_signal.ThesisBook`, forward rows only."""
    at = now or datetime.now(UTC)
    return evaluate(book.signals(before=at, include_replay=True), closes, now=at, chain=book.verify(), bars=bars)


def evaluate_replay(book: Any, closes: Mapping[str, pd.Series], *, now: datetime | None = None,
                    bars: PromotionBars = DEFAULT_BARS) -> GateReport:
    """Replay rows scored the same way, for information. Nothing in this report is ever eligible."""
    at = now or datetime.now(UTC)
    return evaluate(book.signals(before=at, include_replay=True), closes, now=at, chain=book.verify(), bars=bars,
                    source="replay")


def report_markdown(rep: GateReport) -> str:
    """The report a human reads before approving anything."""
    b = rep.bars
    lines = [f"# Thesis promotion gate — {rep.source} rows, as of {rep.as_of}", ""]
    if not rep.chain_ok:
        lines += [f"**The thesis ledger stream failed verification ({rep.chain_detail}). Nothing was judged.**"]
        return "\n".join(lines) + "\n"
    lines += [
        f"Bars: tested from {b.min_dates} dates; confirm / veto / exit eligible at BH q <= {b.fdr:.2f}; "
        f"entry at q <= {b.entry_fdr:.2f}, {b.entry_min_dates} dates"
        + (", and a favourable later half" if b.entry_later_half else "") + f". Rotation null, {b.n_perm} draws.",
        "",
        "Rows: " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in rep.counts.items()) + ".",
        f"**{rep.n_tested} pairs tested** (the BH family); {len(rep.results) - rep.n_tested} not tested. "
        f"**{len(rep.eligible)} eligible.** Eligible is not promoted: promotion is the user's approval.",
        "",
    ]
    if rep.source == "replay":
        lines += ["Replay rows were produced for past moments. They are shown for information and are never evidence.",
                  ""]
    if rep.results:
        lines += ["| Thesis | Action | h | Obs | Dates | Mean signed | Hit | Later half | p | q | Verdict |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rep.results:
            later = "—" if r.later_half_mean is None else f"{r.later_half_mean:+.4f}"
            lines.append(f"| {r.thesis} | {r.action} | {r.horizon_days} | {r.n_obs} | {r.n_dates} | "
                         f"{r.mean_signed:+.4f} | {r.hit_rate:.2f} | {later} | {_num(r.p)} | {_num(r.q)} | {r.why} |")
    return "\n".join(lines) + "\n"


def _num(x: float | None) -> str:
    return "—" if x is None else f"{x:.3f}"
