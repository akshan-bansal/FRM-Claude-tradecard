"""Correlation-aware, regime-scaled portfolio allocator.

Given each candidate's return history and its (cost-adjusted) score, produce target weights:

1. **Edge** — only positive-score names get risk; the risk budget is proportional to score.
2. **Risk-adjust** — divide the budget by volatility, so a given budget buys the same risk in a
   quiet name as a wild one (an inverse-vol tilt).
3. **De-crowd** — divide by a correlation-crowding factor (the row-sum of positive correlations),
   so a name that moves with many others is down-weighted; two identical names split one name's
   worth of weight rather than each getting a full slot.
4. **Cap** — per-name and per-sleeve caps, renormalized.
5. **Scale by regime** — multiply gross exposure by the 0-1 regime scalar; the remainder is cash.

Weights sum to ``gross`` (= regime scalar), not 1: the book runs de-risked when the regime says so.

``method="hrp"`` replaces steps 1-3 with Hierarchical Risk Parity (``portfolio.hrp``) over the
positive-edge names: the score still decides WHO gets risk, HRP decides HOW MUCH, from the return
covariance alone. Steps 4-5 (caps, regime, risk scalars) are identical. ``hrp_denoise`` runs the
correlation through the Marchenko-Pastur filter first. A panel HRP cannot use (one name, a flat
column, too few rows) falls back to the default weighting for that call, and the result says so in
``method``. The default, ``"score_vol"``, is the allocator as it always was.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class AllocationResult:
    weights: dict[str, float]          # name -> target weight (sum == gross_exposure)
    gross_exposure: float              # sum of weights (<= 1)
    cash: float                        # 1 - gross_exposure
    sleeve_weights: dict[str, float]
    effective_positions: float         # 1 / sum(w_normalized^2): the diversification number
    method: str = "score_vol"          # weighting actually used ("hrp" may fall back to "score_vol")

    def top(self, n: int = 10) -> list[tuple[str, float]]:
        return sorted(self.weights.items(), key=lambda kv: -kv[1])[:n]


AllocatorMethod = Literal["score_vol", "hrp"]
ALLOCATOR_METHODS: tuple[str, ...] = ("score_vol", "hrp")


class PortfolioAllocator:
    def __init__(self, max_weight: float = 0.15, max_sleeve_weight: float = 0.6,
                 min_score: float = 0.0, vol_floor: float = 0.05,
                 method: AllocatorMethod = "score_vol", hrp_denoise: bool = False) -> None:
        if method not in ALLOCATOR_METHODS:
            raise ValueError(f"unknown allocator method {method!r}; one of {ALLOCATOR_METHODS}")
        self.max_weight = max_weight
        self.max_sleeve_weight = max_sleeve_weight
        self.min_score = min_score
        self.vol_floor = vol_floor
        self.method = method
        self.hrp_denoise = hrp_denoise

    def allocate(self, returns: Mapping[str, pd.Series], scores: Mapping[str, float], *,
                 regime_scalar: float = 1.0, sleeves: Mapping[str, str] | None = None,
                 risk_scalars: Mapping[str, float] | None = None) -> AllocationResult:
        names = [n for n in returns if scores.get(n, 0.0) > self.min_score]
        if not names:
            return AllocationResult({}, 0.0, 1.0, {}, 0.0)
        sleeves = sleeves or {}

        R = pd.concat({n: returns[n] for n in names}, axis=1).dropna()
        used = "score_vol"
        w = self._hrp(R, names) if self.method == "hrp" else None
        if w is not None:
            used = "hrp"
        else:
            vol = (R.std() * np.sqrt(252.0)).clip(lower=self.vol_floor)
            corr = R.corr().fillna(0.0).clip(lower=0.0)          # positive correlation = crowding

            edge = pd.Series({n: max(scores[n] - self.min_score, 0.0) for n in names})
            rw = edge / vol                                       # risk-adjusted edge
            crowd = corr.dot(rw) / rw.replace(0.0, np.nan)        # portfolio-relative crowding, >=1-ish
            crowd = crowd.reindex(names).fillna(1.0).clip(lower=1.0)
            w = (rw / crowd)
            w = (w / w.sum()).clip(lower=0.0)

        w = self._cap_names(w)
        if sleeves:
            w = self._cap_sleeves(w, sleeves)

        gross = float(np.clip(regime_scalar, 0.0, 1.0))
        # Per-name strategy-risk scalars (e.g. models.strategy_risk.vol_risk_scalar). De-risk only:
        # each is clipped to <= 1, so a name can shrink but never grow, and the freed weight becomes
        # cash rather than being redistributed past another name's cap.
        rs = {n: float(np.clip((risk_scalars or {}).get(n, 1.0), 0.0, 1.0)) for n in names}
        weights = {n: float(w[n] * gross * rs[n]) for n in names if w[n] * rs[n] > 1e-9}
        sleeve_w: dict[str, float] = {}
        for n, wt in weights.items():
            sleeve_w[sleeves.get(n, "default")] = sleeve_w.get(sleeves.get(n, "default"), 0.0) + wt
        # Diversification number from the FINAL weight shape (identical to the pre-scaled shape when
        # no risk scalars are supplied, since a uniform factor cancels under normalization).
        wn = np.array(list(weights.values()))
        wn = wn / wn.sum() if wn.size and wn.sum() > 0 else wn
        eff = float(1.0 / np.sum(wn ** 2)) if wn.size else 0.0
        return AllocationResult(weights=weights, gross_exposure=sum(weights.values()),
                                cash=1.0 - sum(weights.values()), sleeve_weights=sleeve_w,
                                effective_positions=eff, method=used)

    def _hrp(self, R: pd.DataFrame, names: list[str]) -> pd.Series | None:
        """HRP base weights over ``names``, or None when the panel cannot support it."""
        if len(names) < 2 or len(R) <= len(names) or not bool((R.var() > 0).all()):
            return None
        from .hrp import hrp_weights
        try:
            w = hrp_weights(R[names], denoise=self.hrp_denoise).weights
        except ValueError:
            return None
        out: pd.Series = (w / w.sum()).reindex(names).fillna(0.0)
        return out

    def _cap_names(self, w: pd.Series) -> pd.Series:
        """Water-fill each weight to <= max_weight: freeze names that hit the cap, share the
        remaining budget among the rest in proportion to their base weight, and iterate. (Simply
        clipping-and-renormalizing oscillates — the excess flows back to the name just capped.)"""
        cap = self.max_weight
        base = (w / w.sum()).clip(lower=0.0)
        fixed = pd.Series(False, index=base.index)
        out = base.copy()
        for _ in range(len(base) + 2):
            out[fixed] = cap
            unfixed = ~fixed
            free_budget = 1.0 - cap * float(fixed.sum())
            pool = float(base[unfixed].sum())
            if pool <= 0 or free_budget <= 0:
                break
            out[unfixed] = free_budget * base[unfixed] / pool
            newly = unfixed & (out > cap + 1e-12)
            if not newly.any():
                break
            fixed = fixed | newly
        return out

    def _cap_sleeves(self, w: pd.Series, sleeves: Mapping[str, str]) -> pd.Series:
        """Trim any sleeve over its cap down to the cap; the freed weight becomes cash rather than
        being forced into another sleeve (which would re-inflate a name past its own cap). Scaling
        only ever reduces weights, so the per-name caps applied earlier still hold."""
        w = w.copy()
        grp = pd.Series({n: sleeves.get(n, "default") for n in w.index})
        by = w.groupby(grp).sum()
        for sl, total in by.items():
            if total > self.max_sleeve_weight + 1e-12:
                members = grp[grp == sl].index
                w[members] = w[members] * (self.max_sleeve_weight / total)
        return w
