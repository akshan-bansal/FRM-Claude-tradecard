"""Fund look-through: a fund files no insider notices of its own, so it is covered through what it holds.

A constituent qualifies for a fund if EITHER holds (INFLUENTIAL_BUYER_ALERTS_SCOPE.md section 6):

1. it is one of the fund's top ``top_n`` holdings by weight; or
2. the disclosed purchase is valued above ``min_value`` in its own currency (a range is compared on its
   lower bound; a filing with no stated value cannot qualify this way).

Weights are read from ``state/disclosures/fund_weights/<FUND>.json``. No source for fund holdings is wired
or verified yet, so the operator (or a later job) places that file. Each carries an as-of date, which the
alert shows, and weights past ``max_age_days`` are flagged, never hidden.
"""
from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, field_validator

from ...logging_setup import get_logger
from .models import Disclosure

log = get_logger(__name__)


class FundWeights(BaseModel):
    model_config = ConfigDict(frozen=True)

    fund: str
    as_of: date
    weights: dict[str, float]     # constituent symbol (desk form) -> weight as a fraction of the fund

    @field_validator("weights")
    @classmethod
    def _fractions(cls, v: dict[str, float]) -> dict[str, float]:
        out: dict[str, float] = {}
        for sym, w in v.items():
            if not 0.0 < w <= 1.0:
                raise ValueError(f"weight for {sym} must be a fraction in (0, 1], got {w}")
            out[sym.strip().upper()] = w
        return out

    def top(self, n: int) -> frozenset[str]:
        ranked = sorted(self.weights.items(), key=lambda kv: (-kv[1], kv[0]))
        return frozenset(sym for sym, _ in ranked[: max(n, 0)])

    def is_stale(self, max_age_days: int, today: date | None = None) -> bool:
        return ((today or datetime.now(UTC).date()) - self.as_of).days > max_age_days


def weights_dir(state_dir: Path | str) -> Path:
    return Path(state_dir) / "disclosures" / "fund_weights"


def load_weights(state_dir: Path | str, fund: str) -> FundWeights | None:
    """The fund's weights file, or None if there is none or it cannot be read (logged, never raised)."""
    path = weights_dir(state_dir) / f"{fund.upper()}.json"
    if not path.is_file():
        return None
    try:
        return FundWeights.model_validate(json.loads(path.read_text()))
    except (OSError, ValueError) as e:
        log.warning("disclosures.lookthrough.bad_weights", fund=fund, path=str(path), error=str(e))
        return None


def qualifies(d: Disclosure, weights: FundWeights, *, top_n: int, min_value: float) -> str | None:
    """Why this disclosure reaches the fund's holder, or None if it does not."""
    if d.symbol not in weights.weights:
        return None
    if d.symbol in weights.top(top_n):
        return "top_holding"
    value = d.comparable_value()
    if value is not None and value > min_value:
        return "large_purchase"
    return None
