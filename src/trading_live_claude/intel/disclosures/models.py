"""The record a public disclosure becomes, and the one rule about time that governs it.

``filed_at`` is when the filing became knowable. ``transaction_date`` is when the trade happened, which
nobody could know that day. Everything that orders, windows or joins disclosures uses ``filed_at``; the
transaction date is shown to the reader as context and never used to place an event in time.
"""
from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator

Side = Literal["buy", "sell", "holding_change"]
FilerType = Literal["official", "insider", "industry_player", "corporation"]
Regime = Literal["us_form4", "us_house_ptr", "us_13dg", "us_13f"]
FilerClass = Literal["asset_manager", "bank", "unclassified"]


class Disclosure(BaseModel):
    """One purchase or sale line from one public filing."""

    model_config = ConfigDict(frozen=True)

    regime: Regime
    filing_id: str           # the regulator's own identifier (an accession number for EDGAR)
    filer_id: str            # the filer's own identifier (a CIK for EDGAR)
    line_no: int             # the transaction line within the filing, stable across re-reads
    filing_url: str
    filer_type: FilerType
    filer_name: str
    filer_role: str          # as the filing states it, never inferred
    jurisdiction: str
    issuer: str
    symbol: str              # desk form, e.g. "AAPL" or "SHOP.TO"
    side: Side
    transaction_date: date
    filed_at: datetime       # when it became knowable; UTC
    ingested_at: datetime    # when this desk read it; UTC
    quantity: float | None = None
    price: float | None = None
    value: float | None = None          # quantity x price, in ``currency``
    currency: str
    value_is_range: bool = False
    value_low: float | None = None
    value_high: float | None = None
    stake_percent: float | None = None   # a stake notice states a share of the class, not a trade size
    filer_class: FilerClass | None = None  # Tier C only, read from the filing's own type code, never inferred
    amended: bool = False
    raw_ref: str = ""

    @field_validator("filed_at", "ingested_at")
    @classmethod
    def _utc(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            raise ValueError("disclosure timestamps must be timezone-aware")
        return v.astimezone(UTC)

    @property
    def key(self) -> tuple[str, str, str, int]:
        """The dedupe key: a line of a filing by a filer, however many times it is read."""
        return (self.regime, self.filing_id, self.filer_id, self.line_no)

    @property
    def event_key(self) -> tuple[str, str, str, str, date]:
        """What an amendment is matched on: the same trade, whichever filing reports it."""
        return (self.regime, self.filer_id, self.symbol, self.side, self.transaction_date)

    @property
    def lag_days(self) -> int:
        """Days between the trade and the moment it became public."""
        return (self.filed_at.date() - self.transaction_date).days

    def comparable_value(self) -> float | None:
        """The figure a value floor is compared against: exact if known, a range's lower bound if not."""
        if self.value_is_range:
            return self.value_low
        return self.value
