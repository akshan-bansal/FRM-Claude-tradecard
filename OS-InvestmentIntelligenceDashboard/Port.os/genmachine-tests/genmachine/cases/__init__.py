"""Deterministic case generators. Every case is reproducible from its id."""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Case:
    id: str
    realm: int
    app: str
    kind: str
    params: dict[str, Any] = field(default_factory=dict)
    expect: dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:  # keeps pytest output short
        return f"Case({self.id})"


def seed_of(*parts: object) -> int:
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:8], "big")


def rng_for(*parts: object) -> random.Random:
    return random.Random(seed_of(*parts))


def as_params(cases: list[Case]) -> list:
    import pytest

    ids = [c.id for c in cases]
    assert len(set(ids)) == len(ids), "duplicate case ids"
    return [pytest.param(c, id=c.id) for c in cases]
