"""Signed API tokens: gm1.<scope>.<expiry>.<signature> (HMAC-SHA256, truncated to 128 bits)."""
from __future__ import annotations

import hashlib
import hmac
import time

SCOPES = ("viewer", "operator", "admin")
TEST_SECRET = "genmachine-test-secret"   # well known: only for local test runs


class Tokens:
    def __init__(self, secret: str):
        if not secret:
            raise ValueError("the token secret must not be empty")
        self._key = secret.encode()

    def _sign(self, payload: str) -> str:
        return hmac.new(self._key, payload.encode(), hashlib.sha256).hexdigest()[:32]

    def issue(self, scope: str, ttl_s: int = 3600, now: float | None = None) -> str:
        if scope not in SCOPES:
            raise ValueError(f"unknown scope {scope!r}; use one of {', '.join(SCOPES)}")
        payload = f"{scope}.{int((time.time() if now is None else now) + ttl_s)}"
        return f"gm1.{payload}.{self._sign(payload)}"

    def verify(self, token: str | None, now: float | None = None) -> dict | None:
        """Claims for a valid token; None when it is missing, malformed, forged or expired."""
        if not token:
            return None
        parts = token.split(".")
        if len(parts) != 4 or parts[0] != "gm1":
            return None
        _, scope, exp, sig = parts
        if scope not in SCOPES or not exp.isdigit():
            return None
        if not hmac.compare_digest(sig, self._sign(f"{scope}.{exp}")):
            return None
        if int(exp) < (time.time() if now is None else now):
            return None
        return {"scope": scope, "exp": int(exp)}
