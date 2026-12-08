"""Signed API tokens: gm1.<scope>.<expiry>.<signature>.

The device's test build must use the same GENM_TOKEN_SECRET.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import time

SECRET = os.environ.get("GENM_TOKEN_SECRET", "genmachine-test-secret")
SCOPES = ("viewer", "operator", "admin")


def _sign(payload: str, secret: str) -> str:
    return hmac.new(secret.encode(), payload.encode(), hashlib.sha256).hexdigest()[:32]


def make_token(scope: str, ttl_s: int = 3600, now: float | None = None, secret: str | None = None) -> str:
    now = time.time() if now is None else now
    payload = f"{scope}.{int(now + ttl_s)}"
    return f"gm1.{payload}.{_sign(payload, secret or SECRET)}"


def verify_token(token: str | None, now: float | None = None, secret: str | None = None) -> dict | None:
    """Return the token's claims, or None when it is missing, malformed, forged or expired."""
    if not token:
        return None
    parts = token.split(".")
    if len(parts) != 4 or parts[0] != "gm1":
        return None
    _, scope, exp, sig = parts
    if scope not in SCOPES or not exp.isdigit():
        return None
    if not hmac.compare_digest(sig, _sign(f"{scope}.{exp}", secret or SECRET)):
        return None
    if int(exp) < (time.time() if now is None else now):
        return None
    return {"scope": scope, "exp": int(exp)}
