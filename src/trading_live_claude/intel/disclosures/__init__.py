"""Influential-buyer alerts (INFLUENTIAL_BUYER_ALERTS_SCOPE.md), phase 0: US Form 4 and fund look-through.

Alerts only. Nothing in this package imports ``execution`` or touches an order, a size or a gate.
"""
from __future__ import annotations

from .models import Disclosure
from .policy import AlertDecision, PolicyConfig, Scope, evaluate
from .runner import ScanResult, scan_once

__all__ = ["AlertDecision", "Disclosure", "PolicyConfig", "ScanResult", "Scope", "evaluate", "scan_once"]
