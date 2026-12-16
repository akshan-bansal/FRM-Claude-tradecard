"""Local-only run guard.

Commands that can place orders or run a trading loop refuse to start unless the
operator has declared, in their own environment, that this is their local machine.
The variable is opt-in and fails closed: a cloud container, a CI runner, or any
environment that does not set ``TRADING_RUN_LOCATION=local`` cannot run them.

The guard never changes EXECUTION_MODE or any broker setting. It only refuses.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

RUN_LOCATION_ENV_VAR = "TRADING_RUN_LOCATION"
LOCAL_VALUE = "local"

# Commands that can route orders or keep a loop running. Read-only commands
# (status, backtest, signal, risk-report, doctor, ...) are not guarded.
LOCAL_ONLY_COMMANDS: frozenset[str] = frozenset(
    {
        "paper",
        "live",
        "place-order",
        "route",
        "autonomous",
        "kraken-mm",
        "xexch-arb",
        "kraken-l2",
        "qc-deploy",
    }
)


class RunLocationError(RuntimeError):
    """Raised when a guarded command is started outside a declared local machine."""


def check_run_location(command: str | None, env: Mapping[str, str] | None = None) -> None:
    """Raise ``RunLocationError`` if ``command`` is guarded and the run is not local."""
    if command not in LOCAL_ONLY_COMMANDS:
        return
    source = os.environ if env is None else env
    declared = source.get(RUN_LOCATION_ENV_VAR, "").strip().lower()
    if declared != LOCAL_VALUE:
        raise RunLocationError(
            f"`{command}` places orders or runs a loop and is local-only. "
            f"Set {RUN_LOCATION_ENV_VAR}={LOCAL_VALUE} on the machine that should run it "
            f"(currently {RUN_LOCATION_ENV_VAR}={declared or 'unset'})."
        )
