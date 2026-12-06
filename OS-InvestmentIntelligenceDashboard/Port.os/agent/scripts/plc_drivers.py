"""The PLC driver interface behind plc-command, and the two built-in drivers.

A driver delivers one process command to the line controller and says whether it was accepted:

    class MyDriver(PlcDriver):
        name = "my-plc"

        def __init__(self, options: dict):
            super().__init__(options)          # options is the "plc" object from scripts.json
            self.host = options["host"]

        def send(self, command: str, timeout_s: float) -> dict:
            ...                                # write the command, then read back an acknowledgement
            return {"accepted": True, "detail": "ack from PLC", "controller_state": "paused"}

Rules for a real driver:
  * Deliver and confirm. Return accepted=True only after the controller acknowledged the command.
    The agent changes its process state only when plc-command exits 0.
  * Never retry estop silently and never queue commands for later. Raise PlcError and let the
    operator see the failure.
  * Respect timeout_s. A slow controller must fail fast, not hang the agent's request.
  * Keep the safety logic in the PLC and the hard-wired circuit. The driver is a messenger.

Put the module in /etc/portos/drivers/ and set "plc": {"driver": "my_module:MyDriver", ...}.
"""
from __future__ import annotations

import json
import time
from pathlib import Path


class PlcError(Exception):
    """The controller could not be reached or did not acknowledge."""


class NotConfiguredError(PlcError):
    """No driver has been chosen for this device."""


class PlcDriver:
    name = "base"

    def __init__(self, options: dict):
        self.options = options

    def send(self, command: str, timeout_s: float) -> dict:  # pragma: no cover - interface
        raise NotImplementedError


class NoDriver(PlcDriver):
    """Default: refuses everything, so an unconfigured device never claims a command reached a machine."""
    name = "none"

    def send(self, command: str, timeout_s: float) -> dict:
        raise NotConfiguredError("no PLC driver is configured (set plc.driver in scripts.json); "
                                 "the command was not sent")


class FileDriver(PlcDriver):
    """Bench and simulator use: append each command to a JSON-lines file and acknowledge it."""
    name = "file"

    def __init__(self, options: dict):
        super().__init__(options)
        if not options.get("path"):
            raise NotConfiguredError("the file driver needs plc.path")
        self.path = Path(options["path"])

    def send(self, command: str, timeout_s: float) -> dict:
        entry = {"t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "command": command}
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry) + "\n")
        except OSError as err:
            raise PlcError(f"cannot write {self.path}: {err}")
        return {"accepted": True, "detail": f"recorded in {self.path} (no machine moved)"}


BUILTIN = {"none": NoDriver, "file": FileDriver}

# Template for a Modbus/TCP or OPC UA driver, left as comments on purpose: register maps and
# acknowledgement handshakes differ per PLC program, and an untested driver must not ship enabled.
#
# class ModbusTcpDriver(PlcDriver):
#     name = "modbus-tcp"
#     COMMAND_CODES = {"start": 1, "stop": 2, "pause": 3, "resume": 4, "reset": 5, "estop": 6}
#
#     def send(self, command, timeout_s):
#         # 1. write COMMAND_CODES[command] to the command holding register (function 0x06)
#         # 2. poll the acknowledgement register until it echoes the code, or timeout_s passes
#         # 3. return {"accepted": True, "controller_state": <decoded state register>}
#         raise PlcError("not implemented for this site")
