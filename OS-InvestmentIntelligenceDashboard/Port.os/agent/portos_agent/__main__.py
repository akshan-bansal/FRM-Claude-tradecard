"""Command line: `python -m portos_agent serve` runs the agent, `python -m portos_agent token` mints a token."""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from portos_agent import __version__
from portos_agent.server import Agent, LogBuffer, make_server
from portos_agent.state import DeviceState
from portos_agent.system import Actuator
from portos_agent.tokens import SCOPES, TEST_SECRET, Tokens

SECRET_ENV = "GENM_TOKEN_SECRET"


def _secret(use_test_secret: bool) -> str:
    secret = os.environ.get(SECRET_ENV)
    if secret:
        return secret
    if use_test_secret:
        print(f"warning: using the public test secret. Anyone who has read this code can mint tokens. "
              f"Set {SECRET_ENV} on a real device.", file=sys.stderr)
        return TEST_SECRET
    sys.exit(f"Set {SECRET_ENV} to the token signing secret, or pass --test-secret for a local test run.")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="portos-agent", description="Port.os device agent for the GenMachine Ren 13-i4")
    ap.add_argument("--version", action="version", version=f"portos-agent {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    serve = sub.add_parser("serve", help="run the agent")
    serve.add_argument("--host", default="127.0.0.1", help="bind address (default 127.0.0.1; 0.0.0.0 for the LAN)")
    serve.add_argument("--port", type=int, default=8700)
    serve.add_argument("--state-dir", default=os.environ.get("PORTOS_STATE_DIR", "state"),
                       help="where settings and the app registry are kept")
    serve.add_argument("--commands", help="JSON file mapping actions to argv lists (see commands.example.json)")
    serve.add_argument("--actuate", action="store_true",
                       help="run external commands (reboot, installs, process driver). Off: they are simulated")
    serve.add_argument("--ollama-url", default=os.environ.get("GENM_OLLAMA_URL", "http://127.0.0.1:11434"))
    serve.add_argument("--test-secret", action="store_true", help="use the public test secret (local test runs only)")
    serve.add_argument("--quiet", action="store_true", help="log warnings and errors only")

    token = sub.add_parser("token", help="print a signed API token")
    token.add_argument("--scope", choices=SCOPES, required=True)
    token.add_argument("--ttl", type=int, default=3600, help="lifetime in seconds (default 3600)")
    token.add_argument("--test-secret", action="store_true")

    args = ap.parse_args(argv)

    if args.cmd == "token":
        print(Tokens(_secret(args.test_secret)).issue(args.scope, args.ttl))
        return 0

    if args.actuate and args.test_secret:
        sys.exit("Refusing --actuate with the public test secret: anyone could reboot or drive the machine.")
    tokens = Tokens(_secret(args.test_secret))

    buffer = LogBuffer()
    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("portos_agent").addHandler(buffer)

    commands = json.loads(Path(args.commands).read_text(encoding="utf-8")) if args.commands else None
    state = DeviceState(Path(args.state_dir))
    agent = Agent(state, tokens, Actuator(args.actuate, commands), args.ollama_url, buffer)
    server = make_server(agent, args.host, args.port)
    host, port = server.server_address[:2]
    mode = "ON: external commands will run" if args.actuate else "off: external commands are simulated"
    print(f"Port.os agent {__version__} on http://{host}:{port} · state in {state.dir} · actuation {mode}",
          file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
