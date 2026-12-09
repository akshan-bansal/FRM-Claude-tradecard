"""Command line: `serve` runs the agent, `token` mints a token, `bridge` reads the TradeCard queue."""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from portos_agent import __version__
from portos_agent.bridge import BridgeError, ShimClient
from portos_agent.card_check import CardReading, ReadingError, check_card
from portos_agent.server import Agent, LogBuffer, make_server
from portos_agent.state import DeviceState
from portos_agent.system import Actuator
from portos_agent.tokens import SCOPES, TEST_SECRET, Tokens

SECRET_ENV = "GENM_TOKEN_SECRET"
SHIM_URL_ENV, SHIM_TOKEN_ENV, SHIM_TOKEN_FILE_ENV = "PORTOS_SHIM_URL", "PORTOS_SHIM_TOKEN", "PORTOS_SHIM_TOKEN_FILE"


def _secret(use_test_secret: bool) -> str:
    secret = os.environ.get(SECRET_ENV)
    if secret:
        return secret
    if use_test_secret:
        print(f"warning: using the public test secret. Anyone who has read this code can mint tokens. "
              f"Set {SECRET_ENV} on a real device.", file=sys.stderr)
        return TEST_SECRET
    sys.exit(f"Set {SECRET_ENV} to the token signing secret, or pass --test-secret for a local test run.")


def _add_shim_args(parser: argparse.ArgumentParser, required: bool) -> None:
    parser.add_argument("--shim-url", default=os.environ.get(SHIM_URL_ENV), required=required and
                        not os.environ.get(SHIM_URL_ENV),
                        help=f"the TradeCard shim, e.g. http://127.0.0.1:8787 (https off this machine) [{SHIM_URL_ENV}]")
    parser.add_argument("--shim-token-file", default=os.environ.get(SHIM_TOKEN_FILE_ENV),
                        help=f"file holding the shim's bridge token; or set {SHIM_TOKEN_ENV} [{SHIM_TOKEN_FILE_ENV}]")


def _shim_client(args) -> ShimClient | None:
    """The bridge client, or None when no shim URL is given. Raises BridgeError on a half or unsafe one."""
    if not args.shim_url:
        return None
    token = os.environ.get(SHIM_TOKEN_ENV)
    if args.shim_token_file:
        if token:
            raise BridgeError(f"give the bridge token in {SHIM_TOKEN_ENV} or --shim-token-file, not both")
        try:
            token = Path(args.shim_token_file).read_text(encoding="utf-8").strip()
        except OSError as err:
            raise BridgeError(f"cannot read the bridge token file: {err}") from None
    if not token:
        raise BridgeError(f"--shim-url needs the shim's bridge token, in {SHIM_TOKEN_ENV} or --shim-token-file. "
                          "Use the bridge token, not the shim's full token: it opens the queue view and nothing else")
    return ShimClient(args.shim_url, token)


def _bridge(args) -> int:
    try:
        shim = _shim_client(args)
        if shim is None:
            raise BridgeError(f"give the shim's URL with --shim-url or {SHIM_URL_ENV}")
        if args.bridge_cmd == "prompts":
            print(json.dumps(shim.prompts().to_dict(), indent=2))
            return 0
        reading = CardReading.from_dict({k: getattr(args, k) for k in
                                         ("broker", "action", "symbol", "shares", "entry", "notional",
                                          "fingerprint", "account") if getattr(args, k) is not None})
        result = check_card(reading, shim.pending())
    except (BridgeError, ReadingError) as err:
        print(f"bridge: {err}", file=sys.stderr)
        return 2
    print(json.dumps(result.to_dict(), indent=2))
    return 0 if result.ok else 1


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
    _add_shim_args(serve, required=False)

    token = sub.add_parser("token", help="print a signed API token")
    token.add_argument("--scope", choices=SCOPES, required=True)
    token.add_argument("--ttl", type=int, default=3600, help="lifetime in seconds (default 3600)")
    token.add_argument("--test-secret", action="store_true")

    bridge = sub.add_parser("bridge", help="read the TradeCard queue through the shim's read-only bridge")
    bridge_sub = bridge.add_subparsers(dest="bridge_cmd", required=True)
    prompts = bridge_sub.add_parser("prompts", help="print the pending prompts as the card shows them")
    _add_shim_args(prompts, required=True)
    check = bridge_sub.add_parser("check", help="compare what the card's screen shows with the queue; "
                                                "exit 0 on a match, 1 on none, 2 if the shim cannot be read")
    _add_shim_args(check, required=True)
    for name in ("broker", "action", "symbol", "shares", "entry", "notional"):
        check.add_argument(f"--{name}", required=True, help=f"the {name} on the card's screen")
    check.add_argument("--fingerprint", help="the fingerprint, if you have it from the desk panel")
    check.add_argument("--account", help="the account, if known")

    args = ap.parse_args(argv)

    if args.cmd == "bridge":
        return _bridge(args)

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
    try:
        shim_client = _shim_client(args)
    except BridgeError as err:
        sys.exit(f"TradeCard bridge: {err}")
    agent = Agent(state, tokens, Actuator(args.actuate, commands), args.ollama_url, buffer, shim=shim_client)
    server = make_server(agent, args.host, args.port)
    host, port = server.server_address[:2]
    mode = "ON: external commands will run" if args.actuate else "off: external commands are simulated"
    shim = f"TradeCard bridge {agent.shim.base_url}" if agent.shim else "no TradeCard bridge"
    print(f"Port.os agent {__version__} on http://{host}:{port} · state in {state.dir} · actuation {mode} · {shim}",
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
