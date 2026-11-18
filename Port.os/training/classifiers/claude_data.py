"""Write sector-specific training text with Claude, through the Message Batches API (half price).

  python claude_data.py plan               # list the requests and estimate the cost; sends nothing
  python claude_data.py submit --yes       # create the batch; prints its id
  python claude_data.py collect BATCH_ID   # wait for it, then write data/claude/<task>-<sector>.jsonl

Then retrain with both sources:  python train.py --extra data/claude

Credentials: `ant auth login`, or set ANTHROPIC_API_KEY. Requires `pip install anthropic`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from data import ALERT_LABELS, INTENT_LABELS  # noqa: E402
from sectors import SECTORS  # noqa: E402

MODEL = "claude-opus-5-5"
BATCH_PRICE_PER_MTOK = {"input": 2.00, "output": 10.00}   # Opus 5.5 at the 50% batch discount
ITEMS_PER_REQUEST = 40
ALERT_CHUNKS = 4          # requests per (sector, label): 160 alerts per label per sector
OUT = HERE / "data" / "claude"

ALERT_STYLES = [
    "terse SCADA/HMI alarm banners with tag names and units",
    "push notifications written by a maintenance system",
    "operator shift-log lines, abbreviated the way people actually type",
    "vendor controller messages with codes and setpoints",
]

SYSTEM = (
    "You write realistic training data for an on-device industrial assistant. Every item must read like real "
    "text from the stated sector: real equipment types, plausible tag names and numbers with correct units. "
    "Vary sentence shape, length, asset names and vocabulary across items. Never repeat an item, and never copy "
    "the example phrases verbatim."
)

ALERT_DEFINITIONS = (
    "URGENT: immediate danger to people, the environment, product safety or major equipment; someone must act now "
    "(trips, leaks, fires, gas, people in danger zones, safety-system failures).\n"
    "WARNING: a degrading or abnormal condition that needs attention within the shift but is not yet dangerous "
    "(rising trends, approaching limits, overdue maintenance, low consumables).\n"
    "INFO: routine status with nothing to act on (completions, starts, tests passed, reports sent)."
)

INTENT_DEFINITIONS = {
    "system.status": "asks how the GenMachine or the system overall is doing",
    "network.status": "asks about network, Wi-Fi, Ethernet or connectivity",
    "sensor.read": "asks for the current value of a measurement on a named asset",
    "alert.list": "asks which alarms or warnings are active",
    "process.pause": "asks to pause or hold a machine or line (not an emergency)",
    "process.resume": "asks to resume a paused machine or line",
    "process.estop": "asks for an emergency stop or emergency shutdown",
    "app.open:ocr_scanner": "asks to scan or read a label, nameplate, barcode or serial number",
    "app.open:object_detection": "asks to use the camera to find or count objects",
    "app.open:security_monitor": "asks about intrusions, restricted zones or security events",
    "app.open:anomaly_detect": "asks whether anything is behaving abnormally or unusually",
    "app.open:machine_diagnostics": "asks what is wrong with a machine or to diagnose a fault",
    "app.open:data_dashboard": "asks to chart, plot or show the trend of data",
    "unknown": "shop-floor chatter, near-miss phrases and remarks that ask the assistant for nothing",
}

SCHEMA = {
    "type": "object",
    "properties": {"items": {"type": "array", "items": {"type": "string"}}},
    "required": ["items"],
    "additionalProperties": False,
}


def _context(sector: dict) -> str:
    metrics = ", ".join(f"{m} ({u})" if u else m for m, u, *_ in sector["metrics"])
    return (f"Sector: {sector['name']}\nTypical assets: {', '.join(sector['assets'])}\nAreas: {', '.join(sector['areas'])}\n"
            f"Measurements: {metrics}\nExample alarms: {'; '.join(sector['urgent'][:3] + sector['warning'][:3])}")


def requests() -> list[tuple[str, dict]]:
    """(custom_id, params) for every request in the batch."""
    out = []
    for key, sector in SECTORS.items():
        for label in ALERT_LABELS:
            for chunk in range(ALERT_CHUNKS):
                prompt = (f"{_context(sector)}\n\nLabel definitions:\n{ALERT_DEFINITIONS}\n\n"
                          f"Write {ITEMS_PER_REQUEST} distinct {label} alerts for this sector, styled as "
                          f"{ALERT_STYLES[chunk % len(ALERT_STYLES)]}. Each must clearly deserve the {label} label "
                          "under the definitions. Invent new asset names in the sector's style for half of them.")
                out.append((f"alerts|{key}|{label}|{chunk}", _params(prompt)))
        for label in INTENT_LABELS:
            prompt = (f"{_context(sector)}\n\nWrite {ITEMS_PER_REQUEST} distinct things an operator in this sector "
                      f"might say out loud to a voice assistant where the request {INTENT_DEFINITIONS[label]}. "
                      "Write them as a speech-to-text transcript: lowercase, no punctuation, some with filler words "
                      "or clipped grammar. Mention this sector's assets and measurements where natural.")
            out.append((f"intents|{key}|{label}|0", _params(prompt)))
    return out


def _params(prompt: str) -> dict:
    return {
        "model": MODEL,
        "max_tokens": 16000,
        "system": SYSTEM,
        "messages": [{"role": "user", "content": prompt}],
        "output_config": {"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
    }


def plan() -> None:
    reqs = requests()
    in_tokens = sum(len(p["system"]) + len(p["messages"][0]["content"]) for _, p in reqs) / 3.5
    out_low, out_high = len(reqs) * 1300, len(reqs) * 5000          # items only .. items plus thinking
    cost = lambda o: (in_tokens * BATCH_PRICE_PER_MTOK["input"] + o * BATCH_PRICE_PER_MTOK["output"]) / 1e6  # noqa: E731
    alerts = sum(r[0].startswith("alerts") for r in reqs)
    print(f"{len(reqs)} requests to {MODEL} through the Batch API ({alerts} alert, {len(reqs) - alerts} intent), "
          f"{ITEMS_PER_REQUEST} items each = about {len(reqs) * ITEMS_PER_REQUEST:,} examples across "
          f"{len(SECTORS)} sectors.")
    print(f"Estimated cost: ${cost(out_low):.0f} to ${cost(out_high):.0f} "
          f"(about {in_tokens / 1e3:.0f}K input tokens; {out_low / 1e3:.0f}K to {out_high / 1e3:.0f}K output "
          f"tokens, depending on how much the model thinks).")
    print("Nothing was sent. To run it: python claude_data.py submit --yes")


def _client():
    """Client from the environment. Keys not scoped to a workspace also need ANTHROPIC_WORKSPACE_ID."""
    try:
        import anthropic
    except ImportError:
        sys.exit("Install the SDK first: pip install anthropic")
    workspace = os.environ.get("ANTHROPIC_WORKSPACE_ID")
    headers = {"anthropic-workspace-id": workspace} if workspace else None
    return anthropic, anthropic.Anthropic(default_headers=headers)


def submit() -> None:
    anthropic, client = _client()
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    reqs = [Request(custom_id=cid, params=MessageCreateParamsNonStreaming(**params)) for cid, params in requests()]
    try:
        batch = client.messages.batches.create(requests=reqs)
    except anthropic.AuthenticationError:
        sys.exit("No valid Anthropic credentials. Run `ant auth login`, or set ANTHROPIC_API_KEY.")
    except anthropic.RateLimitError as err:
        sys.exit(f"Rate limited; try again shortly: {err}")
    except anthropic.APIStatusError as err:
        if "workspace" in str(err.message).lower():
            sys.exit("This key is not scoped to a workspace. Set ANTHROPIC_WORKSPACE_ID to the workspace's ID "
                     "(wrkspc_..., in the Console under Settings > Workspaces), or use a workspace-scoped key.")
        sys.exit(f"The API rejected the batch ({err.status_code}): {err.message}")
    except anthropic.APIConnectionError as err:
        sys.exit(f"Could not reach the API: {err}")
    print(f"Batch {batch.id} created with {len(reqs)} requests. Collect it with:\n"
          f"  python claude_data.py collect {batch.id}")


def collect(batch_id: str) -> None:
    _, client = _client()
    while True:
        batch = client.messages.batches.retrieve(batch_id)
        if batch.processing_status == "ended":
            break
        print(f"{batch.processing_status}: {batch.request_counts.processing} still processing")
        time.sleep(60)

    rows: dict[tuple[str, str], list[dict]] = {}
    problems: dict[str, int] = {}
    for result in client.messages.batches.results(batch_id):
        task, sector, label, _ = result.custom_id.split("|")
        if result.result.type != "succeeded":
            problems[result.result.type] = problems.get(result.result.type, 0) + 1
            continue
        msg = result.result.message
        if msg.stop_reason != "end_turn":           # refusal or max_tokens: skip, don't guess
            problems[msg.stop_reason] = problems.get(msg.stop_reason, 0) + 1
            continue
        text = next((b.text for b in msg.content if b.type == "text"), "")
        try:
            items = json.loads(text)["items"]
        except (json.JSONDecodeError, KeyError, TypeError):
            problems["unparseable"] = problems.get("unparseable", 0) + 1
            continue
        bucket = rows.setdefault((task, sector), [])
        seen = {r["text"] for r in bucket}
        for item in items:
            item = " ".join(str(item).split())
            if item and item not in seen:
                seen.add(item)
                bucket.append({"text": item, "label": label, "sector": sector})

    OUT.mkdir(parents=True, exist_ok=True)
    for (task, sector), items in sorted(rows.items()):
        path = OUT / f"{task}-{sector}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items), encoding="utf-8")
    total = sum(len(v) for v in rows.values())
    print(f"Wrote {total:,} examples to {OUT.relative_to(HERE)}; skipped: {problems or 'none'}")
    print("Retrain with: python train.py --extra data/claude")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    s = sub.add_parser("submit")
    s.add_argument("--yes", action="store_true", help="confirm you accept the cost shown by `plan`")
    c = sub.add_parser("collect")
    c.add_argument("batch_id")
    args = ap.parse_args()
    if args.cmd == "plan":
        plan()
    elif args.cmd == "submit":
        if not args.yes:
            plan()
            sys.exit("\nRe-run with --yes to create the batch.")
        submit()
    else:
        collect(args.batch_id)


if __name__ == "__main__":
    main()
