"""``trading analyst``: file and update research theses on the AI analyst paper desk.

Research only. Nothing here reaches the Router, a broker or a gate: it writes rows to the ledger's ``thesis``
stream and reads them back. ``--state-dir`` points at another state directory (the default is the repo's), which
is how a rehearsal stays out of the real record.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated, Any

import typer
from pydantic import BaseModel, ValidationError
from rich.console import Console
from rich.table import Table

from .analyst_desk import AnalystDesk, DeskError, ThesisFiling, ThesisUpdate

analyst_app = typer.Typer(help="The AI analyst paper desk: file research theses and log updates. Research only; places nothing.")
console = Console()
_STATE = typer.Option("--state-dir", help="Use this state directory's ledger instead of the repo's.")
_SRC = typer.Argument(help="A JSON file, or - for standard input.")


def _desk(state_dir: Path | None) -> AnalystDesk:
    return AnalystDesk(state_dir / "ledger" if state_dir is not None else None)


def _load(src: str) -> Any:
    try:
        return json.loads(sys.stdin.read() if src == "-" else Path(src).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        console.print(f"[red]Cannot read {src}:[/red] {exc}")
        raise typer.Exit(2) from exc


def _refuse(exc: ValidationError) -> typer.Exit:
    console.print("[red]The desk refused this:[/red]")
    for e in exc.errors():
        console.print(f"  {'.'.join(str(x) for x in e['loc']) or '(root)'}: {e['msg']}")
    return typer.Exit(2)


@analyst_app.command("file")
def file_thesis(src: Annotated[str, _SRC], state_dir: Annotated[Path | None, _STATE] = None) -> None:
    """File a new thesis (equity-research thesis-tracker structure) as one ledger row."""
    try:
        filing = ThesisFiling.model_validate(_load(src))
        tid, new = _desk(state_dir).file(filing)
    except ValidationError as exc:
        raise _refuse(exc) from exc
    except DeskError as exc:
        console.print(f"[red]The desk refused this:[/red] {exc}")
        raise typer.Exit(2) from exc
    console.print(f"[green]{'Filed' if new else 'Already filed'}[/green] {tid} · {filing.analyst} · {filing.position} {filing.symbol}")


@analyst_app.command("update")
def update_thesis(src: Annotated[str, _SRC], state_dir: Annotated[Path | None, _STATE] = None) -> None:
    """Log one dated data point against a filed thesis."""
    try:
        upd = ThesisUpdate.model_validate(_load(src))
        seq = _desk(state_dir).update(upd)
    except ValidationError as exc:
        raise _refuse(exc) from exc
    except DeskError as exc:
        console.print(f"[red]The desk refused this:[/red] {exc}")
        raise typer.Exit(2) from exc
    console.print(f"[green]Logged[/green] ledger row {seq} on {upd.thesis_id}: {upd.impact}, {upd.action}, conviction {upd.conviction}")


@analyst_app.command("list")
def list_theses(state_dir: Annotated[Path | None, _STATE] = None,
                as_json: Annotated[bool, typer.Option("--json", help="Print the whole derived view as JSON.")] = False) -> None:
    """The desk as a reader sees it: open theses first, then the roster and the chain check."""
    desk = _desk(state_dir)
    view = desk.view()
    ok, why = desk.verify()
    if as_json:
        console.print_json(json.dumps({**view, "chain": {"ok": ok, "detail": why}}))
        return
    if not view["theses"]:
        console.print("No analyst has filed a thesis yet. Nothing is shown in its place.")
    else:
        t = Table(title=f"Analyst desk as of {view['as_of']}")
        for c in ("Thesis", "Analyst", "Position", "Status", "Conviction", "Updated", "Flags"):
            t.add_column(c)
        for x in view["theses"]:
            t.add_row(x["thesis_id"], x["analyst"], f"{x['position']} {x['symbol']}",
                      x["status"] + (f" ({x['outcome']})" if x["outcome"] else ""), x["conviction"],
                      str(x["updated_at"])[:10], "; ".join(x["flags"]) or "-")
        console.print(t)
    console.print(f"Chain: {'intact' if ok else '[red]BROKEN[/red]'} ({why}). A broken chain is reported, never repaired.")


@analyst_app.command("schema")
def schema(what: Annotated[str, typer.Argument(help="file or update")] = "file") -> None:
    """Print the JSON Schema an analyst's filing or update must satisfy."""
    models: dict[str, type[BaseModel]] = {"file": ThesisFiling, "update": ThesisUpdate}
    model = models.get(what)
    if model is None:
        console.print("[red]Say file or update.[/red]")
        raise typer.Exit(2)
    sys.stdout.write(json.dumps(model.model_json_schema(), indent=2) + "\n")
