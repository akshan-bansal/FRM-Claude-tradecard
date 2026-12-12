"""Execution reconciliation: pull executions back from the broker and tie each to its intent.

``place_order`` returns an acknowledgement, not an execution. Tax and audit need the broker's own
report: price, quantity, fee, currency, time and execution id. This module fetches it with the
broker's ``executions()`` and writes ``EXECUTION_REPORTED`` rows, joined to the intent through the
broker order id recorded on the ``FILLED`` / ``PARTIAL`` row.

Anything that does not tie up is written as ``RECON_BREAK``, once per finding:

* ``execution_without_intent``: the broker reports an execution no ledger order accounts for (a
  manual trade, another tool on the account, or a ledger gap);
* ``order_without_execution``: an order acknowledged more than ``grace_s`` ago with no execution;
* ``quantity_mismatch``: executions on an order that do not add up to what was placed.

Paper order ids restart at 1 every session, so paper orders are keyed by session; a live broker's
order ids are its own and key globally.
"""
from __future__ import annotations

import inspect
import json
import threading
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, NamedTuple

from ..logging_setup import get_logger
from .ledger import Ledger
from .projection import streams

log = get_logger(__name__)


@dataclass
class ReconSummary:
    fetched: int = 0
    reported: int = 0
    breaks: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None


class _Order(NamedTuple):
    """What reconciliation needs of a ``FILLED`` / ``PARTIAL`` row; the rest of the row is not kept."""
    rank: tuple[str, str]
    ts: str
    intent_id: str | None
    strategy_id: str | None
    shares: float
    symbol: Any


@dataclass
class _FileState:
    ino: int
    dev: int
    offset: int            # bytes consumed: everything before this has been applied to the index
    size_seen: int         # st_size when last read, taken before the read, so a racing append is re-read
    mtime_ns: int
    tail: bytes            # the last bytes consumed, to notice a file rewritten in place


_TAIL_BYTES = 64
_MAX_INDEXES = 16


def _as_float(value: Any) -> float:
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0


class _LedgerIndex:
    """What :func:`reconcile` needs to know about every row already in a ledger directory.

    ``reconcile`` used to re-read and re-parse every stream in the directory on every call, so an
    order's cost grew with the ledger (O(n) per order, O(n^2) per session). This keeps the same
    facts, built once and then extended by reading only the bytes appended to each file since the
    last call. The files stay the source of truth and are only ever read: nothing here writes,
    edits or deletes a row, and the hash chain is not consulted or touched.

    The index is keyed by directory, not by ``Ledger``: ``reconcile`` reads every stream in the
    directory, and other writers (another book's process, ``trading audit recon``) append to
    streams this process does not own. Each call therefore stats every day file, which grows with
    the number of files, not with the number of rows.

    It rebuilds from scratch, as a full read would have, if a file is truncated, replaced (new
    inode), touched without growing, disappears, or grows after the last ``_TAIL_BYTES`` it had
    read were changed. It does *not* re-hash old bytes: an edit to an older row that is also
    followed by an append, in the same file, goes unnoticed until the process restarts. Ledger rows
    are append-only by contract and tamper evidence is ``trading audit verify``'s job (it reads the
    files itself, and this module does not touch the chain); reconciliation only decides what is
    still to be reported.
    """

    def __init__(self, ledger_dir: Path) -> None:
        self.dir = ledger_dir
        self.lock = threading.RLock()
        self._reset()

    def _reset(self) -> None:
        self.files: dict[Path, _FileState] = {}
        self.known_execs: set[str] = set()
        self.known_breaks: set[tuple[str, str]] = set()
        self.orders: dict[tuple[str, str], _Order] = {}
        self.executed: dict[tuple[str, str], float] = {}

    # -- refresh ------------------------------------------------------------ #

    def refresh(self) -> None:
        """Bring the index up to the end of every file. The caller holds ``self.lock``."""
        if not self._scan():
            self._reset()
            if not self._scan():            # a file moved again mid-rebuild: the next call settles it
                log.warning("recon.index_unsettled", dir=str(self.dir))

    def _scan(self) -> bool:
        """Apply what is new. ``False`` means a file no longer matches what was read: rebuild."""
        listing = streams(self.dir)
        present: set[Path] = set()
        for paths in listing.values():
            first = paths[0].name
            for path in paths:
                present.add(path)
                if not self._scan_file(path, (first, path.name)):
                    return False
        return all(p in present for p in self.files)

    def _scan_file(self, path: Path, rank: tuple[str, str]) -> bool:
        try:
            st = path.stat()
        except FileNotFoundError:
            return path not in self.files                    # listed, then gone: a race
        state = self.files.get(path)
        if state is None:
            state = self.files[path] = _FileState(st.st_ino, st.st_dev, 0, -1, -1, b"")
        elif (st.st_ino, st.st_dev) != (state.ino, state.dev) or st.st_size < state.offset:
            return False                                     # replaced or truncated
        elif st.st_size == state.size_seen:
            return st.st_mtime_ns == state.mtime_ns          # touched without growing: rebuild
        start = max(0, state.offset - len(state.tail))
        try:
            with path.open("rb") as f:
                f.seek(start)
                data = f.read()
        except FileNotFoundError:
            return False
        keep = state.offset - start
        if data[:keep] != state.tail:
            return False                                     # bytes already read were rewritten
        consumed = self._ingest(data[keep:], rank, path)
        state.tail = (state.tail + data[keep:keep + consumed])[-_TAIL_BYTES:]
        state.offset += consumed
        state.size_seen = st.st_size
        state.mtime_ns = st.st_mtime_ns
        return True

    def _ingest(self, data: bytes, rank: tuple[str, str], path: Path) -> int:
        """Apply the complete lines of ``data``; return the bytes consumed.

        Same rules as ``read_stream``: a blank line is skipped, a line that does not parse is
        logged and dropped, and an unterminated final line that does not parse is a torn write and
        is left unconsumed until it is completed.
        """
        pos = consumed = 0
        n = len(data)
        while pos < n:
            nl = data.find(b"\n", pos)
            end = n if nl == -1 else nl + 1
            line = data[pos:end].decode("utf-8", errors="replace")
            pos = end
            if not line.strip():
                consumed = end
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if nl == -1:
                    break                                    # torn tail: wait for the rest
                log.error("ledger.unparseable_row", path=str(path))
                consumed = end
                continue
            consumed = end
            if isinstance(row, dict):
                self._apply(row, rank)
        return consumed

    def _apply(self, row: dict[str, Any], rank: tuple[str, str]) -> None:
        event = row.get("event")
        if event == "EXECUTION_REPORTED":
            p = row.get("payload") or {}
            self.known_execs.add(str(p.get("exec_id")))
            key = (str(p.get("_scope", "")), str(p.get("order_id")))
            self.executed[key] = self.executed.get(key, 0.0) + _as_float(p.get("quantity"))
        elif event == "RECON_BREAK":
            p = row.get("payload") or {}
            self.known_breaks.add((str(p.get("kind")), str(p.get("key"))))
        elif event in ("FILLED", "PARTIAL"):
            okey = _order_key(row)
            if okey is None:
                return
            prior = self.orders.get(okey)
            if prior is None or rank >= prior.rank:          # later rows win, as in a full read
                p = row.get("payload") or {}
                self.orders[okey] = _Order(rank, str(row.get("ts")), row.get("intent_id"),
                                           row.get("strategy_id"), _as_float(p.get("shares")),
                                           p.get("symbol"))


_INDEXES: OrderedDict[str, _LedgerIndex] = OrderedDict()
_INDEXES_LOCK = threading.Lock()


def _index_for(ledger_dir: Path) -> _LedgerIndex:
    key = str(Path(ledger_dir).resolve())
    with _INDEXES_LOCK:
        idx = _INDEXES.get(key)
        if idx is None:
            idx = _INDEXES[key] = _LedgerIndex(Path(ledger_dir))
            while len(_INDEXES) > _MAX_INDEXES:
                _INDEXES.popitem(last=False)
        else:
            _INDEXES.move_to_end(key)
        return idx


def _order_key(row: Mapping[str, Any]) -> tuple[str, str] | None:
    exe = row.get("execution") or {}
    broker = str(exe.get("broker") or (row.get("payload") or {}).get("broker") or "")
    oid = row.get("broker_order_id")
    if oid is None:
        return None
    scope = str(row.get("session_id") or "") if broker == "paper" else broker
    return scope, str(oid)


def _exec_key(e: Mapping[str, Any], broker_name: str, session_id: str | None) -> tuple[str, str]:
    scope = str(session_id or "") if broker_name == "paper" else broker_name
    return scope, str(e.get("order_id"))


def _reconcile_locked(idx: _LedgerIndex, writer: Ledger, summary: ReconSummary,
                      execs: list[dict[str, Any]], wanted: set[str] | None, broker_name: str,
                      session_id: str | None, *, grace_s: float, now: datetime) -> None:
    """The matching and writing half of :func:`reconcile`, against an up-to-date index.

    What this call itself writes is kept in small local overlays (``new_*``) rather than in the
    index: the rows land in the files and the next refresh reads them from there, once.
    """
    new_execs: set[str] = set()
    new_breaks: set[tuple[str, str]] = set()
    new_executed: dict[tuple[str, str], float] = {}

    def brk(kind: str, key: str, payload: dict[str, Any], **kw: Any) -> None:
        if (kind, key) in idx.known_breaks or (kind, key) in new_breaks:
            return
        new_breaks.add((kind, key))
        row = writer.append("RECON_BREAK", {"kind": kind, "key": key, **payload}, **kw)
        summary.breaks.append({"kind": kind, "key": key, **payload})
        if row is None:
            log.error("recon.break_not_written", kind=kind, key=key)

    for e in execs:
        if wanted is not None and str(e.get("order_id")) not in wanted:
            continue
        exec_id = str(e["exec_id"])
        if exec_id in idx.known_execs or exec_id in new_execs:
            continue
        key = _exec_key(e, broker_name, session_id)
        order = idx.orders.get(key)
        intent_id = order.intent_id if order else None
        payload = {**e, "_scope": key[0], "matched": order is not None}
        writer.append("EXECUTION_REPORTED", payload, intent_id=intent_id,
                      broker_order_id=e.get("order_id"),
                      strategy_id=order.strategy_id if order else None,
                      execution={"source": "broker execution report", "broker": broker_name})
        new_execs.add(exec_id)
        new_executed[key] = new_executed.get(key, 0.0) + float(e.get("quantity") or 0)
        summary.reported += 1
        if order is None:
            brk("execution_without_intent", exec_id,
                {"symbol": e.get("symbol"), "order_id": e.get("order_id"),
                 "quantity": e.get("quantity"), "price": e.get("price")},
                broker_order_id=e.get("order_id"))

    if wanted is None:                                   # a full pass also looks for silence
        for key, order in idx.orders.items():
            scope = key[0]
            if broker_name == "paper" and scope != str(session_id or ""):
                continue                                 # another paper session's orders
            if broker_name != "paper" and scope != broker_name:
                continue
            placed = order.shares
            age = (now - datetime.fromisoformat(order.ts)).total_seconds()
            got = idx.executed.get(key, 0.0) + new_executed.get(key, 0.0)
            if age < grace_s:
                continue
            if got == 0:
                brk("order_without_execution", f"{key[0]}:{key[1]}",
                    {"order_id": key[1], "symbol": order.symbol,
                     "placed_quantity": placed, "age_seconds": age},
                    intent_id=order.intent_id, broker_order_id=key[1])
            elif abs(got - placed) > 1e-9:
                brk("quantity_mismatch", f"{key[0]}:{key[1]}",
                    {"order_id": key[1], "placed_quantity": placed, "executed_quantity": got},
                    intent_id=order.intent_id, broker_order_id=key[1])


def _accepts_order_ids(fetch: Any) -> bool:
    try:
        return "order_ids" in inspect.signature(fetch).parameters
    except (TypeError, ValueError):
        return False


def _order_id_of(e: Any) -> str:
    return str(e.get("order_id") if isinstance(e, Mapping) else getattr(e, "order_id", None))


def reconcile(writer: Ledger, broker: Any, account: str, *, since: datetime | None = None,
              grace_s: float = 900.0, now: datetime | None = None,
              order_ids: Iterable[str] | None = None) -> ReconSummary:
    """Fetch executions and write what is new. Never raises: a failure is in ``error``.

    ``writer`` is the ledger the rows go to (a session's own stream in-process, or the shared
    ``recon`` stream from the CLI); every stream in its directory is read for what is already
    known, so a second run writes nothing twice. ``order_ids`` limits the pull to those orders
    (the Router's immediate check after a placement), and is passed on to a broker whose
    ``executions()`` takes ``order_ids`` so it need not build the rest; ``fetched`` then counts
    what the broker returned.
    """
    now = now or datetime.now(UTC)
    summary = ReconSummary()
    broker_name = str(getattr(broker, "name", ""))
    session_id = getattr(broker, "session_id", None)
    fetch = getattr(broker, "executions", None)
    if not callable(fetch):
        summary.error = f"broker {broker_name!r} cannot report executions"
        return summary
    wanted = {str(o) for o in order_ids} if order_ids is not None else None
    kwargs: dict[str, Any] = {"since": since}
    if wanted is not None and _accepts_order_ids(fetch):
        kwargs["order_ids"] = sorted(wanted)            # the broker need only report these orders
    try:
        raw = list(fetch(account, **kwargs))
        execs = [e.model_dump(mode="json") if hasattr(e, "model_dump") else dict(e)
                 for e in raw if wanted is None or _order_id_of(e) in wanted]
    except Exception as e:                              # a broker hiccup must not break a session
        summary.error = f"{type(e).__name__}: {e}"
        log.warning("recon.fetch_failed", broker=broker_name, error=summary.error)
        return summary
    summary.fetched = len(raw)

    idx = _index_for(writer.dir)
    with idx.lock:                  # one reconcile at a time per directory: no double-writes in-process
        idx.refresh()
        _reconcile_locked(idx, writer, summary, execs, wanted, broker_name, session_id,
                          grace_s=grace_s, now=now)
    return summary


def report_order(writer: Ledger | None, broker: Any, account: str, order_id: Any, *,
                 placed_at: datetime) -> ReconSummary | None:
    """The Router's immediate pull after a placement: executions for this one order, if any yet.

    A paper fill is reported at once; a live order usually has none this soon, and the periodic
    ``trading audit recon`` (or the session's own pass at shutdown) picks it up later.
    """
    if writer is None or order_id is None:
        return None
    return reconcile(writer, broker, account, since=placed_at - timedelta(minutes=5),
                     order_ids=[str(order_id)])
