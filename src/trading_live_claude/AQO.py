"""AQO, the autonomous trading loop: its pidfile-managed daemon runner and its promotion rule.

Cross-platform start/stop/status. On Windows we use ``subprocess.Popen`` with
``DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP`` so the spawned process survives
the launcher exiting. On POSIX we use ``os.setsid`` via ``start_new_session``.

Promotion: AQO starts on paper. A live AQO session refuses to start until AQO has run
:data:`PAPER_DAYS_BEFORE_LIVE` days on paper (``AUTONOMOUS_ACCOUNT=paper``, or ``practice`` on IB's
paper login) with the settings the live session would run, read from the ``autonomous`` ledger
stream (:func:`paper_record`).
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .audit.ledger import read_stream, verify_chain

PIDFILE_NAME = "autonomous.pid"
STDOUT_LOG = "autonomous.out.log"
STDERR_LOG = "autonomous.err.log"

# Time on paper before AQO may trade real money. A constant, not a trading.yaml knob, so that editing
# the per-machine config cannot shorten it. A paper rehearsal counts, and so does IB practice: a run
# whose SESSION_PLAN records the practice login check_money_ready verified (a DU account). Only runs
# with the settings fingerprint the live plan has count: a change to them starts the count again.
PAPER_DAYS_BEFORE_LIVE = 14
LEDGER_STREAM = "autonomous"


@dataclass(frozen=True)
class PaperRecord:
    """How long AQO has run on paper with one set of settings, from the ``autonomous`` ledger stream."""

    fingerprint: str
    seconds: float = 0.0            # the union of the runs: overlapping runs count once
    runs: int = 0
    first: datetime | None = None
    last: datetime | None = None
    chain_ok: bool = True
    chain_reason: str = "ok"

    @property
    def days(self) -> float:
        return self.seconds / 86_400.0

    @property
    def enough(self) -> bool:
        return self.chain_ok and self.seconds >= PAPER_DAYS_BEFORE_LIVE * 86_400.0

    def refusal(self, venue: str) -> str:
        """Why a live AQO session may not start yet, and what to do about it."""
        if not self.chain_ok:
            return (f"AQO's paper record cannot be read: the {LEDGER_STREAM} ledger stream fails verification "
                    f"({self.chain_reason}). Live AQO stays off; the ledger is never repaired, see `trading audit`.")
        how = "--account paper or --account practice" if venue == "ib" else "--account paper"
        return (f"AQO must run {PAPER_DAYS_BEFORE_LIVE} days on paper before it trades live. It has run "
                f"{self.days:.1f} days on paper with these settings (fingerprint {self.fingerprint}, {self.runs} "
                f"run{'s' if self.runs != 1 else ''}). Run `trading autonomous start {how} --venue {venue}` "
                "until it has; a change to the settings starts the count again.")


@dataclass(frozen=True)
class DaemonStatus:
    running: bool
    pid: int | None
    pidfile: Path
    stale: bool


class AutonomousDaemon:
    def __init__(self, state_dir: Path, log_dir: Path) -> None:
        self.state_dir = state_dir
        self.log_dir = log_dir
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

    @property
    def pidfile(self) -> Path:
        return self.state_dir / PIDFILE_NAME

    @property
    def stdout_log(self) -> Path:
        return self.log_dir / STDOUT_LOG

    @property
    def stderr_log(self) -> Path:
        return self.log_dir / STDERR_LOG

    def status(self) -> DaemonStatus:
        if not self.pidfile.exists():
            return DaemonStatus(running=False, pid=None, pidfile=self.pidfile, stale=False)
        try:
            pid = int(self.pidfile.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            return DaemonStatus(running=False, pid=None, pidfile=self.pidfile, stale=True)
        if not _pid_alive(pid):
            return DaemonStatus(running=False, pid=pid, pidfile=self.pidfile, stale=True)
        return DaemonStatus(running=True, pid=pid, pidfile=self.pidfile, stale=False)

    def start(self, argv: list[str], extra_env: dict[str, str] | None = None) -> int:
        st = self.status()
        if st.running:
            raise RuntimeError(f"Daemon already running (pid={st.pid}). Stop it before starting a new one.")
        if st.stale:
            self.pidfile.unlink(missing_ok=True)

        env = os.environ.copy()
        if extra_env:
            env.update(extra_env)
        stdout = self.stdout_log.open("ab")
        stderr = self.stderr_log.open("ab")
        windows = sys.platform == "win32"
        DETACHED = 0x00000008
        CREATE_NEW = 0x00000200
        try:
            proc = subprocess.Popen(
                argv,
                stdout=stdout,
                stderr=stderr,
                stdin=subprocess.DEVNULL,
                env=env,
                cwd=str(Path.cwd()),
                close_fds=True,
                creationflags=DETACHED | CREATE_NEW if windows else 0,   # must be 0 off Windows
                start_new_session=not windows,                             # setsid on POSIX
            )
        finally:
            # The child holds its own descriptors; the launcher's copies would only leak.
            stdout.close()
            stderr.close()
        self.pidfile.write_text(str(proc.pid), encoding="utf-8")
        # Give the process a moment to crash early so status() reports correctly.
        time.sleep(0.5)
        if proc.poll() is not None:
            self.pidfile.unlink(missing_ok=True)
            raise RuntimeError(
                f"Daemon failed to start. Check {self.stderr_log}."
            )
        return proc.pid

    def stop(self, timeout_seconds: float = 10.0) -> bool:
        st = self.status()
        if not st.running or st.pid is None:
            if st.stale:
                self.pidfile.unlink(missing_ok=True)
            return False
        try:
            if sys.platform == "win32":
                # Send CTRL_BREAK to the process group, then terminate as fallback.
                subprocess.run(["taskkill", "/PID", str(st.pid), "/T", "/F"], check=False)
            else:
                os.kill(st.pid, signal.SIGTERM)
        except OSError:
            pass
        # Wait for it to actually die.
        deadline = time.time() + timeout_seconds
        while time.time() < deadline:
            if not _pid_alive(st.pid):
                self.pidfile.unlink(missing_ok=True)
                return True
            time.sleep(0.2)
        return False


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        try:
            out = subprocess.run(
                ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                check=False,
                capture_output=True,
                text=True,
                timeout=5,
            )
            return str(pid) in out.stdout
        except (subprocess.SubprocessError, OSError):
            return False
    # A process that has exited but not been reaped (a zombie) still answers kill(pid, 0), so that
    # signal alone calls a stopped daemon running. Reap it when it is our own child, which is the
    # case when this process started it (stop() then waits on it); otherwise ask /proc.
    try:
        reaped, _ = os.waitpid(pid, os.WNOHANG)
        if reaped == pid:
            return False
    except ChildProcessError:
        pass                                    # not our child: its parent (or init) reaps it
    except OSError:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return _proc_state(pid) not in ("Z", "X")


def _proc_state(pid: int, proc_root: Path = Path("/proc")) -> str | None:
    """The one-letter state Linux reports for ``pid`` ("R", "S", "Z", ...), or None without /proc."""
    try:
        stat = (proc_root / str(pid) / "stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    # The command name sits in parentheses and may itself contain ") ", so split on the last one.
    fields = stat.rpartition(")")[2].split()
    return fields[0] if fields else None


@dataclass
class _Run:
    start: datetime
    end: datetime
    counts: bool = False        # paper (a rehearsal or IB practice) with the fingerprint asked about


def paper_record(ledger_dir: Path, fingerprint: str) -> PaperRecord:
    """The time AQO has run on paper with the settings ``fingerprint`` names.

    A run is bracketed in the ledger: it starts at its ``SESSION_STARTED`` row and ends at its last
    row, ``SESSION_STOPPED`` when it stopped cleanly. A run that died hard is credited only up to its
    last row. A run counts when its ``SESSION_PLAN`` has this fingerprint and is either a rehearsal
    (``money`` false) or records the IB practice login it verified. A stream that fails verification
    counts nothing.
    """
    rows = [r for p in sorted(Path(ledger_dir).glob(f"*.{LEDGER_STREAM}.jsonl")) for r in read_stream(p)]
    ok, reason = verify_chain(rows)
    if not ok:
        return PaperRecord(fingerprint, chain_ok=False, chain_reason=reason)

    spans: list[tuple[datetime, datetime]] = []
    open_runs: dict[str, _Run] = {}

    def close(run: _Run | None) -> None:
        if run is not None and run.counts:
            spans.append((run.start, run.end))

    for row in rows:
        sid = row.get("session_id")
        if not sid or row.get("mode") != "autonomous":
            continue                                    # runs from before money AQO runs had an id
        try:
            ts = datetime.fromisoformat(str(row["ts"]))
        except (KeyError, ValueError):
            continue
        event = row.get("event")
        if event == "SESSION_STARTED":
            close(open_runs.pop(sid, None))             # a resumed session id is a new run
            open_runs[sid] = _Run(start=ts, end=ts)
            continue
        run = open_runs.get(sid)
        if run is None:
            continue
        run.end = max(run.end, ts)
        if event == "SESSION_PLAN":
            payload = row.get("payload") or {}
            plan = payload.get("plan") or {}
            paper = plan.get("money") is False or payload.get("account_environment") == "practice"
            run.counts = payload.get("fingerprint") == fingerprint and paper
        elif event == "SESSION_STOPPED":
            close(open_runs.pop(sid))
    for run in open_runs.values():
        close(run)

    seconds, cursor = 0.0, None
    for start, end in sorted(spans):
        if cursor is not None and start < cursor:
            start = cursor                              # overlap with a run already counted
        if end > start:
            seconds += (end - start).total_seconds()
        cursor = end if cursor is None else max(cursor, end)
    return PaperRecord(fingerprint, seconds=seconds, runs=len(spans),
                       first=min((s for s, _ in spans), default=None),
                       last=max((e for _, e in spans), default=None))
