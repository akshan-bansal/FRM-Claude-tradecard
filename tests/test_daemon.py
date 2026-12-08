from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest

from trading_live_claude.daemon import AutonomousDaemon, _proc_state


def test_status_with_no_pidfile(tmp_path: Path) -> None:
    d = AutonomousDaemon(tmp_path / "state", tmp_path / "logs")
    st = d.status()
    assert not st.running
    assert st.pid is None
    assert not st.stale


def test_status_with_stale_pidfile(tmp_path: Path) -> None:
    state = tmp_path / "daemon-state-a"
    state.mkdir(parents=True, exist_ok=True)
    (state / "autonomous.pid").write_text("99999999", encoding="utf-8")
    d = AutonomousDaemon(state, tmp_path / "logs-a")
    st = d.status()
    assert not st.running
    assert st.stale


def test_status_running_for_own_pid(tmp_path: Path) -> None:
    state = tmp_path / "daemon-state-b"
    state.mkdir(parents=True, exist_ok=True)
    (state / "autonomous.pid").write_text(str(os.getpid()), encoding="utf-8")
    d = AutonomousDaemon(state, tmp_path / "logs-b")
    st = d.status()
    assert st.running
    assert st.pid == os.getpid()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX-only signal semantics test")
def test_start_and_stop_short_lived(tmp_path: Path) -> None:
    d = AutonomousDaemon(tmp_path / "state", tmp_path / "logs")
    pid = d.start([sys.executable, "-c", "import time;time.sleep(30)"])
    assert pid > 0
    assert d.status().running
    assert d.stop(timeout_seconds=5)
    assert not d.status().running


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX-only zombie semantics")
def test_start_refuses_a_daemon_that_dies_at_once(tmp_path: Path) -> None:
    # An exited child is a zombie until reaped, and a zombie answers kill(pid, 0): the old check
    # reported a daemon that crashed on startup as started.
    d = AutonomousDaemon(tmp_path / "state", tmp_path / "logs")
    with pytest.raises(RuntimeError, match="failed to start"):
        d.start([sys.executable, "-c", "raise SystemExit(3)"])
    assert not d.pidfile.exists()
    assert not d.status().running


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX-only zombie semantics")
def test_status_after_the_daemon_exits_on_its_own(tmp_path: Path) -> None:
    d = AutonomousDaemon(tmp_path / "state", tmp_path / "logs")
    pid = d.start([sys.executable, "-c", "import time;time.sleep(1)"])
    deadline = time.time() + 10
    while d.status().running and time.time() < deadline:
        time.sleep(0.1)
    st = d.status()
    assert not st.running and st.stale and st.pid == pid
    assert d.stop() is False                     # nothing to stop; the stale pidfile goes
    assert not d.pidfile.exists()


def test_proc_state_reads_the_state_letter(tmp_path: Path) -> None:
    # A zombie that is not our child cannot be reaped here; /proc's state letter is what says so.
    (tmp_path / "41").mkdir()
    (tmp_path / "41" / "stat").write_text("41 (python3) Z 1 41 41 0 -1 4227084", encoding="utf-8")
    (tmp_path / "42").mkdir()
    (tmp_path / "42" / "stat").write_text("42 (odd) name) S 1 42 42 0 -1", encoding="utf-8")
    assert _proc_state(41, tmp_path) == "Z"
    assert _proc_state(42, tmp_path) == "S"      # a ")" inside the command name does not shift fields
    assert _proc_state(43, tmp_path) is None     # no /proc entry (macOS, or the pid is gone)
