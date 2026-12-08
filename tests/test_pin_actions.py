"""scripts/pin_actions.py rewrites action tags to commits. Offline: the resolver is a fake."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pin_actions", ROOT / "scripts" / "pin_actions.py")
assert spec and spec.loader
pin_actions = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pin_actions)

A = "a" * 40
B = "b" * 40

WORKFLOW = """\
# pin-actions: the actions below are on tags.
# second marker-adjacent comment stays
name: t
jobs:
  j:
    steps:
      - uses: actions/checkout@v4
      - uses: actions/checkout@v4
      - name: py
        uses: actions/setup-python@v5   # set up
        with:
          python-version: "3.13.18"
      - uses: github/codeql-action/init@v3
      - uses: ./local-action
      - uses: docker://alpine:3.20
"""


def fake(table: dict[tuple[str, str], str]):
    calls: list[tuple[str, str]] = []

    def resolve(repo: str, ref: str) -> str:
        calls.append((repo, ref))
        return table[(repo, ref)]

    return resolve, calls


def test_pins_every_tag_once_and_keeps_the_tag_as_a_comment() -> None:
    resolve, calls = fake({
        ("actions/checkout", "v4"): A,
        ("actions/setup-python", "v5"): B,
        ("github/codeql-action", "v3"): A,
    })
    out = pin_actions.pin_text(WORKFLOW, resolve)
    assert out.count(f"actions/checkout@{A}  # v4") == 2
    assert f"uses: actions/setup-python@{B}  # v5 set up" in out
    assert f"uses: github/codeql-action/init@{A}  # v3" in out   # resolved against the repo, not the subpath
    assert "uses: ./local-action" in out and "uses: docker://alpine:3.20" in out
    assert calls.count(("actions/checkout", "v4")) == 1
    assert pin_actions.unpinned(out) == []
    assert "# pin-actions:" not in out                              # marker goes once the file is pinned
    assert "# second marker-adjacent comment stays" in out


def test_pinning_is_idempotent() -> None:
    resolve, _ = fake({
        ("actions/checkout", "v4"): A, ("actions/setup-python", "v5"): B, ("github/codeql-action", "v3"): A,
    })
    once = pin_actions.pin_text(WORKFLOW, resolve)
    resolve2, calls2 = fake({})
    assert pin_actions.pin_text(once, resolve2) == once
    assert calls2 == []


def test_a_resolver_answer_that_is_not_a_commit_is_refused() -> None:
    with pytest.raises(ValueError):
        pin_actions.pin_text("      - uses: actions/checkout@v4\n", lambda r, t: "refs/heads/main")


def test_marker_stays_while_anything_is_unpinned() -> None:
    text = "# pin-actions: x\n      - uses: actions/checkout@v4\n"
    assert pin_actions.unpinned(text) == [(2, "actions/checkout", "v4")]


def test_check_mode_fails_on_tags_and_passes_when_pinned(tmp_path: Path, capsys) -> None:
    wf = tmp_path / "w.yml"
    wf.write_text("      - uses: actions/checkout@v4\n")
    assert pin_actions.main(["--dir", str(tmp_path), "--check"]) == 1
    assert "actions/checkout@v4 is a tag" in capsys.readouterr().out
    wf.write_text(f"      - uses: actions/checkout@{A}  # v4\n")
    assert pin_actions.main(["--dir", str(tmp_path), "--check"]) == 0


def test_ls_remote_prefers_the_peeled_commit(monkeypatch) -> None:
    class Done:
        stdout = f"{'1' * 40}\trefs/tags/v4\n{A}\trefs/tags/v4^{{}}\n"

    monkeypatch.setattr(pin_actions.subprocess, "run", lambda *a, **k: Done())
    assert pin_actions.ls_remote("actions/checkout", "v4") == A


def test_ls_remote_refuses_a_missing_tag(monkeypatch) -> None:
    class Done:
        stdout = ""

    monkeypatch.setattr(pin_actions.subprocess, "run", lambda *a, **k: Done())
    with pytest.raises(LookupError):
        pin_actions.ls_remote("actions/checkout", "main")
