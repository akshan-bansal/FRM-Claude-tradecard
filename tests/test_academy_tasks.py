"""The academy's answer keys, checked by running them.

``webhud/src/academy/tasks.json`` is graded in the browser against fixed keys, so a wrong key would teach the
wrong thing. Code tasks are executed here; order tasks are tried in every permutation, so no second correct
order can be marked wrong.
"""
from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from itertools import permutations
from pathlib import Path
from typing import Any

import pytest

TASKS_FILE = Path(__file__).resolve().parents[1] / "webhud" / "src" / "academy" / "tasks.json"
pytestmark = pytest.mark.skipif(not TASKS_FILE.is_file(), reason="webhud/ is not in this checkout")

DATA: dict[str, Any] = json.loads(TASKS_FILE.read_text(encoding="utf-8")) if TASKS_FILE.is_file() else {}
TASKS: list[dict[str, Any]] = DATA.get("tasks", [])
RUNNABLE_CHOICES = [t for t in TASKS if t["type"] == "choice" and "code" in t]
ORDERS = [t for t in TASKS if t["type"] == "order"]
FILLS = [t for t in TASKS if t["type"] == "fill"]


def _run(source: str) -> str | None:
    out = io.StringIO()
    try:
        code = compile(source, "<task>", "exec")
        with redirect_stdout(out):
            exec(code, {"__name__": "task"})  # our own task content, never a learner's
    except Exception:
        return None
    return out.getvalue().strip()


def _ids(tasks: list[dict[str, Any]]) -> list[str]:
    return [t["id"] for t in tasks]


def test_tasks_are_whole_and_every_track_has_them() -> None:
    tracks = [t["id"] for t in DATA["tracks"]]
    assert len(set(tracks)) == len(tracks)
    assert len(set(_ids(TASKS))) == len(TASKS)
    assert {t["track"] for t in TASKS} == set(tracks)
    for t in TASKS:
        assert t["type"] in ("choice", "order", "fill"), t["id"]
        assert all(t.get(k) for k in ("title", "prompt", "hint", "explain")), t["id"]


@pytest.mark.parametrize("task", RUNNABLE_CHOICES, ids=_ids(RUNNABLE_CHOICES))
def test_choice_key_is_what_the_code_prints(task: dict[str, Any]) -> None:
    assert len(set(task["options"])) == len(task["options"])
    assert _run(task["code"]) == task["options"][task["answer"]]


@pytest.mark.parametrize("task", FILLS, ids=_ids(FILLS))
def test_every_accepted_fill_prints_the_expected_output(task: dict[str, Any]) -> None:
    assert task["code"].count("____") == 1
    for answer in task["answers"]:
        assert _run(task["code"].replace("____", answer)) == task["expect"], answer


@pytest.mark.parametrize("task", ORDERS, ids=_ids(ORDERS))
def test_order_accepts_exactly_the_orders_that_work(task: dict[str, Any]) -> None:
    lines = task["lines"]
    canonical = list(range(len(lines)))
    assert sorted(task["start"]) == canonical
    head = task.get("given", "")

    def source(order: tuple[int, ...] | list[int]) -> str:
        return "\n".join([head, *(lines[i] for i in order)])

    working = {order for order in permutations(canonical) if _run(source(order)) == task["expect"]}
    accepted = {tuple(order) for order in [canonical, *task.get("alsoAccept", [])]}
    assert working == accepted
    assert tuple(task["start"]) not in accepted, "the task must not start already solved"
