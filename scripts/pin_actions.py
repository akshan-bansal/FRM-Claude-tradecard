"""Pin every GitHub Action in .github/workflows to the commit its tag names.

    python scripts/pin_actions.py            # rewrite uses: owner/repo@v4 -> owner/repo@<40-hex sha> # v4
    python scripts/pin_actions.py --dry-run  # print what would change, write nothing
    python scripts/pin_actions.py --check    # offline: exit 1 if any action is still on a tag

A tag can be moved; a commit can't. Resolving needs github.com (``git ls-remote``), so run it on a
machine that reaches it and commit the result. Annotated tags resolve to the commit they point at, not
the tag object. Branch refs are refused: pinning a branch's head today pins nothing you chose.

When every action in a file is pinned, the script drops that file's ``# pin-actions:`` marker line.
Dependabot's ``github-actions`` ecosystem keeps SHA pins current, comment included, if you enable it.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

USES = re.compile(r"^(?P<lead>\s*(?:-\s+)?uses:\s*)(?P<action>[\w.-]+/[\w.-]+(?:/[\w./-]+)?)@(?P<ref>[^\s#]+)(?P<tail>.*)$")
SHA = re.compile(r"^[0-9a-f]{40}$")
MARKER = "# pin-actions:"

Resolver = Callable[[str, str], str]


def repo_of(action: str) -> str:
    """``github/codeql-action/init`` lives in ``github/codeql-action``."""
    owner, name = action.split("/")[:2]
    return f"{owner}/{name}"


def ls_remote(repo: str, ref: str) -> str:
    """The commit a tag names, peeled through an annotated tag."""
    out = subprocess.run(
        ["git", "ls-remote", f"https://github.com/{repo}", f"refs/tags/{ref}", f"refs/tags/{ref}^{{}}"],
        check=True, capture_output=True, text=True, timeout=60,
    ).stdout
    rows: dict[str, str] = {}
    for line in out.splitlines():
        commit, _, name = line.partition("\t")
        rows[name] = commit
    found = rows.get(f"refs/tags/{ref}^{{}}") or rows.get(f"refs/tags/{ref}")
    if not found:
        raise LookupError(f"{repo}@{ref}: no such tag (branches are not pinned)")
    return found


def unpinned(text: str) -> list[tuple[int, str, str]]:
    """``(line number, action, ref)`` for every remote action not on a commit SHA."""
    found = []
    for n, line in enumerate(text.splitlines(), 1):
        m = USES.match(line)
        if m and not SHA.match(m["ref"]):
            found.append((n, m["action"], m["ref"]))
    return found


def pin_text(text: str, resolve: Resolver) -> str:
    """The workflow with every tag replaced by its commit, the tag kept as a trailing comment."""
    cache: dict[tuple[str, str], str] = {}
    out = []
    for line in text.splitlines(keepends=True):
        body = line.rstrip("\n")
        m = USES.match(body)
        if m and not SHA.match(m["ref"]):
            key = (repo_of(m["action"]), m["ref"])
            if key not in cache:
                sha = resolve(*key)
                if not SHA.match(sha):
                    raise ValueError(f"{key[0]}@{key[1]} resolved to {sha!r}, not a commit SHA")
                cache[key] = sha
            tail = m["tail"].strip()
            note = f"  # {m['ref']}" + (f" {tail.lstrip('#').strip()}" if tail.startswith("#") else "")
            line = f"{m['lead']}{m['action']}@{cache[key]}{note}" + line[len(body):]
        out.append(line)
    pinned = "".join(out)
    if not unpinned(pinned):
        pinned = "".join(ln for ln in pinned.splitlines(keepends=True) if not ln.lstrip().startswith(MARKER))
    return pinned


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dir", default=".github/workflows", type=Path)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="exit 1 if any action is on a tag; no network")
    mode.add_argument("--dry-run", action="store_true", help="resolve and print, write nothing")
    args = ap.parse_args(argv)
    files = sorted([*args.dir.glob("*.yml"), *args.dir.glob("*.yaml")])
    left = 0
    for f in files:
        text = f.read_text()
        todo = unpinned(text)
        if args.check:
            for n, action, ref in todo:
                print(f"{f}:{n}: {action}@{ref} is a tag, not a commit")
            left += len(todo)
            continue
        if not todo:
            continue
        new = pin_text(text, ls_remote)
        if args.dry_run:
            print(f"{f}: would pin {', '.join(f'{a}@{r}' for _, a, r in todo)}")
            sys.stdout.write("".join(ln for ln in new.splitlines(keepends=True) if "uses:" in ln))
        else:
            f.write_text(new)
            print(f"{f}: pinned {len(todo)}")
    if args.check and left:
        print(f"{left} action(s) on tags: run python scripts/pin_actions.py where github.com is reachable")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
