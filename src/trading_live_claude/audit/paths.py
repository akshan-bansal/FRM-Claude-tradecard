"""Where the audit ledger lives: ``state/ledger`` unless ``ledger_dir`` in ``config/trading.yaml`` says otherwise.

The user's call, 2026-12-06 (phase 8, decision 2): the ledger belongs outside ``state/``, whose convention is that
everything in it is fair game. The setting is empty until a path exists to move it to, so nothing moves by default.
A ``state_dir`` other than the configured one (a test's temporary directory) keeps its own ``ledger`` beside it.
"""
from __future__ import annotations

from pathlib import Path


def ledger_dir_for(state_dir: Path | str) -> Path:
    from ..config import get_settings
    settings = get_settings()
    configured = str(getattr(settings, "ledger_dir", "") or "").strip()
    if configured and Path(state_dir) == Path(settings.state_dir):
        return Path(configured).expanduser()
    return Path(state_dir) / "ledger"


def copy_ledger(src: Path, dest: Path) -> dict[str, object]:
    """Copy every ledger file from ``src`` to ``dest`` and re-verify each stream there. Deletes nothing.

    Refuses a ``dest`` that already holds ledger files, so a second run cannot interleave two histories. The old
    files stay where they were; removing them is the user's call (the no-removals rule).
    """
    import shutil

    from .ledger import read_stream, verify_chain
    from .projection import streams

    src, dest = Path(src), Path(dest)
    if not src.is_dir():
        raise ValueError(f"no ledger at {src}")
    if dest.resolve() == src.resolve():
        raise ValueError("the destination is the source")
    if dest.is_dir() and any(dest.glob("*.jsonl")):
        raise ValueError(f"{dest} already holds ledger files; refusing to mix histories")
    dest.mkdir(parents=True, exist_ok=True)
    copied = 0
    for path in sorted(src.glob("*.jsonl")):
        shutil.copy2(path, dest / path.name)
        copied += 1
    report: dict[str, object] = {"copied": copied, "src": str(src), "dest": str(dest), "streams": {}}
    ok_all = True
    for name, paths in sorted(streams(dest).items()):
        ok, reason = verify_chain([r for p in paths for r in read_stream(p)])
        report["streams"][name] = "ok" if ok else reason  # type: ignore[index]
        ok_all &= ok
    report["verified"] = ok_all
    return report
