#!/usr/bin/env python3
"""Run the GenMachine realms and print a scorecard.

  python runner.py                          all realms, mock backend
  python runner.py --realm 3 --realm 5      selected realms
  python runner.py --backend device --sample-pct 10
  python runner.py --collect                count cases per realm and kind, run nothing
  python runner.py --manifest               write data/manifest.csv: audio and images to capture for device runs

Reports land in reports/summary.json and reports/summary.html.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

REALMS = {
    1: ("Voice & Audio", "realms/realm1_voice"),
    2: ("Vision & Perception", "realms/realm2_vision"),
    3: ("Data & Sensors", "realms/realm3_sensors"),
    4: ("Language & Logic", "realms/realm4_language"),
    5: ("Control & Integration", "realms/realm5_control"),
}
COLUMNS = ("passed", "failed", "error", "skipped", "xfailed", "xpassed")


class Scorecard:
    """pytest plugin: remembers each test's realm, app and kind, and its outcome."""

    def __init__(self):
        self.meta: dict[str, dict] = {}
        self.outcome: dict[str, str] = {}
        self.detail: dict[str, str] = {}

    def pytest_collection_finish(self, session):
        for item in session.items:
            realm = next((int(m.name[5:]) for m in item.iter_markers()
                          if m.name.startswith("realm") and m.name[5:].isdigit()), 0)
            case = item.callspec.params.get("case") if hasattr(item, "callspec") else None
            self.meta[item.nodeid] = {"realm": realm, "app": getattr(case, "app", "-"),
                                      "kind": getattr(case, "kind", item.name)}

    def pytest_runtest_logreport(self, report):
        if report.when == "call" or (report.when == "setup" and not report.passed):
            if hasattr(report, "wasxfail"):
                result = "xfailed" if report.skipped else "xpassed"
            elif report.failed:
                result = "failed" if report.when == "call" else "error"
            elif report.skipped:
                result = "skipped"
            else:
                result = "passed"
            self.outcome[report.nodeid] = result
            if result in ("failed", "error"):
                self.detail[report.nodeid] = _message(report)
            elif result in ("skipped", "xfailed"):
                self.detail[report.nodeid] = _reason(report)
        elif report.when == "teardown" and report.failed:
            self.outcome[report.nodeid] = "error"
            self.detail[report.nodeid] = _message(report)


def _message(report) -> str:
    lines = [ln[1:].strip() for ln in report.longreprtext.splitlines() if ln.startswith("E ")]
    text = " ".join(lines) or (report.longreprtext.strip().splitlines() or [""])[-1]
    return text[:400]


def _reason(report) -> str:
    if hasattr(report, "wasxfail"):
        return str(report.wasxfail)
    longrepr = report.longrepr
    reason = str(longrepr[2]) if isinstance(longrepr, tuple) and len(longrepr) == 3 else str(longrepr)
    return reason[len("Skipped: "):] if reason.startswith("Skipped: ") else reason


def summarize(card: Scorecard, backend: str, elapsed_s: float) -> dict:
    realms, kinds = defaultdict(Counter), defaultdict(Counter)
    skip_reasons = Counter()
    for nid, meta in card.meta.items():
        result = card.outcome.get(nid, "not_run")
        realms[meta["realm"]][result] += 1
        kinds[(meta["realm"], meta["app"], meta["kind"])][result] += 1
        if result == "skipped":
            reason = card.detail.get(nid, "")
            if reason.startswith("corpus file missing"):
                reason = "corpus file missing (python runner.py --manifest lists what to capture)"
            skip_reasons[reason] += 1

    def row(counter: Counter) -> dict:
        graded = counter["passed"] + counter["failed"] + counter["error"]
        out = {c: counter[c] for c in COLUMNS}
        out["total"] = sum(counter.values())
        out["pass_rate"] = round(counter["passed"] / graded, 4) if graded else None
        return out

    return {
        "backend": backend,
        "elapsed_s": round(elapsed_s, 1),
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "realms": [{"realm": r, "name": REALMS[r][0], **row(realms[r])} for r in sorted(realms) if r in REALMS],
        "total": row(sum(realms.values(), Counter())),
        "kinds": [{"realm": r, "app": a, "kind": k, **row(c)} for (r, a, k), c in sorted(kinds.items())],
        "skip_reasons": skip_reasons.most_common(10),
        "failures": [{"test": nid, "message": card.detail.get(nid, "")}
                     for nid, res in card.outcome.items() if res in ("failed", "error")][:500],
    }


def _rate(value) -> str:
    return "-" if value is None else f"{value * 100:.1f}%"


def print_table(summary: dict) -> None:
    head = f"{'Realm':<27}{'Cases':>7}{'Pass':>7}{'Fail':>7}{'Error':>7}{'Skip':>7}{'XFail':>7}{'Pass rate':>11}"
    print("\n" + head + "\n" + "-" * len(head))
    for r in summary["realms"] + [{"realm": "", "name": "Total", **summary["total"]}]:
        label = f"{r['realm']}  {r['name']}" if r["realm"] else r["name"]
        print(f"{label:<27}{r['total']:>7}{r['passed']:>7}{r['failed']:>7}{r['error']:>7}{r['skipped']:>7}"
              f"{r['xfailed']:>7}{_rate(r['pass_rate']):>11}")
    print("\nPass rate = passed / (passed + failed + error). Skipped and best-effort (xfail) cases are not graded.")
    if summary["skip_reasons"]:
        print("\nSkip reasons:")
        for reason, n in summary["skip_reasons"]:
            print(f"  {n:>5}  {reason}")


def write_html(path: Path, summary: dict) -> None:
    def tr(cells, tag="td"):
        return "<tr>" + "".join(f"<{tag}>{html.escape(str(c))}</{tag}>" for c in cells) + "</tr>"

    realm_rows = "".join(tr([f"{r['realm']} · {r['name']}", r["total"], r["passed"], r["failed"], r["error"],
                             r["skipped"], r["xfailed"], _rate(r["pass_rate"])]) for r in summary["realms"])
    t = summary["total"]
    realm_rows += tr(["Total", t["total"], t["passed"], t["failed"], t["error"], t["skipped"], t["xfailed"],
                      _rate(t["pass_rate"])])
    kind_rows = "".join(tr([k["realm"], k["app"], k["kind"], k["total"], k["passed"], k["failed"], k["skipped"],
                            k["xfailed"], _rate(k["pass_rate"])]) for k in summary["kinds"])
    fail_rows = "".join(tr([f["test"], f["message"]]) for f in summary["failures"]) or tr(["None", ""])
    cols = ["Realm", "Cases", "Pass", "Fail", "Error", "Skip", "XFail", "Pass rate"]
    kcols = ["Realm", "App", "Kind", "Cases", "Pass", "Fail", "Skip", "XFail", "Pass rate"]
    path.write_text(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>GenMachine Test Report</title>
<style>
:root {{ --bg:#f6f7f9; --fg:#1a1e27; --muted:#5d6577; --line:#dde1e8; --head:#eceff4; color-scheme: light; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#12151b; --fg:#e4e7ee; --muted:#98a0b3; --line:#2a2f3b;
  --head:#1b1f28; color-scheme: dark; }} }}
body {{ margin:0; background:var(--bg); color:var(--fg); font:14px/1.5 system-ui, sans-serif;
  padding:24px max(16px, 4vw); }}
h1 {{ font-size:22px; margin:0 0 4px; }} h2 {{ font-size:15px; margin:28px 0 8px; }}
p {{ color:var(--muted); margin:0; }}
.scroll {{ overflow-x:auto; }}
table {{ border-collapse:collapse; width:100%; font-variant-numeric:tabular-nums; }}
th, td {{ text-align:left; padding:6px 10px; border-bottom:1px solid var(--line); vertical-align:top; }}
th {{ background:var(--head); font-weight:600; }}
</style></head><body>
<h1>GenMachine Ren 13-i4 · test report</h1>
<p>Backend: {html.escape(summary['backend'])} · {summary['generated']} · {summary['elapsed_s']} s ·
pass rate counts graded tests only (skipped and best-effort cases excluded)</p>
<h2>Realms</h2><div class="scroll"><table>{tr(cols, 'th')}{realm_rows}</table></div>
<h2>By app and test kind</h2><div class="scroll"><table>{tr(kcols, 'th')}{kind_rows}</table></div>
<h2>Failures</h2><div class="scroll"><table>{tr(['Test', 'Message'], 'th')}{fail_rows}</table></div>
</body></html>
""", encoding="utf-8")


def write_manifest(path: Path) -> int:
    from genmachine.cases import vision, voice

    items = voice.corpus_items() + vision.corpus_items()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["file", "what_to_capture"])
        writer.writerows(items)
    return len(items)


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except AttributeError:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--realm", type=int, action="append", choices=sorted(REALMS), help="repeatable; default all")
    ap.add_argument("--backend", choices=("mock", "device"), default="mock")
    ap.add_argument("--sample-pct", type=float, default=100.0)
    ap.add_argument("--collect", action="store_true", help="count cases, run nothing")
    ap.add_argument("--manifest", action="store_true", help="write data/manifest.csv and exit")
    ap.add_argument("pytest_args", nargs="*", help="extra pytest arguments, after --")
    args = ap.parse_args()

    if args.manifest:
        n = write_manifest(ROOT / "data" / "manifest.csv")
        print(f"Wrote data/manifest.csv ({n} corpus files to capture for device runs)")
        return 0

    paths = [str(ROOT / REALMS[r][1]) for r in sorted(set(args.realm or REALMS))]
    base = ["-c", str(ROOT / "pytest.ini"), "--rootdir", str(ROOT), "-p", "no:cacheprovider",
            f"--backend={args.backend}", f"--sample-pct={args.sample_pct}"]
    card = Scorecard()

    if args.collect:
        rc = pytest.main([*paths, *base, "--collect-only", "-p", "no:terminal", *args.pytest_args], plugins=[card])
        counts = Counter((m["realm"], m["kind"]) for m in card.meta.values())
        for realm in sorted({r for r, _ in counts}):
            print(f"{realm}  {REALMS[realm][0]:<24}{sum(n for (r, _), n in counts.items() if r == realm):>6}")
            for (r, kind), n in sorted(counts.items()):
                if r == realm:
                    print(f"     {kind:<23}{n:>6}")
        print(f"Total{sum(counts.values()):>30}")
        return int(rc)

    start = time.perf_counter()
    rc = pytest.main([*paths, *base, "-q", "--tb=no", *args.pytest_args], plugins=[card])
    summary = summarize(card, args.backend, time.perf_counter() - start)
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    (reports / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    write_html(reports / "summary.html", summary)
    print_table(summary)
    print("\nReports: reports/summary.json, reports/summary.html")
    return int(rc)


if __name__ == "__main__":
    sys.exit(main())
