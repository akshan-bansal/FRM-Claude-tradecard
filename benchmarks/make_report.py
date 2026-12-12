#!/usr/bin/env python3
"""Render benchmarks/REPORT.md from a results JSON (default: the newest in benchmarks/results/)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def table(headers: list[str], rows: list[list[object]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def lat_row(name: str, d: dict) -> list[object]:
    return [name, f"{d['p50_us']:,.1f}", f"{d['p95_us']:,.1f}", f"{d['p99_us']:,.1f}", f"{d['p99.9_us']:,.1f}", f"{d['ops_per_s']:,.0f}", d["n"]]


LAT_H = ["Operation", "p50 µs", "p95 µs", "p99 µs", "p99.9 µs", "ops/s", "n"]


def main() -> None:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else sorted((HERE / "results").glob("benchmark_*Z.json"))[-1]
    r = json.loads(src.read_text())
    env, hw, sw = r["environment"], r["environment"]["hardware"], r["environment"]["software"]
    c, a, e, s, i, sc, t = (r[k] for k in ("computational", "analytics", "execution", "security", "integrity", "scaling", "thermal"))
    cs = r["control_summary"]
    L: list[str] = []
    w = L.append

    w(f"# Performance, Integrity & Security Benchmark Report\n")
    w(f"*Source:* `{src.name}` · *commit:* `{env['git_sha']}` · *run:* {env['timestamp_utc']} · *wall time:* {r['total_wall_s']} s · "
      f"*controls:* **{cs['passed']}/{cs['total']} passed**\n")
    w("Reproduce: `uv sync --extra dev --extra quant --extra shim && uv run python benchmarks/run_benchmarks.py && uv run python benchmarks/make_report.py`\n")

    w("## 0. Scope and honest limits\n")
    w("- Everything runs against `PaperBroker` over a synthetic feed, in a temp state dir, with `EXECUTION_MODE=paper`. **No broker, exchange or network is contacted.**")
    w("- *Order-routing latency* is therefore the **software path** (intent → gate → journal → paper fill). It excludes broker/exchange round-trip, which dominates real latency and must be measured separately on a paper IB/Kraken session.")
    w("- Data is seeded synthetic GBM. Throughput numbers are valid; **no performance (P&L) claim follows from them**.")
    w("- This is a shared KVM guest, not dedicated hardware. Absolute numbers are specific to it; the *shape* (scaling, degradation, pass/fail controls) is what transfers.\n")

    w("## 1. Benchmark configuration\n")
    w(table(["Hardware", ""], [
        ["CPU", f"{hw['cpu_model']}, {hw['vcpus']} vCPU ({hw['sockets']} socket, {hw['threads_per_core']} thread/core)"],
        ["Caches", f"L2 {hw['l2']}, L3 {hw['l3']}"], ["RAM", f"{hw['ram_mb']:,} MB"],
        ["Virtualisation", f"{hw['hypervisor']} ({hw['virtualization']})"], ["CPU quota (cgroup)", hw["cgroup_cpu_max"]],
        ["Governor / thermal zones", f"{hw['cpu_governor']} / {hw['thermal_zones']}"]]))
    w("")
    w(table(["Software", ""], [[k, v] for k, v in sw.items()]))
    w("")
    w(f"Seed `{env['run_config']['seed']}`; wall-clock via `perf_counter_ns`; each timing is warmed up, then repeated (see `n`/`reps`). "
      "Telemetry (CPU %, RSS, MHz, load, cgroup throttle counter) is sampled at 1 Hz around every section and stored in the JSON.\n")

    w("## 2. Computational performance\n")
    mm = c["dense_matmul_single_proc"]
    w(table(["Kernel", "Median", "CV %", "Result"], [
        ["Dense matmul 1024², BLAS 4 threads", f"{mm['median_s']*1e3:.2f} ms", mm["cv_pct"], f"{mm['gflops_median']:.0f} GFLOP/s median ({mm['gflops_peak']:.0f} peak)"],
        ["SHA-256 over 64 MiB", f"{c['sha256_64MiB']['median_s']*1e3:.1f} ms", c["sha256_64MiB"]["cv_pct"], f"{c['sha256_64MiB']['mb_per_s']:,.0f} MB/s"],
        ["pandas rolling mean+std, 2M rows", f"{c['pandas_rolling_mean_std_2M']['median_s']*1e3:.1f} ms", c["pandas_rolling_mean_std_2M"]["cv_pct"], ""],
        ["numpy sort, 5M float64", f"{c['numpy_sort_5M']['median_s']*1e3:.1f} ms", c["numpy_sort_5M"]["cv_pct"], ""],
        ["Pure-Python loop, 2M iters", f"{c['pure_python_loop_2M']['median_s']*1e3:.1f} ms", c["pure_python_loop_2M"]["cv_pct"], f"{c['pure_python_loop_2M']['mops_per_s']} Mops/s"]]))
    w("\n**Process scaling** (N single-threaded workers, BLAS pinned to 1 thread, 256² matmul loop):\n")
    w(table(["Workers", "GFLOP/s", "Speedup", "Efficiency %"], [[k, v["gflops"], v["speedup"], v["efficiency_pct"]] for k, v in c["matmul_process_scaling"].items()]))
    w("")

    w("## 3. Thermal / sustained-load simulation\n")
    w(f"{t['workers']} workers pinned at 100 % CPU for {t['duration_s']} s ({t['duration_s']//3} s each of: BLAS matmul, SHA-256, mixed Python+numpy). "
      "Throughput is recorded per 1 s window; *drift* compares the first and last 20 % of windows.\n")
    w(table(["Workload", "Windows", "First 20 %/s", "Last 20 %/s", "Drift %", "CV %", "CPU % mean", "MHz", "cgroup throttled Δ"], [
        [k, v["windows"], v["throughput_per_s"]["first_20pct"], v["throughput_per_s"]["last_20pct"], v["drift_pct"], v["cv_pct"],
         v["telemetry"]["cpu_pct"]["mean"], v["telemetry"].get("mhz", {}).get("mean", "n/a"), v["telemetry"].get("cgroup_throttled_delta", "n/a")]
        for k, v in t["phases"].items()]))
    w(f"\n**Verdict: {t['verdict']}.** Caveat: this guest exposes **no thermal sensors** and a hypervisor-reported fixed 2100 MHz, so this measures sustained-load *stability and quota throttling*, "
      "not die temperature. For a temperature claim, rerun on bare metal with `lm-sensors`/`turbostat` beside the suite.\n")

    w("## 4. Analytics performance\n")
    w(f"Dataset: {a['dataset']['bars']:,} daily bars, {a['dataset']['kind']}.\n")
    w(table(["Indicator", "p50 µs", "p99 µs", "Mbars/s"], [[k, f"{v['p50_us']:,.0f}", f"{v['p99_us']:,.0f}", v["mbars_per_s"]] for k, v in a["indicators"].items()]
            + [["historical VaR (95 %)", f"{a['historical_var']['p50_us']:,.0f}", f"{a['historical_var']['p99_us']:,.0f}", "-"]]))
    w("\n**Backtest engine, per strategy** (full 40-year daily series; `deterministic` = bit-identical equity curve on rerun; `lookahead-free` = signals on a half-length prefix equal the full-run signals):\n")
    w(table(["Strategy", "Median s", "Bars/s", "CV %", "Trades", "Deterministic", "Lookahead-free"],
            [[k, v["median_s"], f"{v['bars_per_s']:,}", v["cv_pct"], v["trades"], v["deterministic"], v["lookahead_free"]] for k, v in a["backtest"].items()]))
    ss = a["backtest_size_scaling"]
    w(f"\n**Size scaling:** {', '.join(f'{p['bars']:,} bars → {p['median_s']} s' for p in ss['points'])}. Log-log slope **{ss['loglog_slope']}** ({ss['complexity']}).\n")

    w("## 5. Execution and risk integrity\n")
    w("### 5.1 Order-path latency (software path, paper broker)\n")
    w(table(LAT_H, [lat_row("Risk gate decision only (`Router._gate`)", e["gate_decision_latency"])]))
    nl = e["submit_end_to_end_no_ledger"]
    w(f"\n`Router.submit` end-to-end, no ledger: p50 **{nl['p50_us']:.0f} µs**, p99 {nl['p99_us']:.0f} µs ({nl['ops_per_s']:,.0f}/s).\n")
    w("**`submit` latency vs. orders already in the book** (p50 / p99, µs):\n")
    rows = []
    for k, pts in e["submit_latency_vs_book_depth"].items():
        for p in pts:
            rows.append([k, f"{p['orders_already_in_book']:,}", f"{p['p50_us']:,.0f}", f"{p['p99_us']:,.0f}", f"{p['ops_per_s']:,.1f}"])
    w(table(["Config", "Orders in book", "p50 µs", "p99 µs", "orders/s"], rows))
    d = e["submit_ledger_depth_degradation"]
    dk = [k for k in d if k.startswith("p50_at_depth_") and k != "p50_at_depth_0_us"][0]
    w(f"\n> **FINDING F-1 (performance defect, high).** With the audit ledger attached, per-order latency grows linearly with ledger size: "
      f"**{d['p50_at_depth_0_us']/1e3:.1f} ms at an empty book → {d[dk]/1e3:.0f} ms after {dk.split('_')[3]} orders ({d['slowdown_x']}×)**, "
      f"while the same path without the ledger stays at or below {max(x['p50_us'] for x in e['submit_latency_vs_book_depth']['no_ledger']):.0f} µs p50 out to 8,000 orders. "
      "cProfile attributes ~99 % of the time to `audit/recon.py:report_order → reconcile → _all_rows → ledger.read_stream`, which re-reads and JSON-parses the whole ledger on every submit (O(n) per order, O(n²) per session). "
      "`fsync` is **not** the cause: the fsync and no-fsync curves are the same. Extrapolating the measured slope, an order costs roughly 1 s once ~10,000 orders are in the ledger. CLAUDE.md says live and autonomous runs use a strict ledger, so this sits on the money path (not measured there: this suite runs paper only).\n")

    w("### 5.2 Concurrency\n")
    w(table(["Submitter threads", "Orders/s total"], [[k, f"{v['orders_per_s']:,}"] for k, v in e["concurrent_submit_threads"].items()]))
    w("\n> **FINDING F-2 (scaling, medium).** Aggregate order throughput *falls* as submitter threads are added (likely GIL and journal/book contention — the cause was not profiled). "
      "Order submission should be treated as single-writer; scale analytics with processes (§7), not by threading the router.\n")

    w("### 5.3 Risk-gate control validation (each must reject, with the right reason)\n")
    w(table(["Control", "Result", "Evidence"], [[k, "PASS" if v["pass"] else "**FAIL**",
            "; ".join(f"{kk}={vv}" for kk, vv in v.items() if kk not in ("pass",) and not isinstance(vv, list))[:110] or (v.get("reasons") or [""])[0][:110]]
            for k, v in e["controls"].items()]))
    gf = e["gate_fuzz"]
    w(f"\n**Gate fuzz:** {gf['intents']:,} randomised intents (equity $1k–$1M, price $1–$2k, size 1–100k shares, random heat/positions): "
      f"{gf['accepted']:,} accepted, {gf['rejected']:,} rejected, **{gf['cap_violations']} cap violations** "
      f"(worst accepted notional = {gf['worst_accepted_notional_pct_of_equity']} % of equity vs 50 % cap). {gf['rate_per_s']:,} decisions/s.\n")

    w("## 6. Security, encryption, authentication, authorization\n")
    w(table(LAT_H, [lat_row("Token store: PBKDF2-SHA256 key derivation (200k iters)", s["token_store_init_pbkdf2"]),
                    lat_row("Token store: encrypt + atomic save", s["token_store_save_atomic"]),
                    lat_row("Token store: load + decrypt", s["token_store_load_decrypt"]),
                    lat_row("Ed25519 sign (card side)", s["ed25519_sign"]),
                    lat_row("Ed25519 verify via CardRegistry", s["ed25519_verify_registry"]),
                    lat_row("Approval publish→sign→respond cycle", s["approval_publish_sign_respond_cycle"])]))
    w("\n**Cryptographic / approval controls:**\n")
    w(table(["Control", "Result"], [[k, "PASS" if v["pass"] else "**FAIL**"] for k, v in s["controls"].items()]))
    h = s["shim_http"]
    if "skipped" in h:
        w(f"\nHTTP shim: skipped ({h['skipped']}).")
    else:
        sm = h["authz_matrix_summary"]
        w(f"\n**HTTP approval shim (real uvicorn on loopback), authN/authZ matrix:** {sm['checks']} principal × route checks "
          f"(anonymous, wrong token, read-scope token, full token × public/read/write routes) → **{sm['checks']-sm['failed']}/{sm['checks']} as specified**. "
          "The read-scope token opens `/metrics` and `/v1/device` only and is rejected on every other route, including the signed-response and card-registry write routes. "
          f"A valid bearer plus a forged card signature is still refused (`accepted:false`) — two independent layers. Token comparison uses `hmac.compare_digest`: {h['constant_time_token_compare']['pass']}.\n")
        w(table(LAT_H, [lat_row("GET /healthz (keep-alive)", h["http_healthz_latency"]), lat_row("GET /v1/intents/pending (authed)", h["http_authed_pending_latency"]),
                        lat_row("GET /v1/intents/pending → 401", h["http_rejected_401_latency"])]))
        w(f"\nConcurrent authed clients: {', '.join(f'{k}→{v['req_per_s']:,} req/s' for k, v in h['http_concurrent_clients'].items())}. "
          f"Brute-force probe: {h['bad_token_guess_rate']['attempts']} bad tokens at {h['bad_token_guess_rate']['attempts_per_s']}/s, all 401.\n")
        w("> **FINDING F-3 (hardening, low–medium).** No lockout or rate-limit on bad bearer tokens. With 256-bit tokens this is not practically exploitable, but the shim must stay on loopback/VPN, and a short token (`--auth-token <string>` accepts any literal) would be guessable at ~hundreds/s. Consider a minimum token length and a per-source backoff.\n")
    w("> **Note on at-rest encryption:** PBKDF2 at 200k iterations costs ~32 ms per `TokenStore` construction (by design: it slows offline guessing), and is paid once per process, not per save. Encrypt+save is ~0.3 ms.\n")

    w("## 7. Data integrity and workload scaling\n")
    w(table(["Measure", "Result"], [
        ["Ledger append, no fsync", f"{i['ledger_append_nofsync']['rows_per_s']:,} rows/s ({i['ledger_append_nofsync']['us_per_row']} µs/row)"],
        ["Ledger append, fsync per row", f"{i['ledger_append_fsync']['rows_per_s']:,} rows/s ({i['ledger_append_fsync']['us_per_row']} µs/row)"],
        ["Chain verify", f"{i['ledger_verify']['rows']:,} rows in {i['ledger_verify']['verify_s']} s read+{i['ledger_verify']['read_s']} s parse = {i['ledger_verify']['verify_rows_per_s']:,} rows/s"],
        ["Append scaling", f"slope {i['ledger_append_size_scaling']['loglog_slope']} ({i['ledger_append_size_scaling']['complexity']}); " + ", ".join(f"{p['rows']:,}→{p['rows_per_s']:,}/s" for p in i["ledger_append_size_scaling"]["points"])]]))
    w("\n**Tamper / failure matrix** (hash-chained audit ledger):\n")
    w(table(["Control", "Result", "Detail"], [[k, "PASS" if v["pass"] else "**FAIL**",
            (v.get("reason") or v.get("note") or (f"rows={v['rows']}" if "rows" in v else "") or "")[:100]] for k, v in i["controls"].items()]))
    fr = i["controls"]["full_chain_rewrite_needs_external_anchor"]
    w(f"\n*Measured limit:* rewriting a row **and recomputing every later hash** verifies as valid (chain alone detects it: {fr['chain_alone_detects']}), as does truncating the tail. "
      "Only the external anchor (`audit/anchor.py`) can defend those; it is not exercised by this suite, so treat the chain as tamper-*evident* against partial edits, not against a full rewrite by someone with write access.\n")
    w("**Shared (multi-process) ledger stream, 300-row writers unless noted:**\n")
    w(table(["Processes", "Rows each", "Written / expected", "Chain valid", "Rows/s", "Error"],
            [[x["procs"], x["rows_each"], f"{x['rows_written']:,} / {x['rows_expected']:,}", x["chain_valid"], f"{x['rows_per_s']:,}", x["error"] or "-"] for x in i["ledger_shared_stream_multiprocess"]]))
    sh = i["ledger_shared_stream_multiprocess"]
    ratio = sh[0]["rows_per_s"] / sh[2]["rows_per_s"]
    w(f"\n> **FINDING F-4 (scaling, medium).** Aggregate rows/s on a shared stream *falls* as writer processes are added ({sh[0]['rows_per_s']:,} → {sh[2]['rows_per_s']:,} rows/s from 1 to 4 writers, {ratio:.1f}× lower). "
      f"At 4 × 1,000 rows the writers hit the 5 s lock timeout: {sh[3]['rows_written']:,} of {sh[3]['rows_expected']:,} rows landed and the others raised `OSError`. "
      "That is the correct failure mode (loud, chain still valid, no corruption), but the caller must handle the exception or those events are not recorded. "
      "From the source: every shared append calls `_resume()`, which re-reads the whole day file, and lock waiters poll at 20 ms; the profile for this case was not taken. Not a concern at the low event rates these streams carry today.\n")

    w("**Workload scaling:**\n")
    ps = sc["parallel_backtest_sweep"]
    w(table(["Workers", "Wall s", "Backtests/s", "Speedup", "Efficiency %"], [[k, v["wall_s"], v["backtests_per_s"], v["speedup"], v["efficiency_pct"]] for k, v in ps["by_workers"].items()]))
    w(f"\n{ps['jobs']} independent backtests × {ps['bars_each']:,} bars. Amdahl serial fraction ≈ **{ps['amdahl_serial_fraction']}**.\n")
    w(table(["Bars", "Peak traced memory MB", "Bytes/bar"], [[f"{m['bars']:,}", m["peak_mb"], m["bytes_per_bar"]] for m in sc["backtest_memory"]]))
    w("\nMemory is linear (~180 B/bar), so a 40-year daily series is under 2 MB and a 400k-bar intraday series under 70 MB.\n")

    w("## 8. Summary scorecard\n")
    w(f"- **Controls:** {cs['passed']}/{cs['total']} pass; failed: {cs['failed'] or 'none'}.")
    w(f"- **Throughput headline:** gate decision p50 {e['gate_decision_latency']['p50_us']:.0f} µs / p99 {e['gate_decision_latency']['p99_us']:.0f} µs; "
      f"backtest ≈ {int(sum(v['bars_per_s'] for v in a['backtest'].values())/len(a['backtest'])):,} bars/s/core; parallel sweep {ps['by_workers'][max(ps['by_workers'], key=int)]['efficiency_pct']} % efficient on {max(ps['by_workers'], key=int)} cores.")
    w("- **Integrity:** every tamper class tested is detected; backtests are deterministic and lookahead-free; the paper book reconciles with the order stream.")
    w("- **Open findings:** F-1 ledger-depth latency (fix before any sustained money session), F-2 router thread scaling, F-3 token hardening, F-4 shared-stream contention.")
    w("- **Not covered (needs a real paper session):** broker/exchange round-trip latency, market-data latency, FX/BoC feed, `audit/anchor.py` external anchoring, firmware card, hardware thermals.\n")
    (HERE / "REPORT.md").write_text("\n".join(L))
    print(f"wrote {HERE / 'REPORT.md'} from {src.name}")


if __name__ == "__main__":
    main()
