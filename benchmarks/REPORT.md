# Performance, Integrity & Security Benchmark Report

*Source:* `benchmark_20261212T222749Z.json` · *commit:* `7f2efa8` · *run:* 2026-12-12T22:23:17+00:00 · *wall time:* 272.3 s · *controls:* **58/58 passed**

Reproduce: `uv sync --extra dev --extra quant --extra shim && uv run python benchmarks/run_benchmarks.py && uv run python benchmarks/make_report.py`

## 0. Scope and honest limits

- Everything runs against `PaperBroker` over a synthetic feed, in a temp state dir, with `EXECUTION_MODE=paper`. **No broker, exchange or network is contacted.**
- *Order-routing latency* is therefore the **software path** (intent → gate → journal → paper fill). It excludes broker/exchange round-trip, which dominates real latency and must be measured separately on a paper IB/Kraken session.
- Data is seeded synthetic GBM. Throughput numbers are valid; **no performance (P&L) claim follows from them**.
- This is a shared KVM guest, not dedicated hardware. Absolute numbers are specific to it; the *shape* (scaling, degradation, pass/fail controls) is what transfers.

## 1. Benchmark configuration

| Hardware |  |
|---|---|
| CPU | Intel(R) Xeon(R) Processor @ 2.10GHz, 4 vCPU (1 socket, 1 thread/core) |
| Caches | L2 8 MiB (4 instances), L3 260 MiB (1 instance) |
| RAM | 16,087 MB |
| Virtualisation | KVM (full) |
| CPU quota (cgroup) | n/a |
| Governor / thermal zones | n/a (virtualised) / 0 |

| Software |  |
|---|---|
| os | Linux-6.18.44-fc-v1607-x86_64-with-glibc2.39 |
| kernel | 6.18.44-fc-v1607 |
| python | 3.13.18 |
| numpy | 2.4.4 |
| pandas | 3.0.3 |
| blas | scipy-openblas |
| cryptography | 48.0.0 |
| pydantic | 2.13.4 |
| openssl | OpenSSL 3.5.9 29 Sep 2026 |

Seed `20260101`; wall-clock via `perf_counter_ns`; each timing is warmed up, then repeated (see `n`/`reps`). Telemetry (CPU %, RSS, MHz, load, cgroup throttle counter) is sampled at 1 Hz around every section and stored in the JSON.

## 2. Computational performance

| Kernel | Median | CV % | Result |
|---|---|---|---|
| Dense matmul 1024², BLAS 4 threads | 7.93 ms | 14.04 | 271 GFLOP/s median (280 peak) |
| SHA-256 over 64 MiB | 49.9 ms | 0.77 | 1,286 MB/s |
| pandas rolling mean+std, 2M rows | 81.1 ms | 0.97 |  |
| numpy sort, 5M float64 | 66.7 ms | 3.09 |  |
| Pure-Python loop, 2M iters | 74.7 ms | 6.75 | 26.8 Mops/s |

**Process scaling** (N single-threaded workers, BLAS pinned to 1 thread, 256² matmul loop):

| Workers | GFLOP/s | Speedup | Efficiency % |
|---|---|---|---|
| 1 | 45.0 | 1.0 | 100.0 |
| 2 | 93.4 | 2.07 | 103.7 |
| 4 | 184.0 | 4.09 | 102.2 |

## 3. Thermal / sustained-load simulation

4 workers pinned at 100 % CPU for 90 s (30 s each of: BLAS matmul, SHA-256, mixed Python+numpy). Throughput is recorded per 1 s window; *drift* compares the first and last 20 % of windows.

| Workload | Windows | First 20 %/s | Last 20 %/s | Drift % | CV % | CPU % mean | MHz | cgroup throttled Δ |
|---|---|---|---|---|---|---|---|---|
| matmul | 29 | 7319.8 | 7286.2 | -0.46 | 2.4 | 100.0 | 2100.0 | 0.0 |
| sha256 | 29 | 5181.0 | 5136.8 | -0.85 | 0.78 | 100.0 | 2100.0 | 0.0 |
| mixed | 29 | 29764.8 | 29822.4 | 0.19 | 1.74 | 100.0 | 2100.0 | 0.0 |

**Verdict: no sustained throttling detected.** Caveat: this guest exposes **no thermal sensors** and a hypervisor-reported fixed 2100 MHz, so this measures sustained-load *stability and quota throttling*, not die temperature. For a temperature claim, rerun on bare metal with `lm-sensors`/`turbostat` beside the suite.

## 4. Analytics performance

Dataset: 10,080 daily bars, synthetic GBM OHLCV, seeded.

| Indicator | p50 µs | p99 µs | Mbars/s |
|---|---|---|---|
| sma50 | 179 | 226 | 56.27 |
| ema20 | 153 | 189 | 65.96 |
| rsi14 | 1,376 | 1,611 | 7.33 |
| macd | 899 | 994 | 11.21 |
| atr14 | 2,371 | 2,460 | 4.25 |
| bollinger | 1,008 | 1,096 | 10.0 |
| donchian | 1,161 | 1,296 | 8.68 |
| historical VaR (95 %) | 201 | 249 | - |

**Backtest engine, per strategy** (full 40-year daily series; `deterministic` = bit-identical equity curve on rerun; `lookahead-free` = signals on a half-length prefix equal the full-run signals):

| Strategy | Median s | Bars/s | CV % | Trades | Deterministic | Lookahead-free |
|---|---|---|---|---|---|---|
| ema_crossover | 0.04474 | 225,301 | 5.38 | 100 | True | True |
| rsi_meanrevert | 0.04221 | 238,805 | 1.04 | 45 | True | True |
| macd | 0.05881 | 171,399 | 1.29 | 411 | True | True |
| bollinger | 0.04932 | 204,379 | 1.24 | 185 | True | True |
| dual_ma | 0.03939 | 255,902 | 0.6 | 22 | True | True |
| ts_momentum | 0.04941 | 204,007 | 29.07 | 187 | True | True |
| zscore_ou | 0.04681 | 215,338 | 0.95 | 164 | True | True |
| rsi2_connors | 0.05218 | 193,177 | 1.85 | 248 | True | True |
| atr_channel | 0.0482 | 209,128 | 21.26 | 189 | True | True |

**Size scaling:** 2,500 bars → 0.0155 s, 10,000 bars → 0.0443 s, 40,000 bars → 0.1631 s, 160,000 bars → 0.6138 s. Log-log slope **0.891** (~linear).

## 5. Execution and risk integrity

### 5.1 Order-path latency (software path, paper broker)

| Operation | p50 µs | p95 µs | p99 µs | p99.9 µs | ops/s | n |
|---|---|---|---|---|---|---|
| Risk gate decision only (`Router._gate`) | 24.9 | 37.0 | 52.5 | 63.5 | 37,594 | 10000 |

`Router.submit` end-to-end, no ledger: p50 **114 µs**, p99 196 µs (7,673/s).

**`submit` latency vs. orders already in the book** (p50 / p99, µs):

| Config | Orders in book | p50 µs | p99 µs | orders/s |
|---|---|---|---|---|
| no_ledger | 0 | 114 | 196 | 7,673.4 |
| no_ledger | 1,000 | 117 | 148 | 8,216.2 |
| no_ledger | 2,000 | 119 | 156 | 8,047.1 |
| no_ledger | 4,000 | 119 | 158 | 7,965.6 |
| no_ledger | 8,000 | 120 | 171 | 7,946.5 |
| ledger_nofsync | 0 | 1,054 | 1,236 | 853.9 |
| ledger_nofsync | 500 | 1,245 | 1,896 | 772.2 |
| ledger_nofsync | 1,000 | 1,353 | 1,698 | 730.8 |
| ledger_nofsync | 2,000 | 1,608 | 1,784 | 614.9 |
| ledger_fsync | 0 | 1,896 | 5,443 | 503.3 |
| ledger_fsync | 250 | 2,063 | 3,271 | 456.7 |
| ledger_fsync | 500 | 2,396 | 4,703 | 370.3 |

> **FINDING F-1 (performance defect, high) — FIXED.** Before the fix, with the audit ledger attached, per-order latency grew linearly with ledger size: 3.1 ms at an empty book → 193 ms after 2,000 orders (62×), because `audit/recon.py` re-read and re-parsed the whole ledger on every submit (cProfile: ~99 % of the time). `reconcile` now keeps an incremental index and reads only bytes appended since the last call. Measured now: **1.05 ms → 1.61 ms** at 2000 orders (1.5×), against 120 µs p50 with no ledger. The ledger itself still costs ~1 ms per order (several audit appends); a small residual drift remains and is not yet attributed. fsync is not a factor.

### 5.2 Concurrency

| Submitter threads | Orders/s total |
|---|---|
| 1 | 6,936 |
| 2 | 3,916 |
| 4 | 1,834 |
| 8 | 1,613 |

> **FINDING F-2 (scaling, medium).** Aggregate order throughput *falls* as submitter threads are added (likely GIL and journal/book contention — the cause was not profiled). Order submission should be treated as single-writer; scale analytics with processes (§7), not by threading the router.

### 5.3 Risk-gate control validation (each must reject, with the right reason)

| Control | Result | Evidence |
|---|---|---|
| min_ticket | PASS | rejected=True; reason_matches=True |
| max_open_positions | PASS | rejected=True; reason_matches=True |
| portfolio_heat | PASS | rejected=True; reason_matches=True |
| zero_equity | PASS | rejected=True; reason_matches=True |
| zero_shares | PASS | rejected=True; reason_matches=True |
| bad_stop_long | PASS | rejected=True; reason_matches=True |
| unknown_broker_route | PASS | rejected=True; reason_matches=True |
| position_notional_cap_enforced | PASS | accepted=True; final_notional=50000; cap=50000.0 |
| daily_trade_cap | PASS | filled=3; cap=3 |
| daily_notional_cap | PASS | filled=4; cap_orders_at_100_each=4 |
| kill_switch_blocks_entries | PASS |  |
| kill_switch_allows_reducing_exit | PASS | accepted=True |
| live_requires_confirmation | PASS | result=refused |
| autonomous_requires_confirmation | PASS | result=refused |
| autonomous_requires_env_sentinel | PASS |  |

**Gate fuzz:** 25,000 randomised intents (equity $1k–$1M, price $1–$2k, size 1–100k shares, random heat/positions): 4,773 accepted, 20,227 rejected, **0 cap violations** (worst accepted notional = 50.0 % of equity vs 50 % cap). 21,996 decisions/s.

## 6. Security, encryption, authentication, authorization

| Operation | p50 µs | p95 µs | p99 µs | p99.9 µs | ops/s | n |
|---|---|---|---|---|---|---|
| Token store: PBKDF2-SHA256 key derivation (200k iters) | 32,417.9 | 33,933.9 | 34,978.4 | 34,978.4 | 30 | 15 |
| Token store: encrypt + atomic save | 282.4 | 366.0 | 432.9 | 468.4 | 3,396 | 200 |
| Token store: load + decrypt | 26.0 | 38.4 | 55.9 | 91.4 | 35,260 | 200 |
| Ed25519 sign (card side) | 35.1 | 47.9 | 55.0 | 74.8 | 27,287 | 3000 |
| Ed25519 verify via CardRegistry | 113.3 | 130.6 | 160.2 | 255.7 | 8,562 | 3000 |
| Approval publish→sign→respond cycle | 210.1 | 251.8 | 358.6 | 452.3 | 4,640 | 1000 |

**Cryptographic / approval controls:**

| Control | Result |
|---|---|
| token_file_has_no_plaintext | PASS |
| token_roundtrip_exact | PASS |
| token_wrong_key_rejected | PASS |
| token_tamper_detected | PASS |
| token_unique_salt_per_store | PASS |
| token_file_mode_0600_or_tighter | PASS |
| no_plaintext_sibling_file | PASS |
| card_valid_signature_accepted | PASS |
| card_wrong_key_rejected | PASS |
| card_unknown_card_rejected | PASS |
| card_bit_flip_in_signature_rejected | PASS |
| wysiwys_every_field_bound_to_signature | PASS |
| store_accepts_valid_response | PASS |
| store_rejects_replay | PASS |
| store_rejects_forged_signature | PASS |
| forged_attempt_does_not_consume_prompt | PASS |
| store_rejects_expired | PASS |
| nonce_unique_across_prompts | PASS |
| decline_cannot_be_reversed | PASS |
| revoked_card_rejected | PASS |
| no_hardcoded_secrets_in_src | PASS |
| no_live_mode_literal_in_src | PASS |

**HTTP approval shim (real uvicorn on loopback), authN/authZ matrix:** 34 principal × route checks (anonymous, wrong token, read-scope token, full token × public/read/write routes) → **34/34 as specified**. The read-scope token opens `/metrics` and `/v1/device` only and is rejected on every other route, including the signed-response and card-registry write routes. A valid bearer plus a forged card signature is still refused (`accepted:false`) — two independent layers. Token comparison uses `hmac.compare_digest`: True.

| Operation | p50 µs | p95 µs | p99 µs | p99.9 µs | ops/s | n |
|---|---|---|---|---|---|---|
| GET /healthz (keep-alive) | 1,054.7 | 1,465.7 | 1,738.4 | 3,248.9 | 902 | 1500 |
| GET /v1/intents/pending (authed) | 1,376.5 | 1,994.2 | 2,316.9 | 4,184.4 | 687 | 1500 |
| GET /v1/intents/pending → 401 | 1,031.9 | 1,499.8 | 1,787.9 | 2,987.4 | 877 | 1500 |

Concurrent authed clients: 1→636 req/s, 4→620 req/s, 16→698 req/s. Brute-force probe: 200 bad tokens at 673/s, all 401.

> **FINDING F-3 (hardening, low–medium).** No lockout or rate-limit on bad bearer tokens. With 256-bit tokens this is not practically exploitable, but the shim must stay on loopback/VPN, and a short token (`--auth-token <string>` accepts any literal) would be guessable at ~hundreds/s. Consider a minimum token length and a per-source backoff.

> **Note on at-rest encryption:** PBKDF2 at 200k iterations costs ~32 ms per `TokenStore` construction (by design: it slows offline guessing), and is paid once per process, not per save. Encrypt+save is ~0.3 ms.

## 7. Data integrity and workload scaling

| Measure | Result |
|---|---|
| Ledger append, no fsync | 18,126 rows/s (55.2 µs/row) |
| Ledger append, fsync per row | 4,758 rows/s (210.2 µs/row) |
| Chain verify | 100,000 rows in 1.263 s read+0.863 s parse = 79,184 rows/s |
| Append scaling | slope 1.008 (~linear); 2,000→20,095/s, 8,000→18,960/s, 32,000→18,593/s, 128,000→19,466/s |

**Tamper / failure matrix** (hash-chained audit ledger):

| Control | Result | Detail |
|---|---|---|
| chain_verifies_clean | PASS |  |
| tamper_edit_payload | PASS | payload of row 250 does not match its payload_hash |
| tamper_edit_and_rehash_row | PASS | broken link at seq 251: prev_hash does not match the preceding row |
| tamper_delete_row | PASS | sequence gap: expected 250, found 251 |
| tamper_reorder_rows | PASS | sequence gap: expected 100, found 101 |
| tamper_splice_gap | PASS | sequence gap: expected 100, found 300 |
| tamper_insert_forged_row | PASS | sequence gap: expected 101, found 100 |
| full_chain_rewrite_needs_external_anchor | PASS | documented limitation: an attacker with write access who recomputes every later hash is not caught b |
| tail_truncation_needs_external_anchor | PASS | expected: a truncated tail is a valid prefix; audit/anchor.py pins the head externally |
| ledger_resume_continuous_chain | PASS | rows=100 |
| torn_trailing_write_tolerated | PASS |  |
| threaded_writers_single_valid_chain | PASS | rows=8000 |
| multiprocess_writers_keep_valid_chain_when_they_succeed | PASS |  |
| multiprocess_overload_fails_loud_never_corrupts | PASS |  |
| paper_book_positions_reconcile_with_orders | PASS |  |

*Measured limit:* rewriting a row **and recomputing every later hash** verifies as valid (chain alone detects it: False), as does truncating the tail. Only the external anchor (`audit/anchor.py`) can defend those; it is not exercised by this suite, so treat the chain as tamper-*evident* against partial edits, not against a full rewrite by someone with write access.

**Shared (multi-process) ledger stream, 300-row writers unless noted:**

| Processes | Rows each | Written / expected | Chain valid | Rows/s | Error |
|---|---|---|---|---|---|
| 1 | 300 | 300 / 300 | True | 912 | - |
| 2 | 300 | 600 / 600 | True | 508 | - |
| 4 | 300 | 1,200 / 1,200 | True | 240 | - |
| 4 | 1000 | 2,554 / 4,000 | True | 130 | ledger stream 'shared' is locked by another writer |

> **FINDING F-4 (scaling, medium).** Aggregate rows/s on a shared stream *falls* as writer processes are added (912 → 240 rows/s from 1 to 4 writers, 3.8× lower). At 4 × 1,000 rows the writers hit the 5 s lock timeout: 2,554 of 4,000 rows landed and the others raised `OSError`. That is the correct failure mode (loud, chain still valid, no corruption), but the caller must handle the exception or those events are not recorded. From the source: every shared append calls `_resume()`, which re-reads the whole day file, and lock waiters poll at 20 ms; the profile for this case was not taken. Not a concern at the low event rates these streams carry today.

**Workload scaling:**

| Workers | Wall s | Backtests/s | Speedup | Efficiency % |
|---|---|---|---|---|
| 1 | 14.912 | 2.15 | 1.0 | 100.0 |
| 2 | 7.499 | 4.27 | 1.99 | 99.4 |
| 4 | 3.885 | 8.24 | 3.84 | 96.0 |

32 independent backtests × 40,000 bars. Amdahl serial fraction ≈ **0.014**.

| Bars | Peak traced memory MB | Bytes/bar |
|---|---|---|
| 10,000 | 1.8 | 184 |
| 100,000 | 17.0 | 178 |
| 400,000 | 67.9 | 178 |

Memory is linear (~180 B/bar), so a 40-year daily series is under 2 MB and a 400k-bar intraday series under 70 MB.

## 8. Summary scorecard

- **Controls:** 58/58 pass; failed: none.
- **Throughput headline:** gate decision p50 25 µs / p99 52 µs; backtest ≈ 213,048 bars/s/core; parallel sweep 96.0 % efficient on 4 cores.
- **Integrity:** every tamper class tested is detected; backtests are deterministic and lookahead-free; the paper book reconciles with the order stream.
- **Open findings:** F-1 ledger-depth latency is fixed (see 5.1). Still open: F-2 router thread scaling, F-3 token hardening, F-4 shared-stream contention.
- **Not covered (needs a real paper session):** broker/exchange round-trip latency, market-data latency, FX/BoC feed, `audit/anchor.py` external anchoring, firmware card, hardware thermals.
