# Performance, Integrity & Security Benchmark Report

*Source:* `benchmark_20261212T202616Z.json` · *commit:* `e20b7f9` · *run:* 2026-12-12T20:18:09+00:00 · *wall time:* 486.7 s · *controls:* **58/58 passed**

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
| Dense matmul 1024², BLAS 4 threads | 8.94 ms | 15.19 | 240 GFLOP/s median (272 peak) |
| SHA-256 over 64 MiB | 51.8 ms | 2.54 | 1,273 MB/s |
| pandas rolling mean+std, 2M rows | 88.6 ms | 3.5 |  |
| numpy sort, 5M float64 | 70.6 ms | 6.65 |  |
| Pure-Python loop, 2M iters | 74.7 ms | 1.02 | 26.9 Mops/s |

**Process scaling** (N single-threaded workers, BLAS pinned to 1 thread, 256² matmul loop):

| Workers | GFLOP/s | Speedup | Efficiency % |
|---|---|---|---|
| 1 | 46.6 | 1.0 | 100.0 |
| 2 | 90.4 | 1.94 | 97.1 |
| 4 | 181.7 | 3.9 | 97.6 |

## 3. Thermal / sustained-load simulation

4 workers pinned at 100 % CPU for 90 s (30 s each of: BLAS matmul, SHA-256, mixed Python+numpy). Throughput is recorded per 1 s window; *drift* compares the first and last 20 % of windows.

| Workload | Windows | First 20 %/s | Last 20 %/s | Drift % | CV % | CPU % mean | MHz | cgroup throttled Δ |
|---|---|---|---|---|---|---|---|---|
| matmul | 29 | 7338.8 | 7473.2 | 1.83 | 1.28 | 100.0 | 2100.0 | 0.0 |
| sha256 | 29 | 5135.6 | 5179.0 | 0.85 | 1.19 | 100.0 | 2100.0 | 0.0 |
| mixed | 29 | 29848.0 | 30408.0 | 1.88 | 2.86 | 100.0 | 2100.0 | 0.0 |

**Verdict: no sustained throttling detected.** Caveat: this guest exposes **no thermal sensors** and a hypervisor-reported fixed 2100 MHz, so this measures sustained-load *stability and quota throttling*, not die temperature. For a temperature claim, rerun on bare metal with `lm-sensors`/`turbostat` beside the suite.

## 4. Analytics performance

Dataset: 10,080 daily bars, synthetic GBM OHLCV, seeded.

| Indicator | p50 µs | p99 µs | Mbars/s |
|---|---|---|---|
| sma50 | 180 | 570 | 55.98 |
| ema20 | 154 | 192 | 65.59 |
| rsi14 | 1,396 | 1,663 | 7.22 |
| macd | 917 | 1,079 | 11.0 |
| atr14 | 2,376 | 2,477 | 4.24 |
| bollinger | 1,015 | 1,162 | 9.93 |
| donchian | 1,153 | 1,251 | 8.74 |
| historical VaR (95 %) | 208 | 264 | - |

**Backtest engine, per strategy** (full 40-year daily series; `deterministic` = bit-identical equity curve on rerun; `lookahead-free` = signals on a half-length prefix equal the full-run signals):

| Strategy | Median s | Bars/s | CV % | Trades | Deterministic | Lookahead-free |
|---|---|---|---|---|---|---|
| ema_crossover | 0.04596 | 219,321 | 8.92 | 100 | True | True |
| rsi_meanrevert | 0.04219 | 238,919 | 1.08 | 45 | True | True |
| macd | 0.05939 | 169,725 | 1.11 | 411 | True | True |
| bollinger | 0.04976 | 202,572 | 7.34 | 185 | True | True |
| dual_ma | 0.04247 | 237,344 | 19.74 | 22 | True | True |
| ts_momentum | 0.04904 | 205,546 | 2.98 | 187 | True | True |
| zscore_ou | 0.05203 | 193,734 | 15.36 | 164 | True | True |
| rsi2_connors | 0.05492 | 183,539 | 21.48 | 248 | True | True |
| atr_channel | 0.05105 | 197,453 | 21.35 | 189 | True | True |

**Size scaling:** 2,500 bars → 0.0157 s, 10,000 bars → 0.0475 s, 40,000 bars → 0.1641 s, 160,000 bars → 0.6132 s. Log-log slope **0.882** (~linear).

## 5. Execution and risk integrity

### 5.1 Order-path latency (software path, paper broker)

| Operation | p50 µs | p95 µs | p99 µs | p99.9 µs | ops/s | n |
|---|---|---|---|---|---|---|
| Risk gate decision only (`Router._gate`) | 25.9 | 37.8 | 55.7 | 67.6 | 36,185 | 10000 |

`Router.submit` end-to-end, no ledger: p50 **117 µs**, p99 203 µs (7,516/s).

**`submit` latency vs. orders already in the book** (p50 / p99, µs):

| Config | Orders in book | p50 µs | p99 µs | orders/s |
|---|---|---|---|---|
| no_ledger | 0 | 117 | 203 | 7,516.4 |
| no_ledger | 1,000 | 123 | 179 | 7,743.4 |
| no_ledger | 2,000 | 121 | 171 | 7,918.1 |
| no_ledger | 4,000 | 118 | 168 | 8,065.1 |
| no_ledger | 8,000 | 118 | 163 | 7,958.9 |
| ledger_nofsync | 0 | 3,101 | 4,846 | 323.1 |
| ledger_nofsync | 500 | 41,481 | 98,864 | 23.1 |
| ledger_nofsync | 1,000 | 88,924 | 173,284 | 10.2 |
| ledger_nofsync | 2,000 | 193,199 | 285,793 | 4.8 |
| ledger_fsync | 0 | 3,431 | 5,557 | 287.9 |
| ledger_fsync | 250 | 21,436 | 75,704 | 43.6 |
| ledger_fsync | 500 | 44,609 | 116,956 | 20.6 |

> **FINDING F-1 (performance defect, high).** With the audit ledger attached, per-order latency grows linearly with ledger size: **3.1 ms at an empty book → 193 ms after 2000 orders (62.3×)**, while the same path without the ledger stays at or below 123 µs p50 out to 8,000 orders. cProfile attributes ~99 % of the time to `audit/recon.py:report_order → reconcile → _all_rows → ledger.read_stream`, which re-reads and JSON-parses the whole ledger on every submit (O(n) per order, O(n²) per session). `fsync` is **not** the cause: the fsync and no-fsync curves are the same. Extrapolating the measured slope, an order costs roughly 1 s once ~10,000 orders are in the ledger. CLAUDE.md says live and autonomous runs use a strict ledger, so this sits on the money path (not measured there: this suite runs paper only).

### 5.2 Concurrency

| Submitter threads | Orders/s total |
|---|---|
| 1 | 7,363 |
| 2 | 3,337 |
| 4 | 1,768 |
| 8 | 1,563 |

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

**Gate fuzz:** 25,000 randomised intents (equity $1k–$1M, price $1–$2k, size 1–100k shares, random heat/positions): 4,773 accepted, 20,227 rejected, **0 cap violations** (worst accepted notional = 50.0 % of equity vs 50 % cap). 22,390 decisions/s.

## 6. Security, encryption, authentication, authorization

| Operation | p50 µs | p95 µs | p99 µs | p99.9 µs | ops/s | n |
|---|---|---|---|---|---|---|
| Token store: PBKDF2-SHA256 key derivation (200k iters) | 32,985.1 | 35,008.3 | 41,172.9 | 41,172.9 | 30 | 15 |
| Token store: encrypt + atomic save | 311.5 | 509.9 | 1,265.6 | 1,549.7 | 2,893 | 200 |
| Token store: load + decrypt | 26.1 | 41.4 | 50.3 | 89.5 | 35,281 | 200 |
| Ed25519 sign (card side) | 34.8 | 41.7 | 51.9 | 66.3 | 27,842 | 3000 |
| Ed25519 verify via CardRegistry | 115.9 | 140.8 | 220.7 | 337.7 | 8,242 | 3000 |
| Approval publish→sign→respond cycle | 217.8 | 376.4 | 499.2 | 724.1 | 4,068 | 1000 |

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
| GET /healthz (keep-alive) | 1,197.7 | 1,663.9 | 2,199.9 | 4,094.2 | 791 | 1500 |
| GET /v1/intents/pending (authed) | 1,506.4 | 2,156.7 | 2,809.8 | 4,064.9 | 629 | 1500 |
| GET /v1/intents/pending → 401 | 1,025.7 | 1,535.5 | 1,866.8 | 3,261.5 | 925 | 1500 |

Concurrent authed clients: 1→655 req/s, 4→609 req/s, 16→682 req/s. Brute-force probe: 200 bad tokens at 684/s, all 401.

> **FINDING F-3 (hardening, low–medium).** No lockout or rate-limit on bad bearer tokens. With 256-bit tokens this is not practically exploitable, but the shim must stay on loopback/VPN, and a short token (`--auth-token <string>` accepts any literal) would be guessable at ~hundreds/s. Consider a minimum token length and a per-source backoff.

> **Note on at-rest encryption:** PBKDF2 at 200k iterations costs ~32 ms per `TokenStore` construction (by design: it slows offline guessing), and is paid once per process, not per save. Encrypt+save is ~0.3 ms.

## 7. Data integrity and workload scaling

| Measure | Result |
|---|---|
| Ledger append, no fsync | 18,553 rows/s (53.9 µs/row) |
| Ledger append, fsync per row | 4,804 rows/s (208.1 µs/row) |
| Chain verify | 100,000 rows in 1.259 s read+0.915 s parse = 79,458 rows/s |
| Append scaling | slope 0.978 (~linear); 2,000→18,067/s, 8,000→19,997/s, 32,000→18,872/s, 128,000→20,430/s |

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
| 1 | 300 | 300 / 300 | True | 921 | - |
| 2 | 300 | 600 / 600 | True | 535 | - |
| 4 | 300 | 1,200 / 1,200 | True | 281 | - |
| 4 | 1000 | 2,559 / 4,000 | True | 132 | ledger stream 'shared' is locked by another writer |

> **FINDING F-4 (scaling, medium).** Aggregate rows/s on a shared stream *falls* as writer processes are added (921 → 281 rows/s from 1 to 4 writers, 3.3× lower). At 4 × 1,000 rows the writers hit the 5 s lock timeout: 2,559 of 4,000 rows landed and the others raised `OSError`. That is the correct failure mode (loud, chain still valid, no corruption), but the caller must handle the exception or those events are not recorded. From the source: every shared append calls `_resume()`, which re-reads the whole day file, and lock waiters poll at 20 ms; the profile for this case was not taken. Not a concern at the low event rates these streams carry today.

**Workload scaling:**

| Workers | Wall s | Backtests/s | Speedup | Efficiency % |
|---|---|---|---|---|
| 1 | 14.752 | 2.17 | 1.0 | 100.0 |
| 2 | 7.498 | 4.27 | 1.97 | 98.4 |
| 4 | 3.875 | 8.26 | 3.81 | 95.2 |

32 independent backtests × 40,000 bars. Amdahl serial fraction ≈ **0.017**.

| Bars | Peak traced memory MB | Bytes/bar |
|---|---|---|
| 10,000 | 1.8 | 184 |
| 100,000 | 17.0 | 178 |
| 400,000 | 67.9 | 178 |

Memory is linear (~180 B/bar), so a 40-year daily series is under 2 MB and a 400k-bar intraday series under 70 MB.

## 8. Summary scorecard

- **Controls:** 58/58 pass; failed: none.
- **Throughput headline:** gate decision p50 26 µs / p99 56 µs; backtest ≈ 205,350 bars/s/core; parallel sweep 95.2 % efficient on 4 cores.
- **Integrity:** every tamper class tested is detected; backtests are deterministic and lookahead-free; the paper book reconciles with the order stream.
- **Open findings:** F-1 ledger-depth latency (fix before any sustained money session), F-2 router thread scaling, F-3 token hardening, F-4 shared-stream contention.
- **Not covered (needs a real paper session):** broker/exchange round-trip latency, market-data latency, FX/BoC feed, `audit/anchor.py` external anchoring, firmware card, hardware thermals.
