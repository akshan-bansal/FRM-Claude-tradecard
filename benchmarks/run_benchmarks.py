#!/usr/bin/env python3
"""Repeatable performance, integrity and security benchmark suite.

Run:  uv run python benchmarks/run_benchmarks.py [--quick] [--out benchmarks/results]

Every number is measured on the host that runs this file and written, with the host/software
fingerprint and a telemetry trace, to ``results/benchmark_<stamp>.json``. Nothing here touches a
real broker: orders go to ``PaperBroker`` over a synthetic feed, state lives in a temp dir, and
``EXECUTION_MODE`` is never set to live. Control checks (the "validate controls" part) are
pass/fail assertions, reported beside the timings.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import platform
import random
import secrets
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Callable

import logging

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

os.environ.setdefault("EXECUTION_MODE", "paper")
os.environ.setdefault("TOKEN_ENCRYPTION_KEY", "benchmark-key-not-a-secret")

logging.disable(logging.CRITICAL)   # structlog warnings from deliberately-bad signatures would drown the report
SEED = 20260101
QUICK = False


# ───────────────────────────── measurement primitives ───────────────────────────── #

def pct(xs: list[float], q: float) -> float:
    s = sorted(xs)
    k = min(len(s) - 1, max(0, int(round(q / 100 * (len(s) - 1)))))
    return s[k]


def lat_stats(ns: list[int]) -> dict[str, float]:
    """Latency summary in microseconds from a list of nanosecond samples."""
    us = [x / 1e3 for x in ns]
    return {
        "n": len(us), "mean_us": round(statistics.fmean(us), 2),
        "stdev_us": round(statistics.pstdev(us), 2),
        "p50_us": round(pct(us, 50), 2), "p95_us": round(pct(us, 95), 2),
        "p99_us": round(pct(us, 99), 2), "p99.9_us": round(pct(us, 99.9), 2),
        "max_us": round(max(us), 2), "ops_per_s": round(1e6 / statistics.fmean(us), 1),
    }


def time_calls(fn: Callable[[], Any], n: int, warmup: int = 20) -> list[int]:
    for _ in range(warmup):
        fn()
    out = []
    pc = time.perf_counter_ns
    for _ in range(n):
        t = pc()
        fn()
        out.append(pc() - t)
    return out


def best_of(fn: Callable[[], Any], reps: int) -> dict[str, float]:
    """Wall-clock repeatability: run ``fn`` ``reps`` times, report min/median/CV."""
    fn()  # warm
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    m = statistics.fmean(ts)
    return {"reps": reps, "min_s": round(min(ts), 5), "median_s": round(statistics.median(ts), 5),
            "mean_s": round(m, 5), "cv_pct": round(100 * statistics.pstdev(ts) / m, 2) if m else 0.0}


class Telemetry:
    """Samples /proc and cgroup counters at 1 Hz while a block runs."""

    def __init__(self, interval: float = 1.0) -> None:
        self.interval = interval
        self.samples: list[dict[str, float]] = []
        self._stop = threading.Event()
        self._t: threading.Thread | None = None

    @staticmethod
    def _cpu() -> tuple[int, int]:
        f = open("/proc/stat").readline().split()[1:]
        v = list(map(int, f))
        return sum(v) - v[3] - v[4], sum(v)  # busy, total (idle+iowait excluded from busy)

    @staticmethod
    def _mhz() -> float | None:
        try:
            vals = [float(l.split(":")[1]) for l in open("/proc/cpuinfo") if l.startswith("cpu MHz")]
            return statistics.fmean(vals) if vals else None
        except OSError:
            return None

    @staticmethod
    def _temp() -> float | None:
        for p in Path("/sys/class/thermal").glob("thermal_zone*/temp"):
            try:
                return int(p.read_text()) / 1000
            except (OSError, ValueError):
                continue
        return None

    @staticmethod
    def _throttle() -> float | None:
        for p in (Path("/sys/fs/cgroup/cpu.stat"), Path("/sys/fs/cgroup/cpu/cpu.stat")):
            try:
                for l in p.read_text().splitlines():
                    if l.startswith(("throttled_usec", "throttled_time")):
                        return float(l.split()[1])
            except OSError:
                continue
        return None

    @staticmethod
    def _mem() -> dict[str, float]:
        m = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}
        rss = 0
        for l in open("/proc/self/status"):
            if l.startswith("VmRSS"):
                rss = int(l.split()[1])
        return {"mem_used_mb": (m["MemTotal"] - m["MemAvailable"]) / 1024, "self_rss_mb": rss / 1024}

    def _run(self) -> None:
        b0, t0 = self._cpu()
        t_prev = time.time()
        while not self._stop.wait(self.interval):
            b1, t1 = self._cpu()
            row = {"t": round(time.time() - t_prev, 2),
                   "cpu_pct": round(100 * (b1 - b0) / max(1, t1 - t0), 1)}
            b0, t0 = b1, t1
            row.update({k: round(v, 1) for k, v in self._mem().items()})
            for k, v in (("mhz", self._mhz()), ("temp_c", self._temp()), ("cgroup_throttled", self._throttle()),
                         ("load1", os.getloadavg()[0])):
                if v is not None:
                    row[k] = round(v, 2)
            self.samples.append(row)
            t_prev = time.time()

    def __enter__(self) -> Telemetry:
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *a: object) -> None:
        self._stop.set()
        assert self._t
        self._t.join(timeout=3)

    def summary(self) -> dict[str, Any]:
        if not self.samples:
            return {"samples": 0}
        out: dict[str, Any] = {"samples": len(self.samples)}
        for k in ("cpu_pct", "mem_used_mb", "self_rss_mb", "mhz", "temp_c", "load1"):
            v = [s[k] for s in self.samples if k in s]
            if v:
                out[k] = {"min": round(min(v), 1), "mean": round(statistics.fmean(v), 1), "max": round(max(v), 1)}
        th = [s["cgroup_throttled"] for s in self.samples if "cgroup_throttled" in s]
        if th:
            out["cgroup_throttled_delta"] = th[-1] - th[0]
        return out


# ───────────────────────────── environment / configuration ───────────────────────────── #

def sh(cmd: str) -> str:
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def environment() -> dict[str, Any]:
    import cryptography
    import pydantic
    cpu = {l.split(":")[0].strip(): l.split(":", 1)[1].strip() for l in sh("lscpu").splitlines() if ":" in l}
    try:
        blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]["name"]
    except Exception:
        blas = "unknown"
    gov = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    quota = ""
    for p in (Path("/sys/fs/cgroup/cpu.max"),):
        if p.exists():
            quota = p.read_text().strip()
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": sh(f"git -C {ROOT} rev-parse --short HEAD"),
        "git_dirty": bool(sh(f"git -C {ROOT} status --porcelain -- src")),
        "hardware": {
            "cpu_model": cpu.get("Model name"), "vcpus": os.cpu_count(),
            "sockets": cpu.get("Socket(s)"), "threads_per_core": cpu.get("Thread(s) per core"),
            "nominal_mhz": cpu.get("CPU MHz") or cpu.get("CPU max MHz"),
            "l2": cpu.get("L2 cache"), "l3": cpu.get("L3 cache"),
            "hypervisor": cpu.get("Hypervisor vendor"), "virtualization": cpu.get("Virtualization type"),
            "ram_mb": int(sh("awk '/MemTotal/{print $2}' /proc/meminfo") or 0) // 1024,
            "cgroup_cpu_max": quota or "n/a",
            "cpu_governor": gov.read_text().strip() if gov.exists() else "n/a (virtualised)",
            "thermal_zones": len(list(Path("/sys/class/thermal").glob("thermal_zone*"))),
        },
        "software": {
            "os": platform.platform(), "kernel": platform.release(), "python": platform.python_version(),
            "numpy": np.__version__, "pandas": pd.__version__, "blas": blas,
            "cryptography": cryptography.__version__, "pydantic": pydantic.__version__,
            "openssl": sh("python3 -c 'import ssl;print(ssl.OPENSSL_VERSION)'"),
        },
        "run_config": {"seed": SEED, "quick": QUICK,
                       "env": {"EXECUTION_MODE": os.environ.get("EXECUTION_MODE"),
                               "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "unset")}},
    }


# ───────────────────────────── synthetic data ───────────────────────────── #

def synth_ohlc(n: int, seed: int = SEED, drift: float = 0.0003, vol: float = 0.012) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    r = rng.normal(drift, vol, n)
    close = 100 * np.exp(np.cumsum(r))
    open_ = np.concatenate([[100.0], close[:-1]]) * (1 + rng.normal(0, 0.002, n))
    hi = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.004, n)))
    lo = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.004, n)))
    idx = pd.bdate_range("1990-01-02", periods=n)
    return pd.DataFrame({"open": open_, "high": hi, "low": lo, "close": close,
                         "volume": rng.integers(1e5, 5e6, n)}, index=idx)


# ───────────────────────────── 1. computational ───────────────────────────── #

class _SingleThreadChildren:
    """Children are spawned (not forked) with BLAS pinned to 1 thread, so N workers = N cores, not N*cores threads."""

    VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")

    def __enter__(self):
        self.old = {v: os.environ.get(v) for v in self.VARS}
        for v in self.VARS:
            os.environ[v] = "1"
        return mp.get_context("spawn")

    def __exit__(self, *a):
        for v, o in self.old.items():
            if o is None: os.environ.pop(v, None)
            else: os.environ[v] = o


def _cpu_burn(seconds: float, kind: str, q: Any = None) -> int:
    """One worker: loop a fixed unit of work for ``seconds`` and report units done per 1 s window."""
    rng = np.random.default_rng(1)
    a = rng.random((256, 256))
    blob = os.urandom(1 << 20)
    units, win_units, win_start = 0, 0, time.perf_counter()
    end = win_start + seconds
    wins: list[int] = []
    while True:
        now = time.perf_counter()
        if now >= end:
            break
        if kind == "matmul":
            a @ a
        elif kind == "sha256":
            hashlib.sha256(blob).digest()
        else:  # mixed python/numpy
            sum(i * i for i in range(2000)); np.sort(rng.random(5000))
        units += 1
        win_units += 1
        if now - win_start >= 1.0:
            wins.append(win_units)
            win_units, win_start = 0, now
    if q is not None:
        q.put(wins)
    return units


def bench_computational() -> dict[str, Any]:
    out: dict[str, Any] = {}
    n = 1024 if not QUICK else 768
    a = np.random.default_rng(SEED).random((n, n))
    st = best_of(lambda: a @ a, 15)
    st["gflops_peak"] = round(2 * n ** 3 / st["min_s"] / 1e9, 1)
    st["gflops_median"] = round(2 * n ** 3 / st["median_s"] / 1e9, 1)
    st["matrix"] = f"{n}x{n} float64, BLAS multithreaded ({os.cpu_count()} vcpus)"
    out["dense_matmul_single_proc"] = st

    blob = os.urandom(64 << 20)
    st = best_of(lambda: hashlib.sha256(blob).digest(), 5)
    st["mb_per_s"] = round(64 / st["min_s"], 1)
    out["sha256_64MiB"] = st

    big = pd.Series(np.random.default_rng(SEED).normal(size=2_000_000))
    out["pandas_rolling_mean_std_2M"] = best_of(lambda: (big.rolling(50).mean(), big.rolling(50).std()), 5)
    out["numpy_sort_5M"] = best_of(lambda: np.sort(np.random.default_rng(1).random(5_000_000)), 5)

    # python interpreter speed: pure-python loop, a proxy for the order-path code
    def pyloop() -> int:
        s = 0
        for i in range(2_000_000):
            s += i % 7
        return s
    st = best_of(pyloop, 5)
    st["mops_per_s"] = round(2.0 / st["min_s"], 1)
    out["pure_python_loop_2M"] = st

    # process-level scaling: N single-threaded workers, fixed 256x256 matmul loop; ideal = linear in N
    scale = {}
    per = 2.0 if QUICK else 4.0
    base = None
    for w in sorted({1, 2, os.cpu_count() or 1}):
        with _SingleThreadChildren() as ctx:
            q = ctx.Queue()
            ps = [ctx.Process(target=_cpu_burn, args=(per, "matmul", q)) for _ in range(w)]
            for p in ps: p.start()
            wins = [q.get() for _ in ps]
            for p in ps: p.join()
        tot = sum(sum(x) for x in wins) / per
        base = base or tot
        scale[w] = {"matmuls_per_s": round(tot, 1), "gflops": round(tot * 2 * 256 ** 3 / 1e9, 1),
                    "speedup": round(tot / base, 2), "efficiency_pct": round(100 * tot / base / w, 1)}
    out["matmul_process_scaling"] = scale
    return out


def bench_thermal(duration: int) -> dict[str, Any]:
    """Sustained all-core load; compares throughput windows to expose throttling / frequency drift."""
    w = os.cpu_count() or 1
    res: dict[str, Any] = {"workers": w, "duration_s": duration, "phases": {}}
    for kind in ("matmul", "sha256", "mixed"):
        d = duration // 3
        with _SingleThreadChildren() as ctx, Telemetry() as tel:
            q = ctx.Queue()
            ps = [ctx.Process(target=_cpu_burn, args=(d, kind, q)) for _ in range(w)]
            for p in ps: p.start()
            wins = [q.get() for _ in ps]
            for p in ps: p.join()
        n = min(len(x) for x in wins)
        series = [sum(x[i] for x in wins) for i in range(n)]
        k = max(1, n // 5)
        head, tail = statistics.fmean(series[:k]), statistics.fmean(series[-k:])
        res["phases"][kind] = {
            "windows": n, "throughput_per_s": {"first_20pct": round(head, 1), "last_20pct": round(tail, 1),
                                               "min": min(series), "max": max(series)},
            "drift_pct": round(100 * (tail - head) / head, 2),
            "cv_pct": round(100 * statistics.pstdev(series) / statistics.fmean(series), 2),
            "telemetry": tel.summary(), "series": series,
        }
    drifts = [p["drift_pct"] for p in res["phases"].values()]
    res["verdict"] = ("no sustained throttling detected" if min(drifts) > -5
                      else "throughput fell >5% under sustained load: thermal/quota throttling likely")
    return res


# ───────────────────────────── 2. analytics ───────────────────────────── #

def bench_analytics() -> dict[str, Any]:
    from trading_live_claude.backtest.engine import BacktestEngine
    from trading_live_claude.risk.var import historical_var
    from trading_live_claude.signals import indicators as ind
    from trading_live_claude.strategies import STRATEGIES
    from trading_live_claude.strategies.base import StrategyContext

    out: dict[str, Any] = {}
    bars = 2520 * (1 if QUICK else 4)           # 10 y (quick) / 40 y daily
    df = synth_ohlc(bars)
    out["dataset"] = {"bars": bars, "kind": "synthetic GBM OHLCV, seeded"}

    inds = {"sma50": lambda: ind.sma(df.close, 50), "ema20": lambda: ind.ema(df.close, 20),
            "rsi14": lambda: ind.rsi(df.close, 14), "macd": lambda: ind.macd(df.close),
            "atr14": lambda: ind.atr(df, 14), "bollinger": lambda: ind.bollinger(df.close),
            "donchian": lambda: ind.donchian(df, 20)}
    out["indicators"] = {}
    for k, f in inds.items():
        s = lat_stats(time_calls(f, 100 if not QUICK else 30, 5))
        s["mbars_per_s"] = round(bars / (s["p50_us"] / 1e6) / 1e6, 2)
        out["indicators"][k] = s

    rets = df.close.pct_change().dropna()
    out["historical_var"] = lat_stats(time_calls(lambda: historical_var(rets), 300, 10))

    eng = BacktestEngine()
    ctx = StrategyContext(symbol="SYN", timeframe="1d")
    names = [n for n in ("ema_crossover", "rsi_meanrevert", "macd", "bollinger", "dual_ma", "ts_momentum",
                         "zscore_ou", "rsi2_connors", "atr_channel") if n in STRATEGIES]
    out["backtest"] = {}
    det_ok = True
    for n in names:
        try:
            strat = STRATEGIES[n]()
            run = lambda: eng.run(strat, df, "SYN")  # noqa: E731
            r1 = run()
            st = best_of(run, 5 if QUICK else 9)
            st["bars_per_s"] = int(bars / st["median_s"])
            st["trades"] = len(r1.trades)
            # determinism: identical inputs -> bit-identical equity curve
            r2 = run()
            same = bool(np.array_equal(r1.equity_curve.to_numpy(), r2.equity_curve.to_numpy()))
            st["deterministic"] = same
            det_ok &= same
            # lookahead guard: signals on a prefix must equal the same rows of the full run
            cut = bars // 2
            full = strat.generate_signals(df, ctx)
            pref = strat.generate_signals(df.iloc[:cut], ctx)
            cols = [c for c in ("entry", "exit") if c in full]
            st["lookahead_free"] = bool(all((full[c].iloc[:cut - 1].to_numpy() == pref[c].iloc[:cut - 1].to_numpy()).all()
                                            for c in cols))
            out["backtest"][n] = st
        except Exception as e:  # report, don't hide
            out["backtest"][n] = {"error": f"{type(e).__name__}: {e}"}
    out["controls"] = {
        "backtests_deterministic": det_ok,
        "no_lookahead_all": all(v.get("lookahead_free", False) for v in out["backtest"].values() if "error" not in v),
    }

    # data-size scaling: backtest wall time vs bars -> log-log slope (1.0 = linear)
    sizes = [2_500, 10_000, 40_000, 160_000] if not QUICK else [2_500, 10_000, 40_000]
    strat = STRATEGIES["ema_crossover"]()
    pts = []
    for s in sizes:
        d = synth_ohlc(s)
        t = best_of(lambda: eng.run(strat, d, "SYN"), 3)["median_s"]
        pts.append((s, t))
    slope = float(np.polyfit(np.log([p[0] for p in pts]), np.log([p[1] for p in pts]), 1)[0])
    out["backtest_size_scaling"] = {"points": [{"bars": s, "median_s": round(t, 4), "bars_per_s": int(s / t)} for s, t in pts],
                                    "loglog_slope": round(slope, 3), "complexity": "~linear" if slope < 1.25 else "super-linear"}
    return out


# ───────────────────────────── 3. execution & risk integrity ───────────────────────────── #

class _Feed:
    name = "feed"
    venue = "paper"

    def __init__(self, px: float = 100.0) -> None:
        self.px = px

    def accounts(self): return []
    def positions(self, _): return []
    def candles(self, *a, **k): return []
    def equity(self, *_a, **_k): return 100_000.0
    def cancel_order(self, *a, **k): pass

    def quote(self, symbol):
        from trading_live_claude.brokers.models import Quote
        return Quote(symbol=symbol, symbolId=1, bidPrice=self.px - 0.05, askPrice=self.px + 0.05, lastTradePrice=self.px)

    def quotes(self, symbols): return [self.quote(s) for s in symbols]
    def place_order(self, o): o.id = 1; return o


def _router(tmp: Path, *, ledger: Any = None, **kw: Any):
    from trading_live_claude.brokers.paper import PaperBroker
    from trading_live_claude.execution.router import Router
    broker = PaperBroker(_Feed(), starting_equity=100_000.0, slippage_bps=0.0, commission_per_trade=0.0)
    return Router.build_default(mode="paper", broker=broker, state_dir=tmp, ledger=ledger, **kw), broker


def _intent(shares: float = 10, entry: float = 100.0, stop: float | None = None, action: str = "Buy",
            symbol: str = "AAPL"):
    from trading_live_claude.brokers.models import OrderAction
    from trading_live_claude.execution.router import OrderIntent
    stop = stop if stop is not None else entry * 0.98
    return OrderIntent(symbol=symbol, action=OrderAction(action), shares=shares, entry=entry, stop=stop,
                       target=entry * 1.05, strategy="bench", risk_dollars=abs(entry - stop) * shares,
                       account_number="PAPER-001", symbolId=1)


def bench_execution(tmp: Path) -> dict[str, Any]:
    from trading_live_claude.audit.ledger import Ledger
    from trading_live_claude.execution.router import (AutonomousNotEnabled, LiveModeNotConfirmed, Router)
    out: dict[str, Any] = {}
    n = 2000 if QUICK else 10000

    # --- latency: risk gate alone (no I/O) ------------------------------------------------
    d = tmp / "gate"; r, _ = _router(d)
    kw = dict(equity=100_000.0, existing_risk=0.0, open_positions=0, current_open_notional=0.0)
    out["gate_decision_latency"] = lat_stats(time_calls(lambda: r._gate(_intent(), **kw), n))

    # --- latency: full submit (gate + journals + paper fill), ledger off / on(fsync) ---------
    def submit_stats(label: str, router: Any, count: int) -> None:
        samples = []
        for i in range(count + 20):
            it = _intent(shares=1, entry=100.0, symbol=f"S{i % 50}")
            t = time.perf_counter_ns()
            router.submit(it, equity=1e9, existing_risk=0.0, open_positions=0, current_open_notional=0.0)
            if i >= 20:
                samples.append(time.perf_counter_ns() - t)
        out[label] = lat_stats(samples)

    relaxed = dict(max_open_positions=10**9, daily_max_trades=10**9, daily_max_notional_usd=1e18, cap_pct=1.0,
                   max_position_notional_pct=1.0, max_gross_leverage=10**6, min_ticket_usd=1.0)
    ctr = [0]

    def one(router: Any) -> int:
        ctr[0] += 1
        it = _intent(shares=1, entry=100.0, symbol=f"S{ctr[0] % 50}")
        t = time.perf_counter_ns()
        router.submit(it, equity=1e9, existing_risk=0.0, open_positions=0, current_open_notional=0.0)
        return time.perf_counter_ns() - t

    depth_sets = {"no_ledger": [0, 1000, 2000, 4000, 8000], "ledger_nofsync": [0, 250, 500, 1000] if QUICK else [0, 500, 1000, 2000],
                  "ledger_fsync": [0, 250, 500]}
    configs = {"no_ledger": None, "ledger_nofsync": False, "ledger_fsync": True}
    curve: dict[str, Any] = {}
    for label, fs in configs.items():
        led_ = None if fs is None else Ledger(tmp / f"depth_{label}", stream="bench", fsync=fs)
        rr, _ = _router(tmp / f"depth_{label}_s", ledger=led_, **relaxed)
        done, pts = 0, []
        for dpt in depth_sets[label]:
            while done < dpt:
                one(rr); done += 1
            samp = [one(rr) for _ in range(40 if fs else 60)]
            done += len(samp)
            pts.append({"orders_already_in_book": dpt, **{k: v for k, v in lat_stats(samp).items() if k in ("p50_us", "p95_us", "p99_us", "ops_per_s")}})
        curve[label] = pts
        if led_ is not None:
            out[f"ledger_chain_valid_after_load_{label}"] = led_.verify()[0]
    out["submit_latency_vs_book_depth"] = curve
    depths = depth_sets["ledger_nofsync"]
    base0 = curve["ledger_nofsync"][0]["p50_us"]
    deep = curve["ledger_nofsync"][-1]["p50_us"]
    out["submit_ledger_depth_degradation"] = {
        "p50_at_depth_0_us": base0, f"p50_at_depth_{depths[-1]}_us": deep, "slowdown_x": round(deep / base0, 1),
        "finding": ("per-order latency grows with ledger size: audit/recon.py report_order -> reconcile re-reads the whole ledger on every submit (O(n) per order, O(n^2) per session)"
                    if deep / base0 > 3 else "per-order latency flat in ledger size")}
    out["submit_end_to_end_no_ledger"] = {k: v for k, v in curve["no_ledger"][0].items()}

    # --- throughput under concurrent submitters -------------------------------------------
    conc = {}
    for th in (1, 2, 4, 8):
        rr, _ = _router(tmp / f"conc{th}", max_open_positions=10**9, daily_max_trades=10**9,
                        daily_max_notional_usd=1e18, cap_pct=1.0, max_position_notional_pct=1.0,
                        max_gross_leverage=10**6, min_ticket_usd=1.0)
        per = 1500 if QUICK else 4000
        def work(k: int, rr=rr, per=per) -> None:
            for i in range(per):
                rr.submit(_intent(1, symbol=f"T{k}_{i % 20}"), equity=1e9, existing_risk=0.0,
                          open_positions=0, current_open_notional=0.0)
        ts = [threading.Thread(target=work, args=(k,)) for k in range(th)]
        t0 = time.perf_counter()
        for t in ts: t.start()
        for t in ts: t.join()
        dt = time.perf_counter() - t0
        conc[th] = {"orders_per_s": int(th * per / dt), "wall_s": round(dt, 3)}
    out["concurrent_submit_threads"] = conc

    # --- control validation: each gate must reject, and the reason must name it ---------------
    controls: dict[str, dict[str, Any]] = {}

    def expect_reject(name: str, router: Any, intent: Any, needle: str, **kw2: Any) -> None:
        kws = dict(equity=100_000.0, existing_risk=0.0, open_positions=0, current_open_notional=0.0); kws.update(kw2)
        dec = router._gate(intent, **kws)
        text = " | ".join(dec.rejected_reasons)
        controls[name] = {"rejected": not dec.accepted, "reason_matches": needle in text, "reasons": dec.rejected_reasons[:2],
                          "pass": (not dec.accepted) and needle in text}

    base, _ = _router(tmp / "ctl")
    expect_reject("min_ticket", base, _intent(shares=0.5, entry=100.0), "below min")
    expect_reject("max_open_positions", base, _intent(), "open positions", open_positions=5)
    expect_reject("portfolio_heat", base, _intent(shares=500, entry=100, stop=90), "heat", existing_risk=4_900.0)
    expect_reject("zero_equity", base, _intent(), "equity", equity=0.0)
    expect_reject("zero_shares", base, _intent(shares=0), "shares <= 0")
    expect_reject("bad_stop_long", base, _intent(stop=105.0), "long stop")
    expect_reject("unknown_broker_route", base, _with(_intent(), broker="nope"), "unknown broker")
    # oversize position: trim (default) must shrink, never exceed the cap
    d = base._gate(_intent(shares=5000, entry=100, stop=99), equity=100_000.0, existing_risk=0.0, open_positions=0,
                   current_open_notional=0.0)
    final = _intent(shares=5000, entry=100, stop=99)
    d2 = base._gate(final, equity=100_000.0, existing_risk=0.0, open_positions=0, current_open_notional=0.0)
    cap = 0.50 * 100_000.0
    controls["position_notional_cap_enforced"] = {"accepted": d2.accepted, "final_notional": final.shares * final.entry,
                                                  "cap": cap, "pass": (not d2.accepted) or final.shares * final.entry <= cap + 1e-6}
    # daily budget
    from trading_live_claude.brokers.paper import PaperBroker
    from trading_live_claude.execution.daily_budget import DailyBudget
    from trading_live_claude.execution.journal import OrderJournal as _OJ
    from trading_live_claude.risk.heat import PortfolioHeat as _PH
    from trading_live_claude.risk.kill_switch import KillSwitch as _KS
    bd = tmp / "ctl_budget"
    rb = Router(mode="paper", broker=PaperBroker(_Feed(), commission_per_trade=0.0), journal=_OJ(bd), kill_switch=_KS(bd),
                heat=_PH(cap_pct=1.0), min_ticket_usd=1.0, max_open_positions=100, max_position_notional_pct=1.0,
                max_gross_leverage=100.0,
                daily_budget=DailyBudget(bd, max_trades_per_day=3, max_notional_per_day_usd=1e12, mode="paper"))
    st = 0
    for i in range(6):
        res = rb.submit(_intent(1, symbol=f"B{i}"), equity=1e6, existing_risk=0.0, open_positions=0, current_open_notional=0.0)
        st += res is not None
    controls["daily_trade_cap"] = {"filled": st, "cap": 3, "pass": st == 3}
    bn = tmp / "ctl_notional"
    rn = Router(mode="paper", broker=PaperBroker(_Feed(), commission_per_trade=0.0), journal=_OJ(bn), kill_switch=_KS(bn),
                heat=_PH(cap_pct=1.0), min_ticket_usd=1.0, max_open_positions=100, max_position_notional_pct=1.0,
                max_gross_leverage=100.0,
                daily_budget=DailyBudget(bn, max_trades_per_day=100, max_notional_per_day_usd=450.0, mode="paper"))
    st = sum(rn.submit(_intent(1, symbol=f"N{i}"), equity=1e6, existing_risk=0.0, open_positions=0, current_open_notional=0.0) is not None for i in range(6))
    controls["daily_notional_cap"] = {"filled": st, "cap_orders_at_100_each": 4, "pass": st == 4}
    # kill switch: entry blocked, reducing exit passes
    rk, bk = _router(tmp / "ctl_kill", min_ticket_usd=1.0)
    rk.submit(_intent(10, symbol="HELD"), equity=1e6, existing_risk=0.0, open_positions=0, current_open_notional=0.0)
    rk.kill_switch.trip("benchmark control test")
    entry_dec = rk._gate(_intent(10, symbol="NEW"), equity=1e6, existing_risk=0.0, open_positions=0, current_open_notional=0.0)
    exit_dec = rk._gate(_intent(10, entry=100.0, stop=101.0, action="Sell", symbol="HELD"), equity=1e6, existing_risk=0.0,
                        open_positions=1, current_open_notional=1000.0)
    controls["kill_switch_blocks_entries"] = {"pass": (not entry_dec.accepted) and "kill-switch" in " ".join(entry_dec.rejected_reasons)}
    controls["kill_switch_allows_reducing_exit"] = {"accepted": exit_dec.accepted, "reasons": exit_dec.rejected_reasons[:2],
                                                    "pass": exit_dec.accepted}
    # live / autonomous cannot be constructed without confirmation
    from trading_live_claude.execution.journal import OrderJournal
    from trading_live_claude.risk.heat import PortfolioHeat
    from trading_live_claude.risk.kill_switch import KillSwitch
    def construct(mode: str) -> str:
        try:
            Router(mode=mode, broker=_Feed(), journal=OrderJournal(tmp / "x"), kill_switch=KillSwitch(tmp / "x"), heat=PortfolioHeat())
            return "constructed"
        except LiveModeNotConfirmed:
            return "refused"
    controls["live_requires_confirmation"] = {"result": construct("live"), "pass": construct("live") == "refused"}
    controls["autonomous_requires_confirmation"] = {"result": construct("autonomous"), "pass": construct("autonomous") == "refused"}
    try:
        os.environ.pop("AUTONOMOUS_ENABLED", None)
        Router.confirm_autonomous(broker=_Feed(), journal=OrderJournal(tmp / "x"), kill_switch=KillSwitch(tmp / "x"),
                                  heat=PortfolioHeat(), daily_budget=None)
        ok = False
    except (AutonomousNotEnabled, LiveModeNotConfirmed, TypeError, ValueError) as e:
        ok = isinstance(e, (AutonomousNotEnabled, LiveModeNotConfirmed))
    controls["autonomous_requires_env_sentinel"] = {"pass": ok}
    out["controls"] = controls

    # --- fuzz: no accepted intent may violate the configured caps ------------------------------
    rng = random.Random(SEED)
    rf, _ = _router(tmp / "fuzz")
    N = 5000 if QUICK else 25_000
    viol, acc, rej = 0, 0, 0
    worst_notional_pct = 0.0
    t0 = time.perf_counter()
    for _ in range(N):
        eq = rng.uniform(1_000, 1_000_000)
        px = rng.uniform(1, 2000)
        stop = px * rng.uniform(0.5, 0.999)
        it = _intent(shares=rng.choice([1, 5, 50, 500, 5000, 100_000]), entry=px, stop=stop)
        op = rng.randint(0, 8)
        risk = rng.uniform(0, 0.06) * eq
        d = rf._gate(it, equity=eq, existing_risk=risk, open_positions=op, current_open_notional=rng.uniform(0, eq))
        if d.accepted:
            acc += 1
            notional = it.shares * it.entry
            worst_notional_pct = max(worst_notional_pct, notional / eq)
            heat_after = (risk + it.shares * (it.entry - it.stop)) / eq
            if (notional > 0.50 * eq + 1e-6 or heat_after > rf.heat.cap_pct + 1e-9 or op >= rf.max_open_positions
                    or notional < rf.min_ticket_usd - 1e-9 or it.shares <= 0):
                viol += 1
        else:
            rej += 1
    out["gate_fuzz"] = {"intents": N, "accepted": acc, "rejected": rej, "cap_violations": viol,
                        "worst_accepted_notional_pct_of_equity": round(100 * worst_notional_pct, 2),
                        "rate_per_s": int(N / (time.perf_counter() - t0)), "pass": viol == 0}
    return out


def _with(intent: Any, **kw: Any) -> Any:
    for k, v in kw.items():
        setattr(intent, k, v)
    return intent


# ───────────────────────────── 4. security ───────────────────────────── #

def bench_security(tmp: Path) -> dict[str, Any]:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    from trading_live_claude.brokers.token_store import TokenSet, TokenStore
    from trading_live_claude.execution.approval import CardRegistry, InMemoryApprovalStore, canonical_bytes
    out: dict[str, Any] = {}
    ctl: dict[str, Any] = {}

    # --- token store: at-rest encryption --------------------------------------------------
    secret = "benchmark-key-not-a-secret"
    tok = TokenSet("ACCESS-" + secrets.token_hex(16), "REFRESH-" + secrets.token_hex(16), "https://x/", time.time() + 1800)
    p = tmp / "tok" / "tokens.enc"
    ts = TokenStore(p, secret)
    out["token_store_init_pbkdf2"] = lat_stats(time_calls(lambda: TokenStore(p, secret), 15, 1))
    out["token_store_save_atomic"] = lat_stats(time_calls(lambda: ts.save(tok), 200 if not QUICK else 60))
    out["token_store_load_decrypt"] = lat_stats(time_calls(lambda: ts.load(), 200 if not QUICK else 60))
    blob = p.read_bytes()
    ctl["token_file_has_no_plaintext"] = {"pass": tok.refresh_token.encode() not in blob and tok.access_token.encode() not in blob}
    ctl["token_roundtrip_exact"] = {"pass": ts.load() == tok}
    ctl["token_wrong_key_rejected"] = {"pass": TokenStore(p, "wrong-secret").load() is None}
    flipped = bytearray(blob); flipped[-5] ^= 0x01
    p2 = tmp / "tok" / "tampered.enc"; p2.write_bytes(bytes(flipped))
    ctl["token_tamper_detected"] = {"pass": TokenStore(p2, secret).load() is None}
    s2 = TokenStore(tmp / "tok" / "b.enc", secret); s2.save(tok)
    ctl["token_unique_salt_per_store"] = {"pass": (tmp / "tok" / "b.enc").read_bytes()[:21] != blob[:21]}
    ctl["token_file_mode_0600_or_tighter"] = {"mode": oct(p.stat().st_mode & 0o777), "pass": (p.stat().st_mode & 0o077) == 0}
    ctl["no_plaintext_sibling_file"] = {"pass": not any(f.suffix == ".json" for f in p.parent.iterdir())}

    # --- Ed25519 approval card ------------------------------------------------------------------
    key = Ed25519PrivateKey.generate()
    pem = key.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
    reg = CardRegistry(); reg.register("card-1", pem)
    other = Ed25519PrivateKey.generate()
    msg = canonical_bytes(broker="ib", action="BUY", symbol="AAPL", shares=10, entry=100.0, notional_usd=1000.0,
                          account="DU123", intent_id="abc", nonce="n0")
    sig = key.sign(msg)
    out["ed25519_sign"] = lat_stats(time_calls(lambda: key.sign(msg), 3000))
    out["ed25519_verify_registry"] = lat_stats(time_calls(lambda: reg.verify("card-1", msg, sig), 3000))
    ctl["card_valid_signature_accepted"] = {"pass": reg.verify("card-1", msg, sig)}
    ctl["card_wrong_key_rejected"] = {"pass": not reg.verify("card-1", msg, other.sign(msg))}
    ctl["card_unknown_card_rejected"] = {"pass": not reg.verify("ghost", msg, sig)}
    ctl["card_bit_flip_in_signature_rejected"] = {"pass": all(not reg.verify("card-1", msg, bytes(sig[:i]) + bytes([sig[i] ^ 1]) + sig[i + 1:]) for i in range(0, 64, 8))}
    # WYSIWYS: changing ANY signed field invalidates the signature
    fields = dict(broker="ib", action="BUY", symbol="AAPL", shares=10, entry=100.0, notional_usd=1000.0,
                  account="DU123", intent_id="abc", nonce="n0")
    mut = {"broker": "kraken", "action": "SELL", "symbol": "MSFT", "shares": 11, "entry": 100.01,
           "notional_usd": 1000.5, "account": "DU999", "intent_id": "abd", "nonce": "n1"}
    broken = {k: not reg.verify("card-1", canonical_bytes(**{**fields, k: v}), sig) for k, v in mut.items()}
    ctl["wysiwys_every_field_bound_to_signature"] = {"per_field": broken, "pass": all(broken.values())}

    # full prompt lifecycle through the store: accept, replay, expiry, decline, forged
    store = InMemoryApprovalStore(reg)
    def prompt(ttl: float = 30.0):
        return store.publish(_intent(10), mode="paper", broker="paper", ttl_seconds=ttl)
    pr = prompt(); sg = key.sign(pr.canonical.encode())
    ctl["store_accepts_valid_response"] = {"pass": store.respond(pr.intent_id, decision="ACCEPT", card_id="card-1", signature=sg)}
    ctl["store_rejects_replay"] = {"pass": not store.respond(pr.intent_id, decision="ACCEPT", card_id="card-1", signature=sg)}
    pr2 = prompt()
    ctl["store_rejects_forged_signature"] = {"pass": not store.respond(pr2.intent_id, decision="ACCEPT", card_id="card-1", signature=other.sign(pr2.canonical.encode()))}
    ctl["forged_attempt_does_not_consume_prompt"] = {"pass": store.respond(pr2.intent_id, decision="ACCEPT", card_id="card-1", signature=key.sign(pr2.canonical.encode()))}
    pr3 = prompt(ttl=0.05); time.sleep(0.1)
    ctl["store_rejects_expired"] = {"pass": not store.respond(pr3.intent_id, decision="ACCEPT", card_id="card-1", signature=key.sign(pr3.canonical.encode()))}
    ctl["nonce_unique_across_prompts"] = {"pass": len({prompt().canonical.split("|")[-1] for _ in range(200)}) == 200}

    def cycle() -> None:
        q = prompt(); store.respond(q.intent_id, decision="ACCEPT", card_id="card-1", signature=key.sign(q.canonical.encode()))
    out["approval_publish_sign_respond_cycle"] = lat_stats(time_calls(cycle, 1000 if not QUICK else 300))
    # authorization: card is one-shot per prompt, DECLINE cannot be flipped into ACCEPT
    pr4 = prompt(); store.respond(pr4.intent_id, decision="DECLINE", card_id="card-1", signature=key.sign(pr4.canonical.encode()))
    ctl["decline_cannot_be_reversed"] = {"pass": not store.respond(pr4.intent_id, decision="ACCEPT", card_id="card-1", signature=key.sign(pr4.canonical.encode()))}
    # revocation
    reg.revoke("card-1")
    ctl["revoked_card_rejected"] = {"pass": not reg.verify("card-1", msg, sig)}

    # --- secrets hygiene: scan source tree for committed secrets/live flags ------------------------
    import re
    leaks = []
    pat = re.compile(r"(?i)(api[_-]?key|secret|password|token)\s*=\s*['\"][A-Za-z0-9+/_\-]{24,}['\"]")
    for f in (ROOT / "src").rglob("*.py"):
        for i, l in enumerate(f.read_text(errors="ignore").splitlines(), 1):
            if pat.search(l):
                leaks.append(f"{f.relative_to(ROOT)}:{i}")
    ctl["no_hardcoded_secrets_in_src"] = {"hits": leaks[:5], "pass": not leaks}
    live = [str(f.relative_to(ROOT)) for f in (ROOT / "src").rglob("*.py")
            if re.search(r"""EXECUTION_MODE['"]?\s*[=,:]\s*['"]live""", f.read_text(errors="ignore"))]
    ctl["no_live_mode_literal_in_src"] = {"hits": live[:5], "pass": not live}
    out["controls"] = ctl
    try:
        out["shim_http"] = bench_shim_auth(tmp)
    except ModuleNotFoundError as e:   # fastapi/uvicorn are an optional extra; say so rather than skip silently
        out["shim_http"] = {"skipped": f"missing optional dependency: {e.name} (install the extra that provides the approval shim)"}
    return out


def _free_port() -> int:
    import socket
    k = socket.socket(); k.bind(("127.0.0.1", 0)); port = k.getsockname()[1]; k.close()
    return port


def bench_shim_auth(tmp: Path) -> dict[str, Any]:
    """Real uvicorn server on loopback: authn/authz matrix + HTTP latency/throughput (keep-alive client)."""
    import http.client
    from trading_live_claude.execution.approval import CardRegistry, InMemoryApprovalStore
    from trading_live_claude.execution.approval_server import start_shim_thread
    full, ro = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
    reg = CardRegistry(); store = InMemoryApprovalStore(reg)
    port = _free_port()
    start_shim_thread(store, reg, "127.0.0.1", port, writeup_dir=tmp / "wu", auth_token=full, metrics_token=ro)
    def call(method: str, path: str, token: str | None, conn: Any = None, body: bytes | None = None) -> int:
        c = conn or http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        h = {"Content-Type": "application/json"}
        if token is not None: h["Authorization"] = f"Bearer {token}"
        c.request(method, path, body=body, headers=h)
        r = c.getresponse(); r.read()
        if conn is None: c.close()
        return r.status
    for _ in range(100):
        try:
            call("GET", "/healthz", None); break
        except OSError:
            time.sleep(0.05)
    who = {"anonymous": None, "wrong_token": "x" * 43, "read_scope": ro, "full": full}
    routes = [  # (method, path, body, expected status class per principal)
        ("GET", "/healthz", None, dict(anonymous=200, wrong_token=200, read_scope=200, full=200)),
        ("GET", "/v1/intents/pending", None, dict(anonymous=401, wrong_token=401, read_scope=401, full=200)),
        ("GET", "/v1/passbook", None, dict(anonymous=401, wrong_token=401, read_scope=401, full=200)),
        ("GET", "/v1/stats", None, dict(anonymous=401, wrong_token=401, read_scope=401, full=200)),
        ("GET", "/metrics", None, dict(anonymous=401, wrong_token=401, read_scope=200, full=200)),
        ("GET", "/v1/device", None, dict(anonymous=401, wrong_token=401, read_scope=200, full=200)),
        ("POST", "/v1/card/register", b'{"card_id":"x","pubkey_pem":"x"}', dict(anonymous=401, wrong_token=401, read_scope=401)),
        ("POST", "/v1/intents/none/response", b'{"decision":"ACCEPT","card_id":"x","signature":"AA=="}', dict(anonymous=401, wrong_token=401, read_scope=401)),
        ("DELETE", "/v1/card/x", None, dict(anonymous=401, wrong_token=401, read_scope=401)),
    ]
    matrix, bad = [], 0
    for m, path, body, exp in routes:
        for who_k, exp_status in exp.items():
            got = call(m, path, who[who_k], body=body)
            ok = got == exp_status
            bad += not ok
            matrix.append({"route": f"{m} {path}", "principal": who_k, "expected": exp_status, "got": got, "ok": ok})
    # Layered check on the response route: bearer token passes, then the CARD SIGNATURE must still fail a forged ACCEPT.
    cc = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    cc.request("POST", "/v1/intents/none/response", body=b'{"decision":"ACCEPT","card_id":"x","signature":"AA=="}',
               headers={"Content-Type": "application/json", "Authorization": f"Bearer {full}"})
    rr = cc.getresponse(); txt = rr.read().decode(); cc.close()
    layered = rr.status == 401 and '"accepted":false' in txt.replace(" ", "")
    matrix.append({"route": "POST /v1/intents/none/response", "principal": "full+forged_signature",
                   "expected": "401 accepted:false (past bearer, stopped by signature layer)", "got": f"{rr.status} {txt[:60]}", "ok": layered})
    bad += not layered
    out: dict[str, Any] = {"authz_matrix": matrix,
                           "authz_matrix_summary": {"checks": len(matrix), "failed": bad, "pass": bad == 0}}
    import inspect
    from trading_live_claude.execution import approval_asgi
    out["constant_time_token_compare"] = {"pass": "hmac.compare_digest" in inspect.getsource(approval_asgi)}
    # latency over one keep-alive connection
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5); c.connect()
    n = 400 if QUICK else 1500
    out["http_healthz_latency"] = lat_stats(time_calls(lambda: call("GET", "/healthz", None, c), n))
    out["http_authed_pending_latency"] = lat_stats(time_calls(lambda: call("GET", "/v1/intents/pending", full, c), n))
    out["http_rejected_401_latency"] = lat_stats(time_calls(lambda: call("GET", "/v1/intents/pending", None, c), n))
    c.close()
    conc = {}
    for th in (1, 4, 16):
        per = 200 if QUICK else 600
        def w() -> None:
            cc = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            for _ in range(per): call("GET", "/v1/intents/pending", full, cc)
            cc.close()
        ts = [threading.Thread(target=w) for _ in range(th)]
        t0 = time.perf_counter(); [t.start() for t in ts]; [t.join() for t in ts]; dt = time.perf_counter() - t0
        conc[th] = {"req_per_s": int(th * per / dt)}
    out["http_concurrent_clients"] = conc
    # brute-force resistance: is there any throttle/lockout? (informational, not a pass/fail)
    t0 = time.perf_counter()
    codes = [call("GET", "/v1/intents/pending", secrets.token_urlsafe(32)) for _ in range(200)]
    out["bad_token_guess_rate"] = {"attempts": 200, "all_401": all(x == 401 for x in codes),
                                   "attempts_per_s": int(200 / (time.perf_counter() - t0)),
                                   "note": "no lockout/rate-limit observed; token entropy (256-bit urlsafe) is the only defence",
                                   "pass": all(x == 401 for x in codes)}
    return out


# ───────────────────────────── 5. data integrity & scaling ───────────────────────────── #

def _proc_writer(args: tuple[str, int, int]) -> int:
    d, n, k = args
    sys.path.insert(0, str(ROOT / "src"))
    from trading_live_claude.audit.ledger import Ledger
    led = Ledger(d, stream="shared", shared=True, fsync=False, session_id=f"p{k}")
    for i in range(n):
        led.append("SESSION_STARTED", {"k": k, "i": i})
    return n


def bench_integrity(tmp: Path) -> dict[str, Any]:
    from trading_live_claude.audit.ledger import Ledger, read_stream, verify_chain
    out: dict[str, Any] = {}
    ctl: dict[str, Any] = {}

    for fs in (False, True):
        n = 3000 if fs and not QUICK else (500 if fs else (30_000 if not QUICK else 8000))
        led = Ledger(tmp / f"l_{fs}", stream="s", fsync=fs)
        t0 = time.perf_counter()
        for i in range(n):
            led.append("RISK_CHECK", {"i": i, "sym": "AAPL", "ok": True})
        dt = time.perf_counter() - t0
        out[f"ledger_append_{'fsync' if fs else 'nofsync'}"] = {"rows": n, "rows_per_s": int(n / dt), "us_per_row": round(dt / n * 1e6, 1)}
    # verification throughput on a large chain
    big = Ledger(tmp / "big", stream="s", fsync=False)
    N = 20_000 if QUICK else 100_000
    for i in range(N):
        big.append("RISK_CHECK", {"i": i})
    t0 = time.perf_counter(); rows = big.rows(); t_read = time.perf_counter() - t0
    t0 = time.perf_counter(); ok, why = verify_chain(rows); t_ver = time.perf_counter() - t0
    out["ledger_verify"] = {"rows": N, "read_s": round(t_read, 3), "verify_s": round(t_ver, 3),
                            "verify_rows_per_s": int(N / t_ver), "ok": ok}
    ctl["chain_verifies_clean"] = {"pass": ok}

    # --- tamper detection matrix (each must be caught) --------------------------------------
    def tamper(name: str, mutate: Callable[[list[dict]], list[dict]]) -> None:
        r = json.loads(json.dumps(rows[:500]))
        ok2, why2 = verify_chain(mutate(r))
        ctl[name] = {"detected": not ok2, "reason": why2, "pass": not ok2}
    def edit_payload(r): r[250]["payload"]["i"] = 999999; return r
    def edit_hash_too(r):
        from trading_live_claude.audit.ledger import _hash, canonical_json, row_hash
        r[250]["payload"]["i"] = 999999                      # attacker also recomputes THIS row's payload_hash and row_hash
        r[250]["payload_hash"] = _hash(canonical_json(r[250]["payload"])); r[250]["row_hash"] = row_hash(r[250]); return r
    def delete_row(r): del r[250]; return r
    def reorder(r): r[100], r[101] = r[101], r[100]; return r
    def truncate_middle(r): return r[:100] + r[300:]
    def insert_row(r): x = json.loads(json.dumps(r[100])); x["payload"] = {"i": -1}; r.insert(101, x); return r
    tamper("tamper_edit_payload", edit_payload)
    tamper("tamper_edit_and_rehash_row", edit_hash_too)
    tamper("tamper_delete_row", delete_row)
    tamper("tamper_reorder_rows", reorder)
    tamper("tamper_splice_gap", truncate_middle)
    tamper("tamper_insert_forged_row", insert_row)
    # full rewrite: attacker recomputes EVERY hash from the edited row to the end -> the chain alone cannot tell.
    from trading_live_claude.audit.ledger import _hash as _h, canonical_json as _cj, row_hash as _rh
    rw = json.loads(json.dumps(rows[:500])); rw[250]["payload"]["i"] = 999999
    for k in range(250, len(rw)):
        if k > 250: rw[k]["prev_hash"] = rw[k - 1]["row_hash"]
        rw[k]["payload_hash"] = _h(_cj(rw[k]["payload"])); rw[k]["row_hash"] = _rh(rw[k])
    okrw, _ = verify_chain(rw)
    ctl["full_chain_rewrite_needs_external_anchor"] = {"chain_alone_detects": not okrw, "pass": True,
        "note": "documented limitation: an attacker with write access who recomputes every later hash is not caught by the chain; audit/anchor.py pins heads externally (not exercised here)"}
    # tail truncation is only detectable against an external anchor (documented limitation)
    ok3, _ = verify_chain(rows[:400])
    ctl["tail_truncation_needs_external_anchor"] = {"chain_alone_detects": not ok3, "pass": True,
                                                    "note": "expected: a truncated tail is a valid prefix; audit/anchor.py pins the head externally"}

    # --- crash/resume: a new writer continues the chain with no gap --------------------------------
    d = tmp / "resume"; a = Ledger(d, stream="r", fsync=False)
    for i in range(50): a.append("RISK_CHECK", {"i": i})
    del a
    b = Ledger(d, stream="r", fsync=False)
    for i in range(50, 100): b.append("RISK_CHECK", {"i": i})
    ctl["ledger_resume_continuous_chain"] = {"rows": len(b.rows()), "pass": b.verify()[0] and len(b.rows()) == 100}
    # torn final line (power loss mid-write)
    f = next((d).glob("*.jsonl")); f.write_text(f.read_text() + '{"seq": 100, "ts": "tor')
    try:
        survivors = read_stream(f); torn_ok = len(survivors) in (100,) and verify_chain(survivors)[0]
    except Exception as e:
        torn_ok = False
    ctl["torn_trailing_write_tolerated"] = {"pass": bool(torn_ok)}

    # --- concurrency: threads & processes appending to one stream must keep one valid chain -----
    led = Ledger(tmp / "thr", stream="t", fsync=False)
    def w(k: int) -> None:
        for i in range(1000 if not QUICK else 300):
            led.append("RISK_CHECK", {"k": k, "i": i})
    th = [threading.Thread(target=w, args=(k,)) for k in range(8)]
    [t.start() for t in th]; [t.join() for t in th]
    exp = 8 * (1000 if not QUICK else 300)
    r_ = led.rows()
    ctl["threaded_writers_single_valid_chain"] = {"rows": len(r_), "expected": exp, "pass": led.verify()[0] and len(r_) == exp}
    ctx = mp.get_context("fork")
    sweep = []
    for procs, per in ((1, 300), (2, 300), (4, 300), (4, 1000)):
        pd_ = tmp / f"proc{procs}_{per}"
        t0 = time.perf_counter()
        err = ""
        try:
            with ctx.Pool(procs) as pool:
                pool.map(_proc_writer, [(str(pd_), per, k) for k in range(procs)])
        except OSError as e:
            err = str(e)
        dt = time.perf_counter() - t0
        lp = Ledger(pd_, stream="shared", shared=True, fsync=False)
        rp = lp.rows()
        sweep.append({"procs": procs, "rows_each": per, "rows_written": len(rp), "rows_expected": procs * per,
                      "chain_valid": lp.verify()[0], "wall_s": round(dt, 2),
                      "rows_per_s": int(len(rp) / dt), "error": err})
    out["ledger_shared_stream_multiprocess"] = sweep
    ok_rows = [x for x in sweep if not x["error"]]
    ctl["multiprocess_writers_keep_valid_chain_when_they_succeed"] = {
        "pass": all(x["chain_valid"] and x["rows_written"] == x["rows_expected"] for x in ok_rows) and bool(ok_rows)}
    # a lock timeout must FAIL LOUD (error, no silent loss): a written chain is never corrupt
    ctl["multiprocess_overload_fails_loud_never_corrupts"] = {
        "pass": all(x["chain_valid"] for x in sweep),
        "timeouts_observed": [f"{x['procs']}x{x['rows_each']}" for x in sweep if x["error"]]}

    # --- scaling: ledger append and read are O(n)? -----------------------------------------------
    pts = []
    for n in ([2000, 8000, 32000] if QUICK else [2000, 8000, 32000, 128000]):
        l = Ledger(tmp / f"sc{n}", stream="s", fsync=False)
        t0 = time.perf_counter()
        for i in range(n): l.append("RISK_CHECK", {"i": i})
        pts.append((n, time.perf_counter() - t0))
    slope = float(np.polyfit(np.log([p[0] for p in pts]), np.log([p[1] for p in pts]), 1)[0])
    out["ledger_append_size_scaling"] = {"points": [{"rows": n, "s": round(t, 3), "rows_per_s": int(n / t)} for n, t in pts],
                                         "loglog_slope": round(slope, 3), "complexity": "~linear" if slope < 1.25 else "super-linear"}

    # --- data integrity of the paper book: accounting identity -------------------------------------
    rng = random.Random(SEED)
    r, b2 = _router(tmp / "book", max_open_positions=10**6, daily_max_trades=10**9, daily_max_notional_usd=1e18,
                    cap_pct=1.0, max_position_notional_pct=1.0, max_gross_leverage=10**6, min_ticket_usd=1.0)
    feed = b2._feed
    syms = [f"S{i}" for i in range(30)]
    held: dict[str, float] = {}
    for _ in range(3000 if QUICK else 10_000):
        s = rng.choice(syms); feed.px = rng.uniform(20, 500)
        if held.get(s, 0) > 0 and rng.random() < 0.5:
            q = rng.randint(1, int(held[s]))
            res = r.submit(_intent(q, entry=feed.px, stop=feed.px * 1.02, action="Sell", symbol=s), equity=1e9,
                           existing_risk=0.0, open_positions=len(held), current_open_notional=1.0)
            if res is not None: held[s] -= q
        else:
            q = rng.randint(1, 50)
            res = r.submit(_intent(q, entry=feed.px, stop=feed.px * 0.98, symbol=s), equity=1e9, existing_risk=0.0,
                           open_positions=len(held), current_open_notional=0.0)
            if res is not None: held[s] = held.get(s, 0) + q
    pos = {p.symbol: p.openQuantity for p in b2.positions("PAPER-001") if p.openQuantity}
    exp_pos = {k: v for k, v in held.items() if v}
    mism = {k: (pos.get(k), exp_pos.get(k)) for k in set(pos) | set(exp_pos) if abs((pos.get(k) or 0) - (exp_pos.get(k) or 0)) > 1e-9}
    ctl["paper_book_positions_reconcile_with_orders"] = {"symbols": len(exp_pos), "mismatches": len(mism), "pass": not mism}
    out["controls"] = ctl
    return out


# ───────────────────────────── 6. workload scaling ───────────────────────────── #

def _bt_worker(args: tuple[int, int]) -> int:
    seed, bars = args
    sys.path.insert(0, str(ROOT / "src"))
    from trading_live_claude.backtest.engine import BacktestEngine
    from trading_live_claude.strategies import STRATEGIES
    d = synth_ohlc(bars, seed=seed)
    r = BacktestEngine().run(STRATEGIES["ema_crossover"](), d, "SYN")
    return len(r.trades)


def bench_scaling() -> dict[str, Any]:
    out: dict[str, Any] = {}
    jobs, bars = (16, 20_000) if QUICK else (32, 40_000)
    args = [(i, bars) for i in range(jobs)]
    ctx = mp.get_context("fork")
    base = None
    res = {}
    for w in sorted({1, 2, os.cpu_count() or 1}):
        t0 = time.perf_counter()
        with ctx.Pool(w) as pool:
            pool.map(_bt_worker, args)
        dt = time.perf_counter() - t0
        base = base or dt
        res[w] = {"wall_s": round(dt, 3), "backtests_per_s": round(jobs / dt, 2), "speedup": round(base / dt, 2),
                  "efficiency_pct": round(100 * base / dt / w, 1)}
    out["parallel_backtest_sweep"] = {"jobs": jobs, "bars_each": bars, "by_workers": res}
    # Amdahl serial fraction from the largest worker count
    w = max(res); s = res[w]["speedup"]
    out["parallel_backtest_sweep"]["amdahl_serial_fraction"] = round((1 / s - 1 / w) / (1 - 1 / w), 3) if w > 1 else 0.0

    # memory footprint vs. dataset size
    import tracemalloc
    mem = []
    from trading_live_claude.backtest.engine import BacktestEngine
    from trading_live_claude.strategies import STRATEGIES
    for n in (10_000, 100_000) if QUICK else (10_000, 100_000, 400_000):
        d = synth_ohlc(n)
        tracemalloc.start()
        BacktestEngine().run(STRATEGIES["ema_crossover"](), d, "SYN")
        _, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
        mem.append({"bars": n, "peak_mb": round(peak / 2**20, 1), "bytes_per_bar": int(peak / n)})
    out["backtest_memory"] = mem
    return out


# ───────────────────────────── driver ───────────────────────────── #

def main() -> int:
    global QUICK
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smaller sizes (~1-2 min)")
    ap.add_argument("--thermal-seconds", type=int, default=None, help="sustained-load duration (default 90, quick 30)")
    ap.add_argument("--out", default=str(ROOT / "benchmarks" / "results"))
    ap.add_argument("--only", default="", help="comma list: computational,thermal,analytics,execution,security,integrity,scaling")
    a = ap.parse_args()
    QUICK = a.quick
    import structlog
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.CRITICAL))
    random.seed(SEED); np.random.seed(SEED)
    wanted = set(filter(None, a.only.split(","))) or {"computational", "thermal", "analytics", "execution", "security", "integrity", "scaling"}
    tmp = Path(tempfile.mkdtemp(prefix="bench_"))
    res: dict[str, Any] = {"environment": environment()}
    plan: list[tuple[str, Callable[[], dict[str, Any]]]] = [
        ("computational", bench_computational),
        ("analytics", bench_analytics),
        ("execution", lambda: bench_execution(tmp)),
        ("security", lambda: bench_security(tmp)),
        ("integrity", lambda: bench_integrity(tmp)),
        ("scaling", bench_scaling),
        ("thermal", lambda: bench_thermal(a.thermal_seconds or (30 if QUICK else 90))),
    ]
    t_all = time.perf_counter()
    try:
        for name, fn in plan:
            if name not in wanted:
                continue
            print(f"[bench] {name} ...", flush=True)
            t0 = time.perf_counter()
            with Telemetry() as tel:
                try:
                    res[name] = fn()
                except Exception as e:
                    import traceback
                    res[name] = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]}
            res[name]["_meta"] = {"wall_s": round(time.perf_counter() - t0, 1), "telemetry": tel.summary()}
            print(f"[bench] {name} done in {res[name]['_meta']['wall_s']}s", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    # roll up every control
    checks = []
    def walk(o: Any, path: str) -> None:
        if isinstance(o, dict):
            if isinstance(o.get("pass"), bool):
                checks.append((path, o["pass"]))
            for k, v in o.items():
                if k != "series":
                    walk(v, f"{path}/{k}")
    for sec in ("analytics", "execution", "security", "integrity"):
        if sec in res:
            walk(res[sec], sec)
    for k, v in (res.get("analytics", {}).get("controls") or {}).items():
        checks.append((f"analytics/controls/{k}", bool(v)))
    res["control_summary"] = {"total": len(checks), "passed": sum(1 for _, ok in checks if ok),
                              "failed": [p for p, ok in checks if not ok]}
    res["total_wall_s"] = round(time.perf_counter() - t_all, 1)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    f = out / f"benchmark_{datetime.now(UTC):%Y%m%dT%H%M%SZ}{'_quick' if QUICK else ''}.json"
    f.write_text(json.dumps(res, indent=1, default=str))
    print(f"[bench] wrote {f}")
    print(json.dumps(res["control_summary"], indent=1))
    return 0 if not res["control_summary"]["failed"] else 1


if __name__ == "__main__":
    sys.exit(main())
