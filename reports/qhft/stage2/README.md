# Quantum state network, stage 2: RUN 2026-11-28. Every pre-registered test FAILS

**Status:**
- **Protocol frozen** 2026-11-28T08:49:01Z, before any stage-2 data: prereg `755e3d6f…`, spec `974b5b54…`,
  14 code files bound in `FROZEN.json`.
- **Data** fetched afterwards (`results/fred_hashes.txt`).
- **Run once**, 19:26:54–19:55:11Z (`results/run_stage2.txt`).
- **Data:** 329 weeks (2020-04-09 to 2026-11-18), 225 evaluated, scored on the 7 non-SPX assets.
- **Validity:** every atom finite, and the run cut at week 200 reproduced all 97 overlapping weeks for every model.

| Test | Mean log-loss difference (nats per asset-week) | Interval | Verdict |
|---|---|---|---|
| **P1** field equations, learned couplings, minus B | +0.0200 | [+0.0016, +0.0412] at 97.5% | **FAIL**, worse than B |
| **P2** 8-qubit quantum, learned couplings, minus B | +0.0240 | [+0.0039, +0.0458] at 97.5% | **FAIL**, worse than B |
| **S1** complementarity minus unconstrained (joint) | +0.0000 | [−0.0004, +0.0004] at 95% | **FAIL**, no effect (moved 2.0% of asset-weeks) |
| **S2** Christoffersen–Diebold minus base rate | −0.0007 | [−0.0039, +0.0025] at 95% | **FAIL**, no effect |

**What the diagnostics say** (95%; they change no verdict):
- **The loss comes from the atom level, not from coupling.**
  - `uncoupled - B` = +0.0172 [+0.0025, +0.0330]: shared weights over ten atoms lose to B's per-asset
    model on two atoms.
  - `field - uncoupled` = +0.0028 [−0.0091, +0.0143]: learned coupling neither helps nor hurts measurably.
- **No quantum advantage.** `quantum - field` = +0.0040 [−0.0038, +0.0115]. All 8 quantum refits
  stopped at the 200-iteration cap; the field refits all converged.
- **The composite only tied.** `composite - B` = −0.0017 [−0.0073, +0.0042]. The final pool weights
  were B 0.65, quantum 0.20, uncoupled 0.16, field 0.00.
- **Direction is not forecastable from these atoms.** `dir_logit - base` = +0.0048 [−0.0019, +0.0123].
- **The test was well powered.** The cross-asset correlation of loss differences was +0.03, so the
  seven assets were close to independent evidence. The population was large enough; the effect was
  absent, and the intervals sit on the wrong side of zero.
- **Post-hoc only, not a finding.** `uncoupled` beat B on EURUSD (0.962 vs 0.992) and USDJPY
  (0.909 vs 0.967). Those are the assets where B's `vol_premium` is a GJR-vs-GJR gap. Any use of
  this needs fresh data and a new pre-registration.

- **The code** is in `src/trading_live_claude/quantum/`, with 49 tests.
- Nothing here touches the Router or any broker.

## What was built, and the validity test behind each piece

| Layer | Module | Validity evidence |
|---|---|---|
| Exact simulator (Schrödinger dynamics, superposition) | `statevector.py` | Matches Qiskit to fidelity 1 - 1e-10 at 2, 5 and 8 qubits. Encoding is exact. Energy is conserved to 1e-9. A Z-only H leaves probabilities unchanged |
| Qiskit circuit (optional `quantum` extra) | `qiskit_bridge.py` | The Trotter circuit converges to the exact evolution as steps grow |
| Field equations | `field.py` | Unique under `‖J‖₂ < 1`, refused above it (F1 found two solutions at 1.5). The implicit-differentiation gradient matches finite differences. The Bloch field limit is exact at J = 0 and within 5e-3 at \|J\| = 0.1 |
| Uncertainty relations | `uncertainty.py` | The reachable set equals the projected Bloch ball. The Maassen-Uffink bound holds on 50k random states. Christoffersen-Diebold limits hold |
| Two-level network (atoms → asset fields → learned couplings) | `network.py` | Exact gradients. A planted spillover is recovered and helps out of sample; null panels learn none. Learned J stays contractive. The quantum arm reduces to the uncoupled family at J = 0 |
| Concurrent panel walk-forward and scoring | `panel.py` | No lookahead (truncation). Concurrent results equal serial ones bit for bit. The week-clustered bootstrap covers zero and widens with cross-asset correlation |
| Composite decision | `composite.py` | Weights lie on the simplex, and the pool does no harm |
| BSM_Spectral atoms and panel loader | `atoms.py` | Point-in-time on BSM's own synthetic market; builds a weekly panel from FRED-style CSVs |
| Fingerprints ("encode state as cryptography") | `fingerprint.py` | Deterministic and content-sensitive. They bind the spec, the inputs and the frozen protocol |

## Experiments run before building (`results/`)

**Uncertainty relations** (`validity/v_uncertainty_field.py`, `results/v_uncertainty_field.txt`; exploratory, on the stage-1 S&P data):
- The complementarity bound holds. With no direction view it caps volatility confidence at sin φ,
  and full volatility confidence forces a direction lean of cos φ.
- On S&P weeks, φ ≈ 143° (ρ = −0.80). Honest forecasts break the constraint in only 1% of weeks.
- A single qubit cannot hold the observed −0.30 correlation between direction and vol-up outcomes;
  it holds the marginals only.
- Christoffersen–Diebold was slightly worse than the base rate (0.6850 vs 0.6808).

**Your population hypothesis** (`power_population.py`, `results/power_population.txt`): significance
amplifies with more concurrent assets only for a real effect, and only as far as the assets are
independent.

| Case | Pass rate, 1 → 16 assets |
|---|---|
| Real gain, independent assets | 9% → 53% |
| Real gain, assets correlated at ρ = 0.5 | 6% → 14% |
| Real gain, assets correlated at ρ = 0.9 | about 10% |
| No effect | 2–4% at any N |
| Real loss | 0% at any N |

The real machinery detects planted spillover 8/8 at 2, 4 and 8 assets, with 0/8 false passes.

## The data session (as run)

```bash
reports/qhft/stage2/fetch_stage2.sh /tmp/fred2             # 1. fetch (frozen already; refuses otherwise)
.venv/bin/python -m pytest -q tests/test_quantum_*.py      # 2. validity tests
.venv/bin/python reports/qhft/stage2/run_stage2.py /tmp/fred2 --workers 8   # 3. the one run, ~25 min, checks validity first
```

Setup: `uv sync --extra dev --extra quant --extra quantum`. The FRED host must be reachable: this
session's "FRM-Claude market data" environment allows it.
