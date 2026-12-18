# Field models, Step 3: graph curvature. Pre-registration (DRAFT, not frozen)

Status: **DRAFT.** Not frozen and not run. The user chose (2026-12-18): build now, run later on unseen
bars; Forman-Ricci first, Ollivier-Ricci built beside it to take over later; a two-sided test; the real
forecaster B as the baseline; B's tercile framing kept. Freezing needs the items under "Open" settled
and committed before any look.

Code: `src/trading_live_claude/analysis/graph_curvature.py`, `tests/test_graph_curvature.py`.
Research only. Nothing here places, sizes or gates an order; the Router and runners never import it.

## Question

Does a change in the asset graph's edge curvature predict the change in cross-cluster correlation over
the next 20 bars, beyond forecaster B's inputs and the current level? Either direction counts (two-sided).

## Design as built

- Graph each decision bar (every 5 bars): trailing 63-bar correlation, market mode removed, positive part.
- Curvature: Forman-Ricci (primary); Ollivier-Ricci, alpha 0.5, weights quantised to 0.01 (later stage).
- Clusters: sign of the training graph's Fiedler vector. Target: next-20-bar minus trailing-20-bar mean
  cross-cluster correlation, in training terciles.
- Baseline: B's own two inputs, basket means of `gjr_vol` and `vol_premium` (the GJR stand-in, as
  `quantum.atoms` does with no vol index), **plus the current cross-cluster correlation**. Without the
  level, curvature beat the baseline on pure noise by proxying the target's mean reversion.
- Challenger: the baseline plus the curvature change (against 20 bars back) and the negative-edge share.
- Model: B's multinomial logistic (`quantum.panel.fit_softmax`, L2 1.0), refit every 13 decision rows,
  each refit using only matured targets. Score: per-row log loss, baseline minus challenger; circular
  block bootstrap (block 8, 5000 draws, seed 20261128). Pass: the whole 95% interval above zero.

## Known before the run: low power

Measured in session on synthetic data. A planted precursor (a hub asset linking to the other cluster
before the clusters couple) moves Forman curvature by about one standard deviation on 60-bar windows,
yet did not survive into a tercile forecast through the whole chain, under any of the variants tried
(bridges, hub, market factor, windows 20-60, Forman and Ollivier). So a fail here says little against
curvature, and a pass would need a strong effect. The user chose to keep the terciles; this is recorded
rather than designed away. Also measured: Ollivier was about 75 times slower than Forman and separated
the precursor less well (effect 0.2 against 1.0), and its memory hit 0.9% of transports on rolling windows.

## Open (to settle before freezing)

- Data: which unseen bars, and how many decision rows the test needs (B used 104 weeks before its first
  forecast; training may use the seen equities panel, the test may not).
- Window and horizon: 63 and 20 as built; the synthetic work suggests the lead must match the horizon.
- When Ollivier takes over from Forman, and on what evidence.
