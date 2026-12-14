#!/usr/bin/env python3
"""var_windows.py -- accuracy and error of the spectral VaR model, window by window (research only).

``bsm_event.run_horizon_backtest`` scores the walk-forward h-day VaR of a long unit position over a
whole history and reports one pooled line per level. That hides when the model was right and when it
was not: a model can pass over 26 years while breaching three times too often in 2008 and never in
2017. This splits the same scored windows into calendar windows (5 years by default, 2000-2026) and
reports, per window, horizon, level and model:

  accuracy   breach rate against nominal, with Kupiec (unconditional coverage) and Christoffersen
             (conditional coverage: are breaches independent of each other) p-values
  error      mean pinball loss, the proper scoring rule for a quantile, and the mean loss in excess
             of VaR on breach days (how far past the line the misses went)

The model is the one the live spectral VaR gate uses: walk-forward GJR-GARCH(1,1), refit every 63
days on an expanding window (504-day minimum), with a semi-parametric residual law (empirical body,
generalised Pareto tails). ``--tail-k`` selects the tail index: the default is Hill, the current
gate; the k-fix queued in NEXT_SESSION.md section 4 is ``--tail-k 10``. Every forecast uses data
before its window only, so a window's score is out of sample. Fits keep the whole earlier history,
so the windows are scored by one walk forward rather than by refitting inside each window.

This leaves ``bsm_event.py`` untouched: the live gate versions itself by that file's hash.

Data: a price CSV per underlying in ``--data``, named as ``bsm_event.UNDERLYINGS`` lists (for SPX:
SP500.csv, SPX.csv, GSPC.csv or ^GSPC.csv; columns date and close / adj close / value). No vol index
is needed. The first 504 trading days are training only, so for scores from January 2000 the file
must start by early 1998; a window with fewer scored days than its span says so in its row.

    python BSM_Spectral/var_windows.py --data data/fred --underlying SPX
    python BSM_Spectral/var_windows.py --data data/fred --underlying SPX,DJIA --tail-k 10
    python BSM_Spectral/var_windows.py --synthetic          # dry run on simulated data
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from datetime import date

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bsm_event as be

LEVELS = (0.95, 0.975, 0.99)
BLOCK, MIN_TRAIN = 63, 504          # run_horizon_backtest's defaults; scored windows depend on them
FIELDS = ('underlying', 'window', 'first', 'last', 'horizon', 'model', 'level', 'n', 'breaches',
          'expected', 'breach_pct', 'nominal_pct', 'kupiec_p', 'christoffersen_p', 'pinball',
          'excess_on_breach')


def load_price(data_dir, key):
    """(dates, S) for a registered underlying, price only. Non-positive prices are dropped."""
    u = be.UNDERLYINGS[key]
    d, v = be.load_series(be.find_file(data_dir, (f"{u['price']}.csv", *u.get('price_files', ()))))
    ok = v > 0
    return d[ok], v[ok]


def windows(start_year=2000, end_year=2026, years=5, step=5):
    """[(label, start, end_exclusive)] calendar windows; the last one may be shorter than `years`."""
    out = []
    for y in range(start_year, end_year + 1, step):
        last = min(y + years - 1, end_year)
        out.append((f'{y}-{last}', np.datetime64(f'{y}-01-01'), np.datetime64(f'{last + 1}-01-01')))
        if last == end_year:
            break
    return out


def scored_dates(dates, H):
    """Date each scored window's loss is realised, exactly as run_horizon_backtest builds its windows."""
    n_ret = len(dates) - 1
    ts = np.arange(MIN_TRAIN, n_ret - H + 1, H)
    return dates[ts + H].astype('datetime64[D]')


def score(real, var, level):
    """Accuracy and error of one VaR series at one level."""
    hits = real > var
    n, x, p = len(hits), int(hits.sum()), 1.0 - level
    return {'n': n, 'breaches': x, 'expected': round(n * p, 1),
            'breach_pct': 100.0 * x / n, 'nominal_pct': 100.0 * p,
            'kupiec_p': be.kupiec(hits, p)[1],
            'christoffersen_p': be.christoffersen(hits, p)['p_cc'] if n > 1 else float('nan'),
            'pinball': float(be.pinball(real, var, level).mean()),
            'excess_on_breach': float((real - var)[hits].mean()) if x else 0.0}


def run(dates, S, key='SPX', horizons=(1, 5), levels=LEVELS, wins=None, tail_k=None, n_paths=20000,
        seed=0, log=print):
    """Rows of FIELDS: one per window x horizon x model x level, plus a pooled 'all' window."""
    wins = wins if wins is not None else windows()
    rows = []
    for H in horizons:
        out = be.run_horizon_backtest(dates, S, H=H, levels=levels, block=BLOCK, min_train=MIN_TRAIN,
                                      tail_k=tail_k, n_paths=n_paths, seed=seed, log=lambda *_: None)
        when = scored_dates(dates, H)
        if len(when) != out['n']:
            raise RuntimeError(f'window dates ({len(when)}) do not match the backtest ({out["n"]})')
        # at one day the path simulation is the rescaled law, so only one model is reported
        models = ('scaled',) if H == 1 else ('scaled', 'path')
        spans = [(lbl, a, b) for lbl, a, b in wins] + [('all', wins[0][1], wins[-1][2])]
        for lbl, a, b in spans:
            m = (when >= a) & (when < b)
            if not m.any():
                continue
            for model in models:
                for li, lev in enumerate(levels):
                    row = {'underlying': key, 'window': lbl, 'first': str(when[m][0]), 'last': str(when[m][-1]),
                           'horizon': H, 'model': model, 'level': lev}
                    row.update(score(out['real'][m], out['var'][model][m, li], lev))
                    rows.append(row)
        log(f'{key}: {H}-day VaR scored on {out["n"]} windows, {when[0]} .. {when[-1]}')
    return rows


def coverage_note(row):
    """Plain verdict for a row; a Kupiec test on under five expected breaches says little."""
    if row['expected'] < 5:
        return 'too few expected breaches to test'
    ok = row['kupiec_p'] >= 0.05 and row['christoffersen_p'] >= 0.05
    if ok:
        return 'passes'
    return 'too many breaches' if row['breach_pct'] > row['nominal_pct'] else (
        'too few breaches' if row['kupiec_p'] < 0.05 else 'breaches cluster')


def markdown(rows, title, tail_k):
    lines = [f'# {title}', '',
             f'Spectral VaR model (walk-forward GJR-GARCH, semi-parametric GPD tails, tail index '
             f'{"Hill (current gate)" if tail_k is None else f"k = {tail_k}"}), long unit position. '
             'Accuracy: breach rate vs nominal, Kupiec and Christoffersen p (>= 0.05 passes). '
             'Error: mean pinball loss and mean loss past VaR on breach days, as fractions of notional.', '']
    for key in dict.fromkeys(r['underlying'] for r in rows):
        for H in dict.fromkeys(r['horizon'] for r in rows if r['underlying'] == key):
            for model in dict.fromkeys(r['model'] for r in rows if r['underlying'] == key and r['horizon'] == H):
                sel = [r for r in rows if (r['underlying'], r['horizon'], r['model']) == (key, H, model)]
                lines += [f'## {key}, {H}-day, {model}', '',
                          '| Window | Scored | Level | n | Breaches (expected) | Breach % | Kupiec p | Chr. p '
                          '| Pinball | Excess on breach | Verdict |',
                          '|---|---|---|---|---|---|---|---|---|---|---|']
                for r in sel:
                    lines.append(
                        f"| {r['window']} | {r['first']} .. {r['last']} | {100 * r['level']:g}% | {r['n']} "
                        f"| {r['breaches']} ({r['expected']:g}) | {r['breach_pct']:.2f} vs {r['nominal_pct']:.1f} "
                        f"| {r['kupiec_p']:.3f} | {r['christoffersen_p']:.3f} | {r['pinball']:.2e} "
                        f"| {r['excess_on_breach']:.2%} | {coverage_note(r)} |")
                lines.append('')
    return '\n'.join(lines)


def synthetic(n=7300, seed=7):
    """bsm_event's simulated GJR market, re-dated to start in 1998 so it spans 2000-2026."""
    _, S, _ = be.synthetic_market(n=n, seed=seed)
    dates = np.busday_offset(np.datetime64('1998-01-02'), np.arange(n + 1), roll='forward')
    return dates, S


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--data', help='directory of price CSVs (see bsm_event.UNDERLYINGS)')
    src.add_argument('--synthetic', action='store_true', help='dry run on simulated data')
    ap.add_argument('--underlying', default='SPX', help="comma-separated keys or 'all'")
    ap.add_argument('--horizons', default='1,5')
    ap.add_argument('--start', type=int, default=2000)
    ap.add_argument('--end', type=int, default=2026)
    ap.add_argument('--years', type=int, default=5, help='window length in years')
    ap.add_argument('--step', type=int, default=5, help='years between window starts (5 = no overlap)')
    ap.add_argument('--tail-k', type=int, default=None, help='GPD tail index k (default: Hill, the live gate)')
    ap.add_argument('--paths', type=int, default=20000, help='simulated paths per refit for h > 1')
    ap.add_argument('--out', default=None, help='output directory (default reports/var_windows_<date>)')
    args = ap.parse_args(argv)

    horizons = tuple(int(h) for h in args.horizons.split(','))
    wins = windows(args.start, args.end, args.years, args.step)
    rows = []
    if args.synthetic:
        dates, S = synthetic()
        rows += run(dates, S, 'synthetic', horizons, wins=wins, tail_k=args.tail_k, n_paths=args.paths)
    else:
        keys = list(be.UNDERLYINGS) if args.underlying == 'all' else args.underlying.split(',')
        for key in keys:
            dates, S = load_price(args.data, key)
            rows += run(dates, S, key, horizons, wins=wins, tail_k=args.tail_k, n_paths=args.paths)

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = args.out or os.path.join(root, 'reports', f'var_windows_{date.today().isoformat()}')
    os.makedirs(out, exist_ok=True)
    tag = ('synthetic' if args.synthetic else args.underlying.replace(',', '-')) + (
        '' if args.tail_k is None else f'_k{args.tail_k}')
    with open(os.path.join(out, f'{tag}.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    title = f'Spectral VaR by {args.years}-year window, {args.start}-{args.end}' + (
        ' (SYNTHETIC DATA: checks the pipeline, says nothing about the model on markets)' if args.synthetic else '')
    with open(os.path.join(out, f'{tag}.md'), 'w') as f:
        f.write(markdown(rows, title, args.tail_k))
    print(f'wrote {out}/{tag}.csv and .md')
    return rows


if __name__ == '__main__':
    main()
