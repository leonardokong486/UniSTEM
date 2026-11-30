#!/usr/bin/env python3
"""Compute Tables A (U4-G1 sample coupling), B (condition-level 6x6 coupling),
C (w/t/l slice summary) and D (per-slice delta) from per_sample_long.csv."""
import csv
import json
import math
import os
from collections import defaultdict

import numpy as np

SEM = os.environ.get(
    'UNISTEM_ROOT',
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
)
COUPLING_DIR = os.environ.get('UNISTEM_RESULTS_DIR', os.path.join(SEM, 'results', 'coupling_slices'))
IN = os.path.join(COUPLING_DIR, 'per_sample_long.csv')
OUT = COUPLING_DIR
rng = np.random.default_rng(0)

TASKS = ['U1', 'U2', 'U3', 'U4', 'G1', 'G2']
HIGHER_BETTER = {'U1': True, 'U2': True, 'U3': True, 'U4': False, 'G1': False, 'G2': True}

rows = []
with open(IN, encoding='utf-8') as f:
    for r in csv.DictReader(f):
        rows.append(r)

data = defaultdict(list)  # (task, model) -> list of dict
for r in rows:
    rec = dict(
        sid=r['sample_id'], mode=r['mode'],
        metric=float(r['metric']) if r['metric'] not in ('', 'None') else None,
        aux=float(r['aux']) if r['aux'] not in ('', 'None') else None,
        e0=float(r['e0']) if r['e0'] not in ('', 'None') else None,
        dbin=r['defocus_bin'] if r['defocus_bin'] not in ('', 'None') else None,
        ecnt=int(r['elem_count']) if r['elem_count'] not in ('', 'None') else None,
        zone=r['zone_axis'] if r['zone_axis'] not in ('', 'None') else None,
        snr=r['snr'] if r['snr'] not in ('', 'None') else None,
        tp=int(r['tp']) if r['tp'] not in ('', 'None') else None,
        fp=int(r['fp']) if r['fp'] not in ('', 'None') else None,
        fn=int(r['fn']) if r['fn'] not in ('', 'None') else None,
    )
    data[(r['task'], r['model'])].append(rec)

# drop None metrics
for k in list(data):
    data[k] = [x for x in data[k] if x['metric'] is not None]


# ---------------- statistics helpers ----------------
def rankdata_avg(a):
    a = np.asarray(a, dtype=float)
    order = np.argsort(a, kind='mergesort')
    ranks = np.empty(len(a), dtype=float)
    sa = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sa[j + 1] == sa[i]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        ranks[order[i:j + 1]] = avg
        i = j + 1
    return ranks


def spearman(x, y):
    rx, ry = rankdata_avg(x), rankdata_avg(y)
    if rx.std() < 1e-12 or ry.std() < 1e-12:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def perm_p(rho_fn, n, n_perm=5000):
    """permutation p for a statistic function over indices"""
    obs = rho_fn(np.arange(n))
    if obs is None:
        return None, None
    cnt = 0
    for _ in range(n_perm):
        p = rng.permutation(n)
        v = rho_fn(p)
        if v is not None and abs(v) >= abs(obs) - 1e-12:
            cnt += 1
    return obs, (cnt + 1) / (n_perm + 1)


def phi(flags_x, flags_y):
    n1 = float(np.sum(flags_x)); n0 = len(flags_x) - n1
    m1 = float(np.sum(flags_y)); m0 = len(flags_y) - m1
    n11 = float(np.sum(flags_x & flags_y)); n00 = float(np.sum(~flags_x & ~flags_y))
    n10 = n1 - n11; n01 = m1 - n11
    denom = math.sqrt(n1 * n0 * m1 * m0) if (n1 * n0 * m1 * m0) > 0 else 0.0
    return (n11 * n00 - n10 * n01) / denom if denom > 0 else None


results = {}

# =============== Table A: U4-G1 sample-level coupling ===============
print('\n===== Table A: U4-G1 per-sample coupling =====', flush=True)
tableA = {}
for model in ['unist', 'expert']:
    u4 = {(x['sid'], x['mode']): x['metric'] for x in data[('U4', model)]}
    g1 = {(x['sid'], x['mode']): x['metric'] for x in data[('G1', model)]}
    keys = sorted(set(u4) & set(g1))
    x = np.array([u4[k] for k in keys])  # U4 log err
    y = np.array([g1[k] for k in keys])  # G1 angle err
    n = len(keys)

    def rho_fn(idx):
        return spearman(x[idx], y[idx])

    rho, p_rho = perm_p(rho_fn, n, 2000)
    # bootstrap CI
    boots = []
    for _ in range(1000):
        idx = rng.integers(0, n, n)
        v = spearman(x[idx], y[idx])
        if v is not None:
            boots.append(v)
    ci = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))) if boots else (None, None)

    med_x, med_y = float(np.median(x)), float(np.median(y))
    fx = x > med_x
    fy = y > med_y
    ph = phi(fx, fy)
    ph_boots = []
    for _ in range(1000):
        idx = rng.integers(0, n, n)
        v = phi(fx[idx], fy[idx])
        if v is not None:
            ph_boots.append(v)
    ph_ci = (float(np.percentile(ph_boots, 2.5)), float(np.percentile(ph_boots, 97.5))) if ph_boots else (None, None)

    # terciles of G1 err
    q1, q2 = np.percentile(y, [100 / 3, 200 / 3])
    t1 = x[y <= q1]; t2 = x[(y > q1) & (y <= q2)]; t3 = x[y > q2]
    tableA[model] = dict(n=n, rho=rho, rho_p=p_rho, rho_ci=ci, phi=ph, phi_ci=ph_ci,
                         u4_terciles=[float(t1.mean()), float(t2.mean()), float(t3.mean())],
                         g1_tercile_bounds=[float(q1), float(q2)])
    m = tableA[model]
    print(f"{model}: n={n} rho={rho:.3f} ci=({ci[0]:.3f},{ci[1]:.3f}) p={p_rho:.3f} "
          f"phi={ph:.3f} ci=({ph_ci[0]:.3f},{ph_ci[1]:.3f}) | U4@G1-terciles: "
          f"{m['u4_terciles'][0]:.3f}/{m['u4_terciles'][1]:.3f}/{m['u4_terciles'][2]:.3f}")
results['tableA'] = tableA

# =============== Table B: condition-level 6x6 coupling ===============
print('\n===== Table B: condition-level coupling (failure-rate correlation) =====', flush=True)
# failure flags anchored to expert median
fail = {}   # (task, model) -> {(sid,mode): 0/1}
med = {}
for t in TASKS:
    ex = np.array([x['metric'] for x in data[(t, 'expert')]])
    med[t] = float(np.median(ex))
    for model in ['unist', 'expert']:
        d = {}
        for x in data[(t, model)]:
            if HIGHER_BETTER[t]:
                d[(x['sid'], x['mode'])] = int(x['metric'] < med[t])
            else:
                d[(x['sid'], x['mode'])] = int(x['metric'] > med[t])
        fail[(t, model)] = d
print('expert median anchors:', {t: round(med[t], 4) for t in TASKS})

MODES = ['ABF', 'BF', 'ADF', 'HAADF']


def bins_of(t):
    b = [('mode', m) for m in MODES]
    if t != 'G2':
        b += [('e0', '200'), ('e0', '300'), ('df', 'neg'), ('df', 'near0')]
    return b


def rate(t, model, bindef):
    key, val = bindef
    flags = []
    for x in data[(t, model)]:
        hit = (x['mode'] == val) if key == 'mode' else (
            (x['e0'] == 200.0 if val == '200' else x['e0'] == 300.0) if key == 'e0' else (x['dbin'] == val))
        if hit:
            flags.append(fail[(t, model)].get((x['sid'], x['mode']), None))
    flags = [f for f in flags if f is not None]
    return (float(np.mean(flags)), len(flags)) if flags else (None, 0)


rates = {}
for t in TASKS:
    for model in ['unist', 'expert']:
        for b in bins_of(t):
            r, n = rate(t, model, b)
            rates[(t, model, b)] = r

tableB = {}
for i, ta in enumerate(TASKS):
    for tb in TASKS[i + 1:]:
        shared = [b for b in bins_of(ta) if b in bins_of(tb)]
        Au = np.array([rates[(ta, 'unist', b)] for b in shared], dtype=object)
        Bu = np.array([rates[(tb, 'unist', b)] for b in shared], dtype=object)
        Ae = np.array([rates[(ta, 'expert', b)] for b in shared], dtype=object)
        Be = np.array([rates[(tb, 'expert', b)] for b in shared], dtype=object)
        m2 = np.array([v is not None for v in Au]) & np.array([v is not None for v in Bu]) \
            & np.array([v is not None for v in Ae]) & np.array([v is not None for v in Be])
        Au, Bu, Ae, Be = (np.array(Au[m2], dtype=float), np.array(Bu[m2], dtype=float),
                          np.array(Ae[m2], dtype=float), np.array(Be[m2], dtype=float))
        nb = len(Au)
        if nb < 4 or np.std(Au) < 1e-12 or np.std(Bu) < 1e-12:
            tableB[f'{ta}-{tb}'] = dict(n_bins=nb, rho_unist=None, rho_expert=None)
            continue
        r_au = spearman(Au, Bu)
        r_ae = spearman(Ae, Be)
        cnt = 0
        for _ in range(5000):
            p = rng.permutation(nb)
            v = spearman(Au[p], Bu)
            if v is not None and abs(v) >= abs(r_au) - 1e-12:
                cnt += 1
        p_u = (cnt + 1) / 5001
        tableB[f'{ta}-{tb}'] = dict(n_bins=nb, rho_unist=r_au, rho_expert=r_ae, p_unist=p_u)
        flag = ' (4-bin)' if nb < 5 else ''
        print(f'{ta}-{tb}: n_bins={nb} rho_unist={r_au:.3f} (p={p_u:.3f}) rho_expert={r_ae:.3f}{flag}')
results['tableB'] = tableB

# =============== Tables C/D: slices ===============
print('\n===== Table C/D: per-slice unist vs expert =====', flush=True)


def agg(t, model, sel):
    rs = [x for x in data[(t, model)] if sel(x)]
    if not rs:
        return None, 0
    if t in ('U1', 'U3'):
        tp = sum(x['tp'] or 0 for x in rs); fp = sum(x['fp'] or 0 for x in rs); fn = sum(x['fn'] or 0 for x in rs)
        return (2 * tp / max(2 * tp + fp + fn, 1)), len(rs)
    if t == 'G1':
        w = sum(x['aux'] or 0 for x in rs)
        if w <= 0:
            return float(np.mean([x['metric'] for x in rs])), len(rs)
        return sum(x['metric'] * (x['aux'] or 0) for x in rs) / w, len(rs)
    return float(np.mean([x['metric'] for x in rs])), len(rs)


SLICES = [
    ('E0', '200 kV', lambda x: x['e0'] == 200.0, ['U1', 'U2', 'U3', 'U4', 'G1']),
    ('E0', '300 kV', lambda x: x['e0'] == 300.0, ['U1', 'U2', 'U3', 'U4', 'G1']),
    ('mode', 'ABF', lambda x: x['mode'] == 'ABF', TASKS),
    ('mode', 'BF', lambda x: x['mode'] == 'BF', TASKS),
    ('mode', 'ADF', lambda x: x['mode'] == 'ADF', TASKS),
    ('mode', 'HAADF', lambda x: x['mode'] == 'HAADF', TASKS),
    ('defocus', 'negative', lambda x: x['dbin'] == 'neg', ['U1', 'U2', 'U3', 'U4', 'G1']),
    ('defocus', 'near-zero', lambda x: x['dbin'] == 'near0', ['U1', 'U2', 'U3', 'U4', 'G1']),
    ('zone axis', '001', lambda x: x['zone'] == '001', ['U2']),
    ('zone axis', '110/111', lambda x: x['zone'] in ('110', '111'), ['U2']),
    ('zone axis', '210/211', lambda x: x['zone'] in ('210', '211'), ['U2']),
    ('element family', 'unary', lambda x: x['ecnt'] == 1, ['U2', 'U4', 'G1']),
    ('element family', 'binary', lambda x: x['ecnt'] == 2, ['U2', 'U4', 'G1']),
    ('element family', 'ternary+', lambda x: (x['ecnt'] or 0) >= 3, ['U2', 'U4', 'G1']),
    ('SNR', '2', lambda x: x['snr'] == '2', ['G2']),
    ('SNR', '5', lambda x: x['snr'] == '5', ['G2']),
    ('SNR', '10', lambda x: x['snr'] == '10', ['G2']),
    ('SNR', '20', lambda x: x['snr'] == '20', ['G2']),
]

tableD = []
wtl = defaultdict(lambda: [0, 0, 0])  # (axis, task) -> w/t/l
for axis, name, sel, tasks in SLICES:
    row = dict(axis=axis, slice=name)
    for t in TASKS:
        if t not in tasks:
            row[t] = None
            continue
        u, nu = agg(t, 'unist', sel)
        e, ne = agg(t, 'expert', sel)
        if u is None or e is None or nu < 30:
            row[t] = None
            continue
        d = (u - e) if HIGHER_BETTER[t] else (e - u)
        tie = abs(d) <= 0.01 * abs(e)
        wtl[(axis, t)][0 if d > 0 and not tie else (1 if tie else 2)] += 1
        row[t] = dict(unist=round(u, 4), expert=round(e, 4), delta=round(d, 4), n=nu)
    tableD.append(row)
    cells = []
    for t in TASKS:
        c = row[t]
        if c is None:
            cells.append(f'{t}:NA')
        else:
            cells.append(f"{t}:{c['unist']:.3f}/{c['expert']:.3f}(d{c['delta']:+.3f},n{c['n']})")
    print(f"{axis} {name}: " + ' '.join(cells))

tableC = {}
for (axis, t), (w, ti, l) in sorted(wtl.items()):
    tableC[f'{axis}|{t}'] = dict(win=w, tie=ti, loss=l)
    print(f'TableC {axis} {t}: {w}-{ti}-{l}')
results['tableC'] = tableC
results['tableD'] = tableD
results['expert_medians'] = {t: med[t] for t in TASKS}

with open(f'{OUT}/tables.json', 'w', encoding='utf-8') as f:
    json.dump(results, f, indent=1, ensure_ascii=False)
print('\nwrote', f'{OUT}/tables.json')
