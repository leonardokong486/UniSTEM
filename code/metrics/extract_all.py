#!/usr/bin/env python3
"""Extract per-sample records for all 6 subtasks x 2 models (UniSTEM merge vs expert).

Outputs a unified long CSV: task,model,sample_id,mode,snr,zone_axis,e0,defocus_bin,
elem_count,metric_primary,metric_aux,...  plus validation aggregates vs paper numbers.
G1 per-sample direction error is computed by reusing g1_u4_full_metrics.field_metrics.
"""
import csv
import json
import os
import re
import sys
from multiprocessing import Pool

import numpy as np

SEM = os.environ.get(
    'UNISTEM_ROOT',
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
)
R = os.environ.get('UNISTEM_RUNS_DIR', os.path.join(SEM, 'runs'))
D = os.environ.get('UNISTEM_DATA_ROOT', os.path.join(SEM, 'data'))
OUT_DIR = os.environ.get('UNISTEM_RESULTS_DIR', os.path.join(SEM, 'results', 'coupling_slices'))
os.makedirs(OUT_DIR, exist_ok=True)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g1_u4_full_metrics as AFM  # noqa: E402

E0_RE = re.compile(r'Energy_E0_kV=([0-9.]+)')
DF_RE = re.compile(r'Defocus[_Å]*\s*=\s*(-?[0-9]+(?:\.[0-9]+)?)')
EL_RE = re.compile(r'Elements present: ([^."\\]+)')


def parse_prompt(prompt):
    e0 = E0_RE.search(prompt)
    e0 = float(e0.group(1)) if e0 else None
    df = DF_RE.search(prompt)
    dfv = float(df.group(1)) if df else None
    dbin = None
    if dfv is not None:
        dbin = 'neg' if dfv < -10 else ('near0' if dfv <= 10 else 'pos')
    el = EL_RE.search(prompt)
    elems = [x.strip() for x in el.group(1).split(',')] if el else []
    return e0, dbin, len(elems), ' '.join(sorted(elems))


def load_val_meta(corpus, img_key):
    """corpus: dir under data/processed; img_key: function(image_name)->key"""
    meta = {}
    path = f'{D}/{corpus}/val.jsonl'
    for line in open(path, encoding='utf-8'):
        rec = json.loads(line)
        prompt = rec['conversations'][0]['value']
        e0, dbin, ecnt, estr = parse_prompt(prompt)
        meta[img_key(rec['image'])] = (e0, dbin, ecnt, estr)
    return meta


def shard_files(root, sub='shard_*'):
    out = []
    if os.path.isdir(root):
        for s in sorted(os.listdir(root)):
            if re.fullmatch(sub.replace('*', r'\d+'), s) or (sub == 'shard_*' and s.startswith('shard_') and not s.endswith('.log')):
                p = os.path.join(root, s, 'metrics.json')
                if os.path.isfile(p):
                    out.append(os.path.join(root, s))
    return out


def read_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


# ---------------- enrichment maps ----------------
print('building enrichment maps ...', flush=True)
U1_META = load_val_meta('u1_vacancy', lambda im: im)                      # vr2_01610_BF_raw.png
U2_META = load_val_meta('u2_structure', lambda im: im)                            # 211/2748_ABF.png
U3_META = load_val_meta('u3_dislocation', lambda im: im)              # Task_00559_ABF_raw.png
A1_META = load_val_meta('g1_u4_field', lambda im: im)                        # 5821_ABF.png

ROWS = []


def add_row(task, model, sid, mode, metric, aux=None, snr=None, zone=None,
            e0=None, dbin=None, ecnt=None, estr=None, tp=None, fp=None, fn=None):
    ROWS.append(dict(task=task, model=model, sample_id=sid, mode=mode, snr=snr,
                     zone_axis=zone, e0=e0, defocus_bin=dbin, elem_count=ecnt,
                     elem_str=estr, metric=metric, aux=aux, tp=tp, fp=fp, fn=fn))


def enrich(task, image_name):
    meta = {'U1': U1_META, 'U2': U2_META, 'U3': U3_META, 'U4': A1_META, 'G1': A1_META}[task]
    e0, dbin, ecnt, estr = meta.get(image_name, (None, None, None, None))
    return e0, dbin, ecnt, estr


def extract_u1(model, roots):
    n = 0
    for rd in roots:
        j = read_json(os.path.join(rd, 'metrics.json'))
        for s in j['per_sample']:
            batch = s['batch']
            m = re.search(r'(\d+)$', batch)
            vr = f'vr{m.group(1)}' if m else batch
            image = f"{vr}_{s['file_source']}_{s['mode']}_raw.png"
            e0, dbin, ecnt, estr = enrich('U1', image)
            add_row('U1', model, s['file_source'], s['mode'], metric=s.get('f1'),
                    tp=s.get('tp'), fp=s.get('fp'), fn=s.get('fn'),
                    e0=e0, dbin=dbin, ecnt=ecnt, estr=estr)
            n += 1
    print(f'U1 {model}: {n}', flush=True)


def extract_u2(model, roots):
    n = 0
    for rd in roots:
        j = read_json(os.path.join(rd, 'metrics.json'))
        for s in j['per_sample']:
            image = f"{s['zone_axis']}/{s['sample_id']}_{s['mode']}.png"
            e0, dbin, ecnt, estr = enrich('U2', image)
            lat = s.get('lattice_rel_err')
            lat_med = None
            if isinstance(lat, dict):
                vals = [v for v in lat.values() if isinstance(v, (int, float))]
                lat_med = float(np.median(vals)) if vals else None
            add_row('U2', model, s['sample_id'], s['mode'],
                    metric=1.0 if s.get('formula_exact') else 0.0, aux=lat_med,
                    zone=s.get('zone_axis'), e0=e0, dbin=dbin, ecnt=ecnt, estr=estr)
            n += 1
    print(f'U2 {model}: {n}', flush=True)


def extract_u3(model, path_or_roots):
    roots = path_or_roots if isinstance(path_or_roots, list) else [path_or_roots]
    n = 0
    for rd in roots:
        p = os.path.join(rd, 'metrics.json')
        if not os.path.isfile(p):
            continue
        j = read_json(p)
        for s in j['per_sample']:
            image = f"Task_{int(s['task_id']):05d}_{s['mode']}_raw.png"
            e0, dbin, ecnt, estr = enrich('U3', image)
            add_row('U3', model, s['task_id'], s['mode'], metric=s.get('f1'),
                    aux=s.get('iou_f1'), tp=s.get('tp'), fp=s.get('fp'), fn=s.get('fn'),
                    e0=e0, dbin=dbin, ecnt=ecnt, estr=estr)
            n += 1
    print(f'U3 {model}: {n}', flush=True)


def extract_g1_u4_scalars(model, roots):
    """U4 per-sample |log10 err| of sigma_p (GT-DPC source = paper protocol)."""
    n = 0
    for rd in roots:
        j = read_json(os.path.join(rd, 'metrics.json'))
        for s in j['samples']:
            image = f"{s['sample_id']}_{s['mode']}.png"
            e0, dbin, ecnt, estr = enrich('U4', image)
            err = (s.get('scalar_log_errors') or {}).get('sigma_p')
            add_row('U4', model, s['sample_id'], s['mode'], metric=err,
                    aux=(s.get('scalar_log_errors') or {}).get('sigma_n'),
                    e0=e0, dbin=dbin, ecnt=ecnt, estr=estr)
            n += 1
    print(f'U4 {model}: {n}', flush=True)


def extract_a2(model, roots):
    n = 0
    for rd in roots:
        j = read_json(os.path.join(rd, 'metrics.json'))
        for s in j['samples']:
            e0, dbin, ecnt, estr = parse_prompt(s.get('prompt') or '')
            add_row('G2', model, str(s['sample_id']), s['mode'], metric=s.get('psnr'),
                    aux=s.get('ssim'), snr=s.get('snr'), e0=e0, dbin=dbin,
                    ecnt=ecnt, estr=estr)
            n += 1
    print(f'G2 {model}: {n}', flush=True)


# ---------------- G1 per-sample direction error ----------------
G1_JOBS = []  # (model, sample_id, mode, pred_png, gt_png)


def collect_g1(model, roots):
    gt_dir = f'{D}/g1_u4_field/dpcdir'
    for rd in roots:
        for f in sorted(os.listdir(rd)):
            m = re.match(r'(\d+)_(ABF|ADF|BF|HAADF)_pred_dpc\.png$', f)
            if not m:
                continue
            sid, mode = m.group(1), m.group(2)
            gt = os.path.join(gt_dir, f'{sid}_DPCDir.png')
            if os.path.isfile(gt):
                G1_JOBS.append((model, sid, mode, os.path.join(rd, f), gt))


def g1_one(args):
    model, sid, mode, pred, gt = args
    try:
        fm = AFM.field_metrics(pred, gt)[0]
        # aux = n_valid_px (pixel weight for paper-style pooled aggregation)
        return (model, sid, mode, fm.get('angle_mean'), fm.get('n_valid_px'))
    except Exception:
        return (model, sid, mode, None, None)


print('extracting VLM tasks ...', flush=True)
# U1
extract_u1('unist', shard_files(f'{R}/merged_v2s3_opd_v1/val_offline/full_step0000000'))
extract_u1('expert', shard_files(f'{R}/u1_vacancy_vlm_full48k/val_offline/b1_full_step0006500'))
# U2
extract_u2('unist', shard_files(f'{R}/merged_v2s3_opd_v1/val_offline/u2_structure_full_step0000000'))
extract_u2('expert', shard_files(f'{R}/u2_structure_vlm/val_offline/full_step10000'))
# U3
extract_u3('unist', f'{R}/merged_v2s3_opd_v1/val_offline/b5_full_step0000000')
extract_u3('expert', f'{R}/u3_dislocation_repro/val_offline/full_step6000')
# U4 scalars (g1_u4_scalar_* = GT DPC source, paper protocol)
A1M = f'{R}/staged_eval/merged_v2s3_opd_v1_a1_full_20261026_121601'
extract_g1_u4_scalars('unist', [A1M + '/g1_u4_scalar_s0', A1M + '/g1_u4_scalar_s1'])
extract_g1_u4_scalars('expert', shard_files(f'{R}/g1_u4_field_dual_repro_fp32/val_offline/full_step15000'))
# G2
extract_a2('unist', shard_files(f'{R}/merged_v2s3_opd_v1/val_offline/full_zero_shot_step0000000'))
extract_a2('expert', shard_files(f'{R}/a2_denoise_sft_full/val_offline/full_zero_shot_step15000'))

print('collecting G1 field pairs ...', flush=True)
collect_g1('unist', [A1M + '/g1_u4_scalar_s0', A1M + '/g1_u4_scalar_s1'])
collect_g1('expert', shard_files(f'{R}/g1_u4_field_dual_repro_fp32/val_offline/full_step15000'))
print(f'G1 pairs: {len(G1_JOBS)}', flush=True)

print('computing G1 direction errors (multiproc) ...', flush=True)
g1_res = {}
with Pool(min(32, os.cpu_count() or 8)) as pool:
    for i, (model, sid, mode, derr, ssim) in enumerate(pool.imap_unordered(g1_one, G1_JOBS, chunksize=16)):
        g1_res[(model, sid, mode)] = (derr, ssim)
        if (i + 1) % 1000 == 0:
            print(f'  g1 {i+1}/{len(G1_JOBS)}', flush=True)

for (model, sid, mode) in g1_res:
    derr, ssim = g1_res[(model, sid, mode)]
    image = f'{sid}_{mode}.png'
    e0, dbin, ecnt, estr = enrich('G1', image)
    add_row('G1', model, sid, mode, metric=derr, aux=ssim,
            e0=e0, dbin=dbin, ecnt=ecnt, estr=estr)
print(f'G1 rows: {sum(1 for r in ROWS if r["task"]=="G1")}', flush=True)

# ---------------- write CSV ----------------
csv_path = f'{OUT_DIR}/per_sample_long.csv'
fields = ['task', 'model', 'sample_id', 'mode', 'snr', 'zone_axis', 'e0',
          'defocus_bin', 'elem_count', 'elem_str', 'metric', 'aux', 'tp', 'fp', 'fn']
with open(csv_path, 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    for r in ROWS:
        w.writerow({k: r.get(k) for k in fields})
print('wrote', csv_path, len(ROWS), 'rows', flush=True)

# ---------------- validation vs paper ----------------
paper = {('U1', 'unist'): 0.374, ('U1', 'expert'): 0.420,
         ('U2', 'unist'): 0.561, ('U2', 'expert'): 0.566,
         ('U3', 'unist'): 0.720, ('U3', 'expert'): 0.675,
         ('U4', 'unist'): 0.650, ('U4', 'expert'): 0.772,
         ('G1', 'unist'): 15.20, ('G1', 'expert'): 17.44,
         ('G2', 'unist'): 33.03, ('G2', 'expert'): 32.47}

from collections import defaultdict
agg = defaultdict(lambda: {'micro_tp': 0, 'micro_fp': 0, 'micro_fn': 0, 'vals': []})
for r in ROWS:
    if r['metric'] is None:
        continue
    k = (r['task'], r['model'])
    a = agg[k]
    if r['task'] in ('U1', 'U3'):
        a['micro_tp'] += r['tp'] or 0
        a['micro_fp'] += r['fp'] or 0
        a['micro_fn'] += r['fn'] or 0
    a['vals'].append(r['metric'])

print('\n=== VALIDATION (recomputed vs paper) ===')
for k in sorted(agg):
    a = agg[k]
    if k[0] in ('U1', 'U3'):
        tp, fp, fn = a['micro_tp'], a['micro_fp'], a['micro_fn']
        v = 2 * tp / max(2 * tp + fp + fn, 1)
        kind = 'microF1'
    else:
        v = float(np.mean(a['vals']))
        kind = 'mean'
    print(f'{k[0]} {k[1]}: {kind}={v:.4f}  paper={paper.get(k)}  n={len(a["vals"])}')

# enrichment coverage
for t in ['U1', 'U2', 'U3', 'U4', 'G1', 'G2']:
    rows = [r for r in ROWS if r['task'] == t]
    miss_e0 = sum(1 for r in rows if r['e0'] is None)
    miss_db = sum(1 for r in rows if r['defocus_bin'] is None)
    print(f'{t}: n={len(rows)} miss_e0={miss_e0} miss_defocus={miss_db}')
