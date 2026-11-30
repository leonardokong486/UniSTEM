"""Print a compact view of every per-directory metrics.json under the given roots.

Usage:  python3 dump_eval_metrics.py <eval_root> [<eval_root> ...]

Paper task names:  G1 = G1+U4 DPC field, U4 = G1+U4 scalar parameters,
G2 = G2 denoising, U1 = U1 vacancy, U2 = U2 structure, U3 = U3 dislocation.
"""
import json
import os
import sys


def dump(root):
    print("==== " + root + " ====")
    found = False
    for name in sorted(os.listdir(root)):
        p = os.path.join(root, name, "metrics.json")
        if not os.path.isfile(p):
            continue
        found = True
        d = json.load(open(p))
        scalars = {}
        for k, v in d.items():
            if isinstance(v, (int, float, bool, str)):
                scalars[k] = round(v, 4) if isinstance(v, float) else v
            elif isinstance(v, dict) and len(v) <= 12 and all(
                isinstance(x, (int, float)) for x in v.values()
            ):
                scalars[k] = {kk: round(vv, 4) for kk, vv in v.items()}
        print("-- " + name + ": " + json.dumps(scalars, ensure_ascii=False))
    if not found:
        print("-- no metrics.json found")


for root in sys.argv[1:]:
    dump(root)