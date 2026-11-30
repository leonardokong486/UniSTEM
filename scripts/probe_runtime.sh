#!/usr/bin/env bash
# Cheap 1-GPU runtime probe: proves the container image can import BAGEL and the
# released evaluation code before spending 8 GPUs on a real run.
#
#   bash scripts/probe_runtime.sh          (normally launched via submit_rjob.sh probe)
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
rc=0

echo "===== host ====="
hostname || true
nvidia-smi -L 2>&1 | head -10 || true

echo "===== interpreter ====="
python3 -VV
python3 -c "import sys;print('exe:',sys.executable);print('path:');[print('  ',p) for p in sys.path if p]"

echo "===== versions (with the release PYTHONPATH) ====="
python3 - <<'PY' 2>&1 || rc=1
import importlib
import sys
bad = 0
for m in ("torch","transformers","tokenizers","numpy","PIL","scipy","skimage","safetensors","einops","yaml"):
    try:
        mod = importlib.import_module(m)
        print(f"  {m:14s} {getattr(mod,'__version__','?'):20s} {getattr(mod,'__file__','?')}")
    except Exception as e:
        bad += 1
        print(f"  {m:14s} FAILED: {type(e).__name__}: {e}")
sys.exit(1 if bad else 0)
PY

echo "===== released code imports (every library module) ====="
python3 - <<'PY' 2>&1
import importlib, os, pathlib, sys
for d in ("code/eval", "code/metrics"):
    sys.path.insert(0, str(pathlib.Path(os.environ["UNISTEM_ROOT"]) / d))
# script-style modules run work at import time; they are exercised by the real run
SKIP = {"compute_tables", "extract_all", "dump_eval_metrics"}
bad = 0
for d in ("code/eval", "code/metrics"):
    for p in sorted((pathlib.Path(os.environ["UNISTEM_ROOT"]) / d).glob("*.py")):
        if p.stem in SKIP:
            continue
        try:
            importlib.import_module(p.stem)
            print(f"  {p.stem:34s} ok")
        except BaseException as e:
            bad += 1
            print(f"  {p.stem:34s} FAILED: {type(e).__name__}: {e}")
print(f"  import failures = {bad}")
sys.exit(1 if bad else 0)
PY
[ $? -eq 0 ] || rc=1

echo "===== BAGEL import ====="
python3 - <<'PY' 2>&1 | tail -20
import traceback
import sys
bad = 0
for m, attr in (("modeling.bagel", "Bagel"), ("inferencer", "InterleaveInferencer"), ("data", None)):
    try:
        mod = __import__(m, fromlist=["*"])
        if attr and not hasattr(mod, attr):
            bad += 1
            print(f"  {m:12s} FAILED: {attr} missing")
        else:
            print(f"  {m:12s} ok" + (f" ({attr} present)" if attr else ""))
    except Exception:
        bad += 1
        print(f"  {m:12s} FAILED")
        traceback.print_exc()
sys.exit(1 if bad else 0)
PY
[ $? -eq 0 ] || rc=1

echo "===== weights sanity ====="
python3 - <<'PY' 2>&1
import os, sys
from pathlib import Path
bad = 0
base = Path(os.environ["MODEL_PATH"])
for f in ("llm_config.json", "vit_config.json", "ae.safetensors", "tokenizer.json"):
    p = base / f
    ok = p.is_file()
    bad += 0 if ok else 1
    print(f"  $MODEL_PATH/{f:18s} {'OK' if ok else 'MISSING'}")
ck = Path(os.environ["CHECKPOINT"])
if ck.is_dir():
    cand = [ck / "ema.safetensors", ck / "model.safetensors"]
    hit = next((c for c in cand if c.is_file()), None)
    idx = ck / "model.safetensors.index.json"
    import json as _json
    shards = sorted(set(_json.loads(idx.read_text())["weight_map"].values())) if idx.is_file() else []
    if hit is not None:
        print(f"  $CHECKPOINT        dir, weights={hit.name}"
              + f" size={hit.stat().st_size/2**30:.2f} GiB")
    elif shards:
        detail = ", ".join(f"{s} ({(ck / s).stat().st_size / 2**30:.2f} GiB)" for s in shards)
        print(f"  $CHECKPOINT        dir, sharded weights: {len(shards)} files: {detail}")
    else:
        print("  $CHECKPOINT        dir, weights=MISSING")
    bad += 0 if (hit is not None or shards) else 1
elif ck.is_file():
    print(f"  $CHECKPOINT        file size={ck.stat().st_size/2**30:.2f} GiB")
else:
    print(f"  $CHECKPOINT        MISSING: {ck}")
    bad += 1
print(f"  weight problems = {bad}")
sys.exit(1 if bad else 0)
PY
[ $? -eq 0 ] || rc=1

echo "===== data sanity ====="
python3 - <<'PY'
import json, os, sys
bad = 0
for var, fallback in (
    ("UNISTEM_MANIFEST_G1_U4", "g1_u4_field/val_manifest_local.json"),
    ("UNISTEM_MANIFEST_G2", "g2_denoise/splits/val_manifest_local.json"),
    ("UNISTEM_MANIFEST_U1", "u1_vacancy/val_manifest_quick.json"),
    ("UNISTEM_MANIFEST_U2", "u2_structure/splits/val_manifest_quick.json"),
    ("UNISTEM_MANIFEST_U3", "u3_dislocation/val_manifest.json"),
):
    p = os.environ.get(var) or os.path.join(os.environ["UNISTEM_DATA_ROOT"], fallback)
    ok = os.path.isfile(p)
    print(f"  {var:24s} {'OK' if ok else 'MISSING':7s} n={len(json.loads(open(p).read())) if ok else '-'}  {p}")
    bad += 0 if ok else 1
sys.exit(1 if bad else 0)
PY
[ $? -eq 0 ] || rc=1

echo "===== probe done rc=$rc ====="
exit "$rc"
