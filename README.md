# UniSTEM — evaluation release

Evaluation code and a sampled benchmark for **UniSTEM**, a dual-tower
Mixture-of-Transformers multimodal LLM for scanning / transmission electron
microscopy (SEM/TEM).

* **Paper:** <https://arxiv.org/abs/2611.40639>
* **Model weights:** <https://huggingface.co/LeonardoKong/UniSTEM>
* **Full test benchmark:** <https://huggingface.co/datasets/LeonardoKong/UniSTEM-bench>

The release contains the **complete evaluation code** — per-task validators,
the full metric layer, the coupled `noisy → denoise → task` chain, and the job
scripts — plus a **layout-identical sample of the benchmark** so every script
runs unchanged.

> **The bundled `data/` is a sample, not the full benchmark.** Use it to verify
> that the code runs; download the full benchmark from Hugging Face (§3) and
> `UNISTEM_DATA_ROOT` at it to reproduce the paper numbers.

---

## 1. Tasks

The release uses the paper's task names throughout (directories, module names,
output prefixes, metric JSON keys).

| paper | task | data dir / outputs | kind |
| --- | --- | --- | --- |
| **G1** | DPC field reconstruction | `g1_u4_field/`, `g1_u4_s*` | generation |
| **U4** | scalar parameters (`σ_p`, `σ_n`, `dDPC_Cmax`, `iDPC_Max`, `DPC_Mmax`) | `g1_u4_field/`, `g1_u4_s*` | understanding |
| **G2** | image denoising | `g2_denoise/`, `g2_s*` | generation |
| **U1** | vacancy point defects | `u1_vacancy/`, `u1/` | understanding |
| **U2** | structure and chemistry | `u2_structure/`, `u2_s*` | understanding |
| **U3** | dislocation / coordinate boxes | `u3_dislocation/`, `u3/` | understanding |

**G1 and U4 are two heads of one model pass**: the same worker predicts the DPC
field *and* the scalar JSON (conditioned on the reference field), so both are
scored from the same output directory. Legacy internal identifiers are still
accepted by `code/eval/release_paths.py::paper_task` when decoding old dumps.

## 2. Layout

```
code/eval/       per-task validators + shard_manifest.py + release_paths.py
code/metrics/    the full metric layer (CPU only, no re-inference)
code/chain/      chain_e2e_build.py — coupled-evaluation manifests
code/configs/    dataset yaml files consumed by the BAGEL data pipeline
code/tools/      sample_benchmark.py — rebuilds the sample from a full tree
data/            sampled benchmark (same layout / manifest names as the full set)
scripts/         env.sh, probe_runtime.sh, run_full_eval_8gpu.sh, run_metrics.sh,
                 run_chain_e2e.sh, submit_rjob.sh
```

Manifests store paths **relative to the data root**; nothing in the release
hard-codes an absolute path. The data root defaults to `./data`, the output
root to `./runs`.

## 3. What you must provide

The release ships no weights. Set:

| variable | meaning |
| --- | --- |
| `BAGEL_ROOT` | BAGEL code checkout (`modeling/`, `data/configs/`). Upstream: <https://github.com/ByteDance-Seed/BAGEL> |
| `MODEL_PATH` | base weights (`llm_config.json`, `vit_config.json`, `ae.safetensors`, tokenizer files) |
| `CHECKPOINT` | fine-tuned UniSTEM checkpoint (dir with `model.safetensors`, `ema.safetensors`, or sharded `model-*.safetensors` + `model.safetensors.index.json`) |
| `UNISTEM_DEPS` | *(optional)* dir holding `transformers449/` / `skimage0252/`, prepended to `PYTHONPATH` |
| `UNISTEM_DATA_ROOT` / `UNISTEM_OUT` | *(optional)* data root (`./data`) / output root (`./runs`) |
| `UNISTEM_MANIFEST_G1_U4/G2/U1/U2/U3` | *(optional)* the five manifest slots every stage runs on (resolved in `scripts/env.sh`) |
| `UNISTEM_MODEL_LABEL` | *(optional)* `"model"` label in aggregated metrics |

**Dependency pinning matters:** BAGEL needs `transformers` 4.49 APIs that 5.x
removed — keep the pinned versions of `requirements.txt` (and the
`transformers449/` overlay if your image ships 5.x).

### Weights and the full benchmark on Hugging Face

* **`LeonardoKong/UniSTEM`** (model) — the fine-tuned checkpoint (fp32,
  sharded `model-0000X-of-00002.safetensors` + index; every tensor bit-exact
  with the training master) **plus** the base configs. One download satisfies
  both `MODEL_PATH` and `CHECKPOINT`; sharded checkpoints load transparently.
* **`LeonardoKong/UniSTEM-bench`** (dataset) — the complete test split of every
  task as a single ~2.2 GiB zip; identical layout, manifest names and fields.

```bash
huggingface-cli download LeonardoKong/UniSTEM --local-dir ./model/UniSTEM
huggingface-cli download LeonardoKong/UniSTEM-bench --repo-type dataset --local-dir ./bench_dl
unzip bench_dl/UniSTEM-bench.zip -d .     # -> ./UniSTEM-bench/

export MODEL_PATH=$PWD/model/UniSTEM
export CHECKPOINT=$PWD/model/UniSTEM
export UNISTEM_DATA_ROOT=$PWD/UniSTEM-bench
# U1 / U2 default to the small chain-building subsets; point them at the full
# test manifests the paper numbers were computed on:
export UNISTEM_MANIFEST_U1=$UNISTEM_DATA_ROOT/u1_vacancy/val_manifest.json
export UNISTEM_MANIFEST_U2=$UNISTEM_DATA_ROOT/u2_structure/splits/val_manifest.json
```

## 4. Quick start

### 4.1 Pre-flight probe (1 GPU, no weights loaded)

Imports every released module, imports BAGEL, checks the five manifests and
that `$MODEL_PATH` / `$CHECKPOINT` resolve. Exits non-zero on any failure.

```bash
bash scripts/probe_runtime.sh          # on the target machine
bash scripts/submit_rjob.sh probe      # same thing as a batch job
```

### 4.2 Sanity check — one task, one GPU

```bash
source scripts/env.sh
python3 code/eval/u3_coord_validate_standalone.py \
  --checkpoint "$CHECKPOINT" --model_path "$MODEL_PATH" \
  --manifest "$UNISTEM_DATA_ROOT/u3_dislocation/val_manifest.json" \
  --output_dir "$UNISTEM_OUT/smoke_u3" \
  --images_dir "$UNISTEM_DATA_ROOT/u3_dislocation/images" \
  --dataset_config "$UNISTEM_CONFIG_DIR/sem_u3_dislocation.yaml" \
  --max_samples 4
```

This is **U3**; swap in any other validator the same way.

### 4.3 Full evaluation on 8 GPUs, then the metric layer

```bash
bash scripts/run_full_eval_8gpu.sh
bash scripts/run_metrics.sh "$UNISTEM_OUT/full_eval_latest"
```

Phase 1: **G2** denoising (4 shards, GPU 0–3) ∥ **U1** (GPU 4) ∥ **U2**
(2 shards, GPU 5–6) ∥ **U3** (GPU 7). Phase 2: **G1 + U4** on all 8 GPUs.
Each worker emits per-sample `metrics.json` plus visualisations; the metric
layer is post-hoc CPU work that re-derives the paper metrics into
`<eval_root>/metrics/` (`g1_u4_full.json`, `g2_full.json`, `u1_full.json`,
`u1_adaptive.json`, `u2_full.json`, `u3_full.json`) and a `summary.json`
carrying `paper_task`.

Useful knobs:

* `UNISTEM_MAX_SAMPLES=8` caps every task (per shard) for a smoke run;
  `bash scripts/submit_rjob.sh smoke|full|metrics` wraps the stages as jobs.
* Host memory is the binding constraint: every worker briefly holds ~2.5× the
  checkpoint on the CPU. `UNISTEM_STAGGER` (default 15 s per GPU index)
  staggers the cold starts; on smaller machines lower `UNISTEM_MAX_SAMPLES`
  or the shard count.

### 4.4 Coupled chain: `noisy → denoise → task`

```bash
bash scripts/run_chain_e2e.sh          # build manifests, then evaluate
bash scripts/run_chain_e2e.sh --build  # build manifests only
```

**G2** is the denoiser feeding the downstream heads. Each task is compared
under three conditions at matched SNRs: `clean` (oracle), `noisy`
(no denoiser), and `den` (the deployed chain). `UNISTEM_CHAIN_GPUS`,
`G1_U4_SNRS` and `VLM_SNRS` control the grid; the chain builder uses the
`val_manifest_quick.json` slots of U1 / U2.

## 5. Benchmark format

All manifests are JSON arrays. Path-valued fields are relative to
`UNISTEM_DATA_ROOT` (absolute paths also work).

* **G1 + U4** — `g1_u4_field/val_manifest_local.json`, four rows per sample id
  (modes `ABF`/`BF`/`HAADF`/`ADF`): `stem` (input PNG), `dpc_dir` (`DPCDir`
  PNG: HSV colour wheel, hue = direction), `ddpc`/`idpc` (always `null`, see
  §7), `scalars` (`sigma_p`, `sigma_n`, `DPC_Mmax`, `iDPC_Max`, `dDPC_Cmax`),
  prompts and chemistry metadata.
* **G2** — `g2_denoise/splits/val_manifest_local.json`, keyed by
  `(sample_id, mode, snr)`: `noisy`, `clean` (PNG paths), `snr` (**string**:
  `"2"`, `"5"`, `"10"`, `"20"`), `prompt`. Noise model:
  `λ(r) = s²·I(r)/I_max`, `K(r) ~ Poisson(λ)`, `I_noisy = (I_max/s²)·K(r)`,
  so the peak-pixel SNR equals `s`.
* **U1** — `u1_vacancy/val_manifest_quick.json`: `image`, `prompt`,
  `gt_coords` (JSON string of `[x, y]`), `vacancy_count`, `mode`, `batch`.
* **U2** — `u2_structure/splits/val_manifest_quick.json`: `image` (keeps its
  `<zone_axis>/` prefix), `gt_structure` (JSON string: `a, b, c, alpha, beta,
  gamma`), `gt_formula`, `gt_z_orientation`, `elements`. The prompt includes
  the simulation zone-axis label, which is distinct from the target
  `z_orientation` vector.
* **U3** — `u3_dislocation/val_manifest.json`: `image`, `gt_boxes` (JSON
  string), `box_count`, `mode`.

For U1 / U2 / U3, entries carry `image_src: null` and the validator resolves
the image as `<images_dir>/<image>`.

## 6. Evaluation protocol and metric layer

Each task has a validator pair — the `_standalone` variant loads the model
itself (what the job scripts call), the plain variant is driven by a caller
with the model resident. `shard_manifest.py` splits a manifest round-robin for
multi-GPU runs. `code/metrics/` then recomputes everything post-hoc:

| paper | validator | scored by (`*_full_metrics.py` unless noted) |
| --- | --- | --- |
| **G1** | `g1_u4_validate.py` | DPC component MAE/RMSE/R²/Pearson, vector & circular direction error at magnitude thresholds, per-image SSIM/PSNR |
| **U4** | `g1_u4_validate.py` | `sigma_p`/`sigma_n` regression in log10 space, derived scalars, bootstrap CIs |
| **G2** | `g2_validate.py` | SSIM / PSNR against the clean image, per SNR and mode |
| **U1** | `u1_validate.py` | precision/recall/F1 over a tolerance grid, count error (`u1_adaptive_metrics.py`: threshold-free variant) |
| **U2** | `u2_validate.py` | lattice relative error, formula / element / orientation accuracy with CIs |
| **U3** | `u3_coord_validate.py` | box matching at an IoU threshold, centre-distance statistics |

`compute_tables.py` / `extract_all.py` aggregate into paper tables.
`g1_reconstruct_fields.py` turns a `DPCDir` colour wheel back into
`dDPC`/`iDPC` fields. `sample_benchmark.py` rebuilds `data/` from a full tree
(deterministic per seed, size-budgeted):

```bash
python3 code/tools/sample_benchmark.py --src-root ./data_full --out-root ./data \
  --g1-u4-ids 64 --g2-ids 32 --g2-snrs 2,5,10 --u1 500 --u2 400 --u3 300 \
  --seed 20250601 --max-total-mb 185
```

## 7. Known limitations

1. `ddpc` / `idpc` are `null` throughout: the internal manifest references
   `dDPC`/`iDPC` PNGs that do not exist on disk, so those metrics are never
   populated; `g1_reconstruct_fields.py` is shipped as a code path with a
   placeholder scaling, not validated physics.
2. The bundled `data/` is sampled (G1/U4 256, G2 383, U1 500, U2 400, U3 300
   rows) — its metrics are not the paper numbers. `val_manifest_quick.json`
   keeps its name because the chain builder looks for it; in the full HF
   dataset it is a genuine small subset kept for that purpose.
3. `compute_tables.py` / `extract_all.py` expect the internal multi-run layout
   (environment-driven; degrade gracefully outside it).

## 8. Citation and licence

License: see `LICENSE` (research / non-commercial). If you use this release,
please cite the UniSTEM paper: <https://arxiv.org/abs/2611.40639>.

## Contact

Questions about the model, the benchmark or the evaluation code:
**leonardokong486@gmail.com**
