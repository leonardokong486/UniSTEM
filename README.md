# UniSTEM — evaluation release

Code and a sampled benchmark for **UniSTEM**, a dual-tower
Mixture-of-Transformers multimodal LLM for scanning / transmission electron
microscopy (SEM/TEM). The release contains:

* the **complete evaluation code** — per-task validators, the full metric layer,
  the coupled `noisy → denoise → task` chain, and the job scripts;
* a **sampled replica of the benchmark** — a few hundred samples per task with
  exactly the same directory layout, manifest filenames and field names as the
  internal benchmark, so every script runs unchanged.

> **This is a sample, not the full benchmark.** The released subset is meant for
> verifying that the code runs and that the metric layer reproduces, not for
> quoting paper numbers. `scripts/run_full_eval_8gpu.sh` reports metrics on the
> subset; the absolute values will differ from the paper. Download the full
> benchmark from Hugging Face (see §3.1), point `UNISTEM_DATA_ROOT` at it and
> override the two manifest slots listed there to reproduce the paper numbers.

---

## 1. Task naming

The release uses the paper's task names (**G1, G2** = generation,
**U1–U4** = understanding) throughout: data directories, module names, output
prefixes and metric JSON keys all use them.
`code/eval/release_paths.py::paper_task` still accepts the legacy internal
identifiers (`a1`, `a2`, `b1`, `b2_4`, `b5`) of earlier internal revisions, so
old result dumps keep decoding, but no script or path in this release uses
them. `task_table()` prints the legend below.

| paper | task | released under | kind |
| --- | --- | --- | --- |
| **G1** | DPC field reconstruction | `g1_u4_field/`, `g1_u4_s*` outputs | generation |
| **U4** | scalar parameters (`σ_p`, `σ_n`, `dDPC_Cmax`, `iDPC_Max`, `DPC_Mmax`) | `g1_u4_field/`, `g1_u4_s*` outputs | understanding |
| **G2** | image denoising | `g2_denoise/`, `g2_s*` outputs | generation |
| **U1** | vacancy point defects | `u1_vacancy/`, `u1/` outputs | understanding |
| **U2** | structure and chemistry | `u2_structure/`, `u2_s*` outputs | understanding |
| **U3** | dislocation / coordinate boxes | `u3_dislocation/`, `u3/` outputs | understanding |

**G1 and U4 are two heads of one model pass**: the same worker predicts the
DPC field *and* the scalar JSON, so both are scored from the same output
directory (`g1_u4_s<shard>` → `metrics/g1_u4_full.json`). The scalar head is
conditioned on the reference DPC field, which isolates the scalar regressor from
field-prediction error; no end-to-end variant that reads scalars off the
predicted field is part of this release.

## 2. Layout

```
UniSTEM_release/
├── code/
│   ├── eval/       per-task validators + shard_manifest.py + release_paths.py
│   ├── metrics/    the full metric layer (std-lib + numpy/PIL, CPU only)
│   ├── chain/      chain_e2e_build.py — builds the coupled-evaluation manifests
│   ├── configs/    dataset yaml files consumed by the BAGEL data pipeline
│   └── tools/      sample_benchmark.py — rebuilds this sample from a full tree
├── data/           sampled benchmark
│   ├── g1_u4_field/{images,dpcdir}/            + val_manifest_local.json   (G1, U4)
│   ├── g2_denoise/val_raw/             + splits/val_manifest_local.json (G2)
│   ├── u1_vacancy/images/                   + val_manifest_quick.json   (U1)
│   ├── u2_structure/images/                         + splits/val_manifest_quick.json (U2)
│   └── u3_dislocation/images/           + val_manifest.json         (U3)
└── scripts/        env.sh, run_full_eval_8gpu.sh, run_metrics.sh,
                    run_chain_e2e.sh, submit_rjob.sh
```

`data/` is a *layout-identical* subset of the internal benchmark: same
subdirectory names, same manifest filenames, same keys. Only the number of
entries and the path values differ — released manifests store paths **relative
to the data root** and `code/eval/release_paths.py` resolves them. Nothing in
the release hard-codes an absolute path: the data root defaults to `./data` and
the output root to `./runs`, both relative to the release.

## 3. What you must provide

The release does **not** ship model weights. Keep them under `./model` (or point
the variables anywhere else) and you never have to edit a script:

| variable | meaning |
| --- | --- |
| `BAGEL_ROOT` | BAGEL code checkout: the directory containing `modeling/` and `data/configs/`. Upstream: <https://github.com/ByteDance-Seed/BAGEL> |
| `MODEL_PATH` | BAGEL-7B-MoT base weights (`llm_config.json`, `vit_config.json`, `ae.safetensors`, tokenizer files) |
| `CHECKPOINT` | fine-tuned UniSTEM checkpoint directory containing `model.safetensors` |
| `UNISTEM_DEPS` | *(optional)* directory holding `transformers449/` and `skimage0252/`, prepended to `PYTHONPATH` |
| `UNISTEM_DATA_ROOT` | *(optional)* benchmark root, default `./data` |
| `UNISTEM_OUT` | *(optional)* output root, default `./runs` |
| `UNISTEM_MANIFEST_G1_U4/G2/U1/U2/U3` | *(optional)* the five manifest slots every stage runs on; resolved in `scripts/env.sh` from `UNISTEM_DATA_ROOT`, overridable for the full Hugging Face benchmark (§3.1) |
| `UNISTEM_MODEL_LABEL` | *(optional)* name recorded as `"model"` in the aggregated metrics, default: the directory that holds the checkpoint |

**Dependency pinning matters.** BAGEL uses `transformers` 4.x APIs that 5.x
removed (`config.pad_token_id`). If your image ships 5.x, place a 4.49 checkout
in `$UNISTEM_DEPS/transformers449` — `scripts/env.sh` prepends it.
`scikit-image` 0.25 is installed by `requirements.txt`; the optional
`skimage0252/` overlay can be used when the target image needs a separate copy.

```bash
export BAGEL_ROOT=./model/BAGEL
export MODEL_PATH=./model/BAGEL-7B-MoT
export CHECKPOINT=./model/checkpoints/0000000
export UNISTEM_DEPS=./model/deps      # optional
pip install -r requirements.txt
```

Run everything from the release root so the relative defaults resolve; any
variable above still accepts an absolute path.

### 3.1 Weights and the full benchmark on Hugging Face

The trained model and the **complete** test benchmark are published on
Hugging Face:

* **`LeonardoKong/UniSTEM`** (model) — the fine-tuned checkpoint (fp32, sharded
  as `model-00001-of-00002.safetensors`, `model-00002-of-00002.safetensors`
  plus `model.safetensors.index.json`; every tensor is bit-exact with the
  training master) **plus** the base configs it needs (`llm_config.json`,
  `vit_config.json`, `ae.safetensors`, the Qwen2 tokenizer files). One download
  satisfies both `MODEL_PATH` and `CHECKPOINT`; the validators load sharded
  checkpoints transparently.
* **`LeonardoKong/UniSTEM-bench`** (dataset) — the full test split of every
  task, shipped as a single `UniSTEM-bench.zip` (~2.2 GiB); inside it the
  layout, manifest filenames and field names match the bundled sample, with
  every path relative to the dataset root.

```bash
huggingface-cli download LeonardoKong/UniSTEM --local-dir ./model/UniSTEM
huggingface-cli download LeonardoKong/UniSTEM-bench --repo-type dataset --local-dir ./bench_dl
unzip bench_dl/UniSTEM-bench.zip -d .     # -> ./UniSTEM-bench/

export MODEL_PATH=$PWD/model/UniSTEM
export CHECKPOINT=$PWD/model/UniSTEM
export UNISTEM_DATA_ROOT=$PWD/UniSTEM-bench

# U1 / U2 default to the small chain-building subsets; point them at the
# full test manifests the paper numbers were computed on:
export UNISTEM_MANIFEST_U1=$UNISTEM_DATA_ROOT/u1_vacancy/val_manifest.json
export UNISTEM_MANIFEST_U2=$UNISTEM_DATA_ROOT/u2_structure/splits/val_manifest.json

bash scripts/run_full_eval_8gpu.sh && bash scripts/run_metrics.sh "$UNISTEM_OUT/full_eval_latest"
```

All five manifest slots (`UNISTEM_MANIFEST_G1_U4/G2/U1/U2/U3`, resolved in
`scripts/env.sh`) accept overrides the same way; the bundled sample needs none.
The `val_manifest_quick.json` files shipped in the dataset are genuine small
subsets kept for the coupled-chain builder (§4.4), which looks for exactly
those names.

## 4. Quick start

Everything below assumes the three required variables are exported.

### 4.0 Pre-flight probe — no weights loaded, one cheap GPU

Before spending GPU hours, run the probe. It loads no checkpoint: it prints the
interpreter, the resolved version of every library on `PYTHONPATH`, imports
**every** library module under `code/eval` and `code/metrics`, imports the BAGEL
model code, checks that the five released manifests are present, and verifies
that `$MODEL_PATH` supplies the base configs/tokenizer/`ae.safetensors` and that
`$CHECKPOINT` actually resolves to a weights file (a wrong checkpoint path is
the one mistake that otherwise only surfaces minutes later inside every worker).

```bash
bash scripts/probe_runtime.sh                       # on the target machine
bash scripts/submit_rjob.sh probe                   # same thing as a batch job
```

It exits non-zero if any import fails or a weight path is missing, so a green
run is a hard prerequisite for the stages below.

### 4.1 Sanity check — one task, one GPU

```bash
source scripts/env.sh

python3 code/eval/u3_coord_validate_standalone.py \
  --checkpoint "$CHECKPOINT" --model_path "$MODEL_PATH" \
  --manifest "$UNISTEM_DATA_ROOT/u3_dislocation/val_manifest.json" \
  --output_dir "$UNISTEM_OUT/smoke_b5" \
  --images_dir "$UNISTEM_DATA_ROOT/u3_dislocation/images" \
  --dataset_config "$UNISTEM_CONFIG_DIR/sem_u3_dislocation.yaml" \
  --max_samples 4
```

This is **U3**; swap in any other validator the same way. Each writes
`metrics.json` (per-sample records) plus visualisations into `--output_dir`.

### 4.2 Full evaluation on 8 GPUs

```bash
bash scripts/run_full_eval_8gpu.sh
```

Two phases, each saturating all eight devices:

| phase | GPU 0–3 | GPU 4–6 | GPU 7 |
| --- | --- | --- | --- |
| 1 | **G2** denoising, 4 shards | **U1** vacancy (4) / **U2** structure shards (5–6) | **U3** dislocation |
| 2 | **G1 + U4** G1+U4 field + scalars, 8 shards (all GPUs) | | |

The G1+U4 pass runs eight shards in phase 2 because it is the only task with both
a generation head and a scalar head; each worker emits the field prediction, the
scalar JSON and the visualisations for its own shard.

Cap every task for a smoke run with `UNISTEM_MAX_SAMPLES=8` — the cap is applied
per shard file, so an N-shard task ends up with `8 * N` samples. The result root
is printed at the end and linked as `$UNISTEM_OUT/full_eval_latest`.

Host memory is the binding constraint, not the devices. Every worker builds a
full fp32 copy of the base model on the CPU and then loads the checkpoint on top
of it, so a single worker transiently needs roughly 2.5x the checkpoint size.
Two knobs keep that inside the machine:

| variable | default | effect |
| --- | --- | --- |
| `UNISTEM_STAGGER` | `15` | seconds of extra delay per GPU index before a worker starts (`sleep gpu*STAGGER`), so the eight cold starts do not overlap. `0` disables it. |
| `UNISTEM_MEM` / `UNISTEM_CPUS` | `900000` / `128` | resources requested by `submit_rjob.sh` for the eight-GPU stages. |

With the defaults the peak host footprint stays near two concurrent loads and
adds at most ~1.75 min per phase. If your machine is smaller, lower
`UNISTEM_MAX_SAMPLES` or reduce the number of shards rather than the stagger.

### 4.3 Full metric layer

```bash
bash scripts/run_metrics.sh "$UNISTEM_OUT/full_eval_latest"
```

This is pure CPU work — no GPU, no re-inference. It reads the per-sample
`metrics.json` already written by the validators and re-derives the paper
metrics, writing `<eval_root>/metrics/*.json` and a `summary.json` whose entries
carry the paper task name in `paper_task`:

| output file | paper task |
| --- | --- |
| `g1_u4_full.json` | G1 + U4 |
| `g2_full.json` | G2 |
| `u1_full.json`, `u1_adaptive.json` | U1 |
| `u2_full.json` | U2 |
| `u3_full.json` | U3 |

Because it is post-hoc it can be re-run with new metrics added without touching
inference, and `bash scripts/submit_rjob.sh metrics` runs exactly this stage as
a cheap one-GPU batch job. Individual worker logs are kept in
`<eval_root>/logs/` so they can never collide with the `g2_s*`/`u2_s*` shard
directory names that the metric layer discovers.

### 4.4 Coupled chain: `noisy → denoise → task`

```bash
bash scripts/run_chain_e2e.sh          # build manifests, then evaluate
bash scripts/run_chain_e2e.sh --build  # build manifests only
```

Here **G2** is the denoiser feeding the understanding heads. For each task three
conditions are compared at matched SNRs:

| condition | meaning |
| --- | --- |
| `clean` | oracle upper bound: ground-truth high-SNR image, no denoiser |
| `noisy` | lower bound: the degraded image goes straight to the task model |
| `den` | the deployed chain: G2 restoration feeds the task model |

`UNISTEM_CHAIN_GPUS` (default `0 1 2 3 4 5 6 7`) controls the G2 sharding;
downstream passes run one at a time on its first device. `G1_U4_SNRS` (default
`2 10`) and `VLM_SNRS` (default `5 10`) select the SNR grid.

### 4.5 Batch-job submission

```bash
bash scripts/submit_rjob.sh probe     # imports only, one GPU, no weights
bash scripts/submit_rjob.sh smoke     # 8 samples per task
bash scripts/submit_rjob.sh full      # full released subset + metrics
bash scripts/submit_rjob.sh metrics   # metric layer only, on an existing root
```

The script itself is cluster-agnostic: mount, image and quota group are read
from the environment, and no flag is emitted for a variable you leave unset.

| variable | meaning |
| --- | --- |
| `UNISTEM_RJOB_MOUNT` | `<scheme>://<filesystem>/<project>:<mountpoint>` — storage the release and weights live on (comma-separated for several) |
| `UNISTEM_RJOB_IMAGE` | container image to run |
| `UNISTEM_RJOB_GROUP` | quota / charged group to bill the job to |
| `UNISTEM_RJOB_PRIORITY` | scheduler priority, default `9` |
| `UNISTEM_RJOB_ARGS` | extra raw flags appended to the submit command |
| `UNISTEM_CONTAINER_ROOT` | path of the release *inside* the container, when the scheduler maps it somewhere else (default: same path as on the host) |

## 5. Benchmark format

All manifests are JSON arrays of objects. Path-valued fields are relative to
`UNISTEM_DATA_ROOT` in the released files; absolute paths also work, which is
what the internal benchmark uses.

### 5.1 G1 + U4 — DPC field reconstruction and scalar parameters (G1+U4)

`g1_u4_field/val_manifest_local.json` — four rows per sample id, one per mode
(`ABF`, `BF`, `HAADF`, `ADF`).

| key | meaning |
| --- | --- |
| `sample_id`, `mode` | identity |
| `stem` | bright-field image PNG (G1 input) |
| `dpc_dir` | `DPCDir` PNG: HSV colour wheel, hue = direction, value = normalised magnitude (G1 target, U4 scalar input) |
| `ddpc`, `idpc` | **always `null` in this release** — see §8 |
| `scalars` | `{sigma_p, sigma_n, DPC_Mmax, iDPC_Max, dDPC_Cmax}` (U4 target) |
| `image_prompt`, `scalar_prompt`, `formula`, `elements` | prompts and chemistry metadata |

### 5.2 G2 — denoising generation (G2)

`g2_denoise/splits/val_manifest_local.json`, keyed by `(sample_id, mode, snr)`.

| key | meaning |
| --- | --- |
| `noisy` | Poisson-degraded PNG at the given `snr` |
| `clean` | the corresponding high-SNR ground truth |
| `snr` | **string** (`"2"`, `"5"`, `"10"`, `"20"`) |
| `prompt` | restoration instruction |

Noise model: `lambda(r) = s^2 · I(r) / I_max`, `K(r) ~ Poisson(lambda)`,
`I_noisy = (I_max / s^2) · K(r)`, so the peak-pixel SNR equals `s`.

### 5.3 U1 — vacancy point detection / counting (U1)

`u1_vacancy/val_manifest_quick.json` — `image`, `prompt`, `gt_coords` (JSON
string of `[x, y]` pairs), `vacancy_count`, `mode`, `batch`.

### 5.4 U2 — structure and chemistry (U2)

`u2_structure/splits/val_manifest_quick.json` — `image` (keeps its `<zone_axis>/`
prefix), `prompt`, `gt_structure` (JSON string with `a, b, c, alpha, beta,
gamma`), `gt_formula`, `gt_z_orientation`, `elements`.

The prompt includes the simulation zone-axis directory label (for example,
`Zone axis: 001`). This label is distinct from the target `z_orientation`
vector and need not match it.

### 5.5 U3 — dislocation box detection (U3)

`u3_dislocation/val_manifest.json` — `image`, `prompt`, `gt_boxes`
(JSON string), `box_count`, `mode`.

For U1 / U2 / U3 an entry carries `image_src: null`; the validators then look
the image up as `<--images_dir>/<image>`.

## 6. Evaluation protocol

| paper | benchmark | validator | scored by |
| --- | --- | --- | --- |
| **G1** | `g1_u4_validate.py`, `g1_u4_validate_standalone.py` | DPC field SSIM/PSNR, vector error, direction / magnitude agreement |
| **U4** | `g1_u4_validate.py`, `g1_u4_validate_standalone.py` | `sigma_p`/`sigma_n` regression in log10 space, derived scalars |
| **G2** | `g2_validate.py`, `g2_validate_standalone.py` | SSIM / PSNR against the clean image |
| **U1** | `u1_validate.py`, `u1_validate_standalone.py` | precision / recall / F1 with a distance tolerance, count error, adaptive-threshold variant |
| **U2** | `u2_validate.py`, `u2_validate_standalone.py` | lattice-parameter relative error, formula and zone-axis accuracy |
| **U3** | `u3_coord_validate.py`, `u3_coord_validate_standalone.py` | box matching at an IoU threshold, centre-distance error |

Each validator has two entry points: the `_standalone` variant loads the model
itself and is what the job scripts call; the plain variant is driven by a
caller that already has the model resident. `shard_manifest.py` splits a
manifest round-robin into `shard_<i>.json` for multi-GPU runs.

## 7. Full metric layer

`code/metrics/` recomputes everything from the per-sample outputs:

| script | paper task | produces |
| --- | --- | --- |
| `g1_u4_full_metrics.py` | G1 + U4 | DPC component MAE/RMSE/R²/Pearson, vector error, circular direction error at 5/10/20 % magnitude thresholds, magnitude-weighted angle error, scalar regressions with bootstrap CI |
| `g2_full_metrics.py` | G2 | generation metrics aggregated per SNR and mode |
| `u1_full_metrics.py` | U1 | precision/recall/F1 over a tolerance grid, recall-vs-tolerance curve, inner-region variant (10 px border excluded) |
| `u1_adaptive_metrics.py` | U1 | threshold-free adaptive detection metrics |
| `u2_full_metrics.py` | U2 | lattice / formula / orientation accuracy with confidence intervals |
| `u3_full_metrics.py` | U3 | box precision/recall/IoU sweep, centre-distance statistics, inner-region variant |
| `g1_neighborhood_ssim.py` | G1 | local SSIM neighbourhood analysis |
| `compute_tables.py`, `extract_all.py` | all | aggregate the above into paper tables |

`g1_reconstruct_fields.py` turns a `DPCDir` colour-wheel image back into
`dDPC`/`iDPC` fields. In this release its body is a **placeholder scaling**, not
the confirmed reconstruction physics — see §8.

## 8. Known limitations

1. **`ddpc` / `idpc` are `null`.** The internal manifest references per-sample
   `dDPC`/`iDPC` PNGs that do not exist on disk, so the reconstruction-SSIM
   numbers are never populated. The release reproduces that faithfully:
   `ddpc`/`idpc` are `null` and `g1_u4_validate.py` skips those metrics.
2. **`g1_reconstruct_fields.py` is a stub.** It scales `DPCDir` by the manifest
   coefficients rather than inverting the colour wheel properly. It is shipped
   for completeness of the code path, not as a validated reconstruction.
3. **The benchmark is sampled.** G1 and U4 share 256 records; G2 has 383,
   U1 has 500, U2 has 400, and U3 has all 300 test records. Metrics on this
   subset are not the paper numbers.
4. **`u1_vacancy/val_manifest_quick.json` and
   `u2_structure/splits/val_manifest_quick.json` are the *sample*.** The filenames are
   kept because the chain builder looks for exactly those names. They hold 500
   and 400 entries here, not the internal 49 and 37.
5. **`compute_tables.py` / `extract_all.py`** expect the internal multi-run
   results layout; they are environment-driven (`UNISTEM_ROOT`,
   `UNISTEM_RUNS_DIR`, `UNISTEM_DATA_ROOT`, `UNISTEM_RESULTS_DIR`) and degrade
   gracefully outside it.
6. One G1+U4 source directory contains a few zero-byte PNGs upstream;
   `code/tools/sample_benchmark.py` filters anything under 1 KiB, so the
   released subset is clean.

## 9. Rebuilding the sample

`code/tools/sample_benchmark.py` is the exact tool used to produce `data/` from
the full internal benchmark. It is deterministic for a given seed and enforces a
total-size budget.

```bash
python3 code/tools/sample_benchmark.py \
  --src-root ./data_full \
  --out-root ./data \
  --g1-u4-ids 64 --g2-ids 32 --g2-snrs 2,5,10 \
  --u1 500 --u2 400 --u3 300 \
  --seed 20250601 --max-total-mb 185
```

Add `--dry-run` to print the size budget without copying. It also rewrites every
path relative to the data root, clears `image_src`, drops entries whose files
are missing or truncated, and re-verifies the emitted manifests.

## 10. Citation and licence

See `LICENSE`. If you use this release, please cite the UniSTEM paper.

## Contact

Questions about the model, the benchmark or the evaluation code: **leonardokong486@gmail.com**

