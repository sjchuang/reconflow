# reconflow

Unified 3D reconstruction pipeline supporting HLoc, COLMAP, 3DGRUT, and other
reconstruction backends through configurable workflows.

Video (or an image set) in, a trained 3D Gaussian radiance field exported as USD
out, in three stages that can be run together or one at a time.

| Stage | Does | Input | Output |
|---|---|---|---|
| `keyframe` | Selects sharp, well-separated frames with SuperPoint + SuperGlue | video | `<output>/images/` |
| `sfm` | HLoc sparse reconstruction (poses + point cloud), then COLMAP undistortion | `<output>/images/` | `<output>/sfm/undistorted/` |
| `render` | Trains a Gaussian field and exports USD; optionally refines it with ArtiFixer first | `<output>/sfm/undistorted/` | `<output>/render/` |

Everything runs inside a Docker container. Nothing is installed on the host.

## Quick start

```bash
git clone --recursive https://github.com/SJ-Chuang/reconflow.git
cd reconflow
./install.sh
./run.sh all --video data/clip.mp4 --output outputs/clip
```

If you cloned without `--recursive`:

```bash
git submodule update --init --recursive
```

## Layout

```
├── install.sh              # init submodules, apply patches, build the Docker image
├── run.sh                  # run the pipeline, whole or one stage at a time
├── config.yaml             # per-stage settings
├── src/
│   ├── keyframe.py         # stage 1
│   ├── sfm.py              # stage 2
│   ├── render.py           # stage 3: algorithm dispatch
│   ├── artifixer.py        # stage 3 backend: ArtiFixer refine + distill
│   ├── export_usdz.py      # export a 3DGRUT checkpoint to NuRec USD
│   ├── checkpoints.py      # inspect / repair the ArtiFixer checkpoint
│   ├── vgpu_patch.py       # vGPU allocator shim for a 3DGRUT tree
│   ├── artifixer_patch.py  # collapse duplicate cameras in ArtiFixer's distill input
│   ├── compare_renders.py  # score renders against the real images
│   └── hloc_matching.py    # debug tool: visualize matching between two images
├── docker/Dockerfile       # environment image (no project code baked in)
└── third_party/            # submodules, pinned to validated revisions
    ├── 3dgrut/                     # NVIDIA 3DGRUT
    ├── Hierarchical-Localization/  # HLoc (+ SuperGlue weights in its submodule)
    ├── ArtiFixer/                  # ArtiFixer (+ its own 3DGRUT fork)
    └── patches/                    # shim header + extra 3DGRUT configs
```

Not in git: `outputs/`, `.cache/` (~83 GB of Hugging Face models),
`checkpoints/` (~63 GB ArtiFixer weights), `data/`, `videos/`.

## Run

```bash
# everything
./run.sh all --video data/clip.mp4 --output outputs/clip

# skip key frame extraction and use an existing image set
./run.sh all --images data/frames --output outputs/frames

# one stage at a time (each reads the previous stage's output)
./run.sh keyframe --video data/clip.mp4 --output outputs/clip
./run.sh sfm      --output outputs/clip
./run.sh render   --output outputs/clip

# pick the render algorithm without editing the config
./run.sh render --output outputs/clip --algorithm artifixer --mode continue
```

Options: `--video`, `--images`, `--output`, `--config`, `--gpu` (default `0`),
`--algorithm`, `--mode`, `--shell` for an interactive shell. `./run.sh --help`
for the full list.

Host paths are mounted into the container at the *same* absolute path, so paths
behave exactly as on the host, and inputs outside the project mount
automatically. Stages run as the invoking user, so nothing is written as root.

Results land in `<output>/render/<dataset>-<timestamp>/`:

```
ckpt_last.pt              trained model
export_last_nurec.usdz    exported USD
metrics.json              PSNR / SSIM / LPIPS
ppisp_report/             per-camera post-processing report (PPISP only)
```

## Render algorithms

`render.algorithm` selects how the field is built:

| Algorithm | What it does |
|---|---|
| `3dgut` | 3DGRUT rasterization (default) |
| `3dgrt` | 3DGRUT OptiX ray tracing — for secondary rays (reflections, refraction) or non-pinhole cameras |
| `artifixer` | Refines the reconstruction with the ArtiFixer diffusion model, then distills a fresh field from the refined frames and exports that |

`render.mode` controls reuse: `continue` (default) resumes from existing
outputs, `replace` recomputes from the COLMAP dataset.

### Which one to use

**Use `3dgut` for dense captures.** On a 1350-view capture, ArtiFixer measurably
*degrades* the result — see [Findings](#findings). ArtiFixer earns its keep on
**sparse captures** (tens of views) or **extrapolated viewpoints** off the camera
path, where the views it synthesizes genuinely do not exist.

### Post-processing (PPISP)

`render.post_processing.method` defaults to `ppisp` — the Physically-Plausible
ISP, trained jointly with the field: per-frame exposure, per-camera vignetting
and CRF, per-frame colour correction, plus a controller CNN that predicts
exposure and colour for novel views. The `nurec` export authors it as Omniverse
SPG shader prims on every RenderProduct, so an SPG-capable viewer (Omniverse
Kit / RTX) reproduces the capture's look at render time; other USD viewers
ignore the prims and see the uncorrected field. A per-camera report lands in
`ppisp_report/` inside the run directory, alongside the checkpoint and the USD.

The last `n_distillation_steps` iterations (default 5000 of `n_iterations`,
itself 30000 by default) freeze the Gaussians and the PPISP parameters and train
only the controller. Set it to `0` to drop that phase and let the controller
train alongside everything else from 80% of the budget onward. Set
`use_controller: false` to skip the controller entirely — novel views then get
zero correction rather than predicted values.

Set `method: null` for the previous behaviour (no post-processing);
`linear-to-srgb` is a fixed transfer with nothing learned.

Two limits worth knowing:

- **PPISP cannot be added to a finished run.** Its optimizer and controller
  schedules span the whole `n_iterations` budget — the controller activates only
  after PPISP itself has taken `n_iterations - n_distillation_steps` steps — and
  a resume restores no PPISP state from a checkpoint that never had any. So
  `mode: continue` on a pre-PPISP checkpoint is refused rather than exporting an
  untrained ISP; use `mode: replace` or a fresh `--output`.
- **`artifixer` does not support it.** Its vendored 3DGRUT fork predates the
  `post_processing` module, so the setting is reported and ignored on that path.

`spg-runtime` is the only integration mode reachable from this pipeline: the
`nurec` exporter is constructed without config, so 3DGRUT's `export_usd.ppisp-*`
keys (including `sh-optimized`, which bakes PPISP into the SH coefficients for
non-SPG viewers) apply only to the standalone
`python -m threedgrut.export.scripts.export_usd` CLI.

### ArtiFixer

Four phases under `<output>/render/artifixer/`: `prepare` (reconstruction,
renders, captions, `split.json`) → `inference` (refined frames) → `distill`
(ArtiFixer3D) → `export`. Tunables live under `render.artifixer` in
`config.yaml`. `src/artifixer.py` exposes `--phases` so a single phase can be
re-run.

ArtiFixer vendors its **own 3DGRUT fork** (`thirdparty/3DGRUT-ArtiFixer`) with
the sparse/LPIPS configs its distillation needs. `src/artifixer.py` runs its
subprocesses with that fork on `PYTHONPATH` instead of `third_party/3dgrut`, so
the two never mix. Checkpoints are not interchangeable between them: the fork
sets `selected_indices_file` on the config stored inside the checkpoint, a key
that only exists in its own config tree.

### The ArtiFixer checkpoint

`checkpoints/artifixer-14b.pt` (~63 GB). The pipeline inspects it before doing
any work, so a truncated download fails in seconds rather than after the
reconstruction phase has burned GPU time.

```bash
python3 src/checkpoints.py --check                 # inspect only
python3 src/checkpoints.py --ensure                # download/repair if needed
./install.sh --skip-build --fetch-checkpoint       # same, via the installer
```

Existence, then size against the Hugging Face repo, then optionally sha256
(`--verify-hash`, slow). A suspect file is moved aside as `.bad`; downloads
resume rather than restart; an unreachable Hub does not block offline runs.

## Configuration

`config.yaml` sections map one-to-one onto the stage names — `keyframe`, `sfm`,
`render`. To pass 3DGRUT options not exposed there, call `src/render.py`
directly; it forwards anything after `--` to Hydra.

## Findings

Measured on a 1350-view capture, scored against the real images with
`src/compare_renders.py`:

| Field | PSNR | SSIM | LPIPS |
|---|---|---|---|
| ArtiFixer base — 46 anchors, 10k | 13.43 | 0.561 | 0.499 |
| ArtiFixer3D distilled (1M cap) | 15.38 | 0.635 | 0.409 |
| **3DGUT baseline (held-out views)** | **23.40** | **0.863** | **0.213** |

**ArtiFixer helps or hurts depending on the base it is given.** Same model, same
scene, opposite sign:

| base PSNR | after refinement | |
|---|---|---|
| 12.82 (weak base) | 13.99 | **+1.2 dB — helps** |
| 22.90 (strong base) | 21.83 | **−1.07 dB — hurts** |

A generative prior adds information where views are missing and replaces
accurate detail where they are not. A dense capture sits above that crossover.

Two contributing factors, both sparse-capture assumptions rather than bugs:
ArtiFixer reconstructs from only its anchor views (46 of 1350 by default), and
its distillation config caps the field at 1M gaussians where a direct 3DGUT fit
of the same scene reaches ~3.8M. `third_party/patches/configs/` raises that cap
for dense scenes.

Caveat on comparisons: a run trained with `test_split_interval=8` is scored on
held-out views, while a run trained on every view is scored on views it trained
on. Those two numbers are not comparable — check the overlap before ranking.

## Environment notes

The image adds, on top of the CUDA 13 / PyTorch base:

- **COLMAP 4.1.1**, built from source. `src/sfm.py` shells out to
  `colmap image_undistorter`, and Ubuntu 24.04 only packages COLMAP 3.9.1,
  which predates the `pycolmap >= 3.13` HLoc requires. Built statically with
  CUDA/GUI/ONNX off, since only CPU paths are used.
- **Python packages** the base lacks: `pycolmap`, `lightglue`, `piexif`,
  `simplejpeg`, `nvidia-ncore`, `viser`, `plotly`, `gdown`, `ppisp`, `peft`.

HLoc and 3DGRUT are *not* installed into the image — they are mounted from
`third_party/` and put on `PYTHONPATH`, so the source stays editable.

`tinycudann` and `kaolin` are omitted: the former is only reached by a lazy
import for `*_nht` configs, the latter only by `threedgrut_playground`.

### vGPU limitations

Developed on NVIDIA vGPU partitions (`RTX Pro 6000 Blackwell DC-96Q`), which do
not expose several low-level CUDA primitives. Each limitation is handled:

| Missing | Breaks | Handled by |
|---|---|---|
| memory pools (`cudaMallocAsync`) | both 3DGRUT tracers | `src/vgpu_patch.py` |
| virtual memory management | torch `expandable_segments` | runtime probe in `src/artifixer.py` |
| CUDA IPC | NCCL, so multi-GPU is unavailable | `--nproc` works only on non-vGPU hardware |

Separately, ArtiFixer emits one COLMAP camera per view with identical
intrinsics; 3DGRUT allocates ray tensors per camera, so a 1350-view scene
duplicates ~67 GB and is OOM-killed before reaching the GPU.
`src/artifixer_patch.py` collapses them losslessly.

All patches are applied by `install.sh`, are idempotent, and fail loudly rather
than silently no-op'ing if upstream changes shape. **Re-run `./install.sh` after
updating a submodule.** Opt out of the allocator shim with
`THREEDGRUT_NO_ALLOC_COMPAT=1`.

## Troubleshooting

**`keyframe` produces no frames.** Every frame failed the sharpness gate. Lower
`keyframe.min_blur_score`.

**`sfm` registers few images.** Increase `window_size` / `long_range_steps` for
wider baselines, or lower `keyframe.max_match_ratio` to keep more frames.

**Exit 137 / 247 during ArtiFixer.** Host OOM (SIGKILL). The inference phase
holds every view in host RAM alongside the ~56 GB model; bound it with
`render.artifixer.inference_pipeline: bidirectional` and
`bidirectional_chunk_size`.

**Rebuilding the CUDA extensions.** Cached in `.cache/torch_extensions/`; delete
it to force a rebuild.
