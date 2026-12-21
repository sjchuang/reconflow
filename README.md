# reconflow

Unified 3D reconstruction pipeline supporting HLoc, COLMAP, 3DGRUT, and other
reconstruction backends through configurable workflows.

Video (or an image set) in, a trained 3D Gaussian radiance field exported as USD
out, in three stages that can be run together or one at a time.

| Stage | Does | Input | Output |
|---|---|---|---|
| `keyframe` | Selects sharp, well-separated frames with SuperPoint + SuperGlue | video | `<project>/images/` |
| `sfm` | HLoc sparse reconstruction (poses + point cloud), then COLMAP undistortion | `<project>/images/` | `<project>/sfm/undistorted/` |
| `render` | Trains a Gaussian field and exports USD | `<project>/sfm/undistorted/` | `<project>/render/` |

`<project>` is the directory passed as `--project`: every stage writes its
results there and reads the previous stage's from there.

Everything runs inside a Docker container. Nothing is installed on the host.

## Quick start

```bash
git clone https://github.com/SJ-Chuang/reconflow.git
cd reconflow
./install.sh
./run.sh all --video data/clip.mp4 --project outputs/clip
```

`install.sh` initialises the submodules (recursively) itself, so a plain clone
is enough.

## Layout

```
├── install.sh              # init submodules, apply patches, build the Docker image
├── run.sh                  # run the pipeline, whole or one stage at a time
├── config.yaml             # per-stage settings
├── src/
│   ├── keyframe.py         # stage 1
│   ├── sfm.py              # stage 2
│   ├── render.py           # stage 3
│   ├── vgpu_patch.py       # vGPU allocator shim for a 3DGRUT tree
│   ├── ppisp_report_patch.py  # stop 3DGRUT writing ppisp_report/
│   ├── compare_renders.py  # score renders against the real images
│   └── hloc_matching.py    # debug tool: visualize matching between two images
├── docker/Dockerfile       # environment image (no project code baked in)
└── third_party/            # submodules, pinned to validated revisions
    ├── 3dgrut/                     # NVIDIA 3DGRUT
    ├── Hierarchical-Localization/  # HLoc (+ SuperGlue weights in its submodule)
    └── patches/                    # vGPU allocator shim header
```

Not in git: `outputs/`, `.cache/`, `data/`, `videos/`.

## Run

```bash
# everything
./run.sh all --video data/clip.mp4 --project outputs/clip

# skip key frame extraction and use an existing image set
./run.sh all --images data/frames --project outputs/frames

# one stage at a time (each reads the previous stage's output)
./run.sh keyframe --video data/clip.mp4 --project outputs/clip
./run.sh sfm      --project outputs/clip
./run.sh render   --project outputs/clip

# pick the render algorithm without editing the config
./run.sh render --project outputs/clip --algorithm 3dgrt --mode replace
```

Options: `--video`, `--images`, `--project`, `--config`, `--gpu` (default `0`),
`--algorithm`, `--mode`, `--shell` for an interactive shell. `./run.sh --help`
for the full list.

Host paths are mounted into the container at the *same* absolute path, so paths
behave exactly as on the host, and inputs outside the project mount
automatically. Stages run as the invoking user, so nothing is written as root.

Results land in `<project>/render/<dataset>-<timestamp>/`:

```
ckpt_last.pt              trained model
export_last_nurec.usdz    exported USD
metrics.json              PSNR / SSIM / LPIPS
```

## Render algorithms

`render.algorithm` selects how the field is built:

| Algorithm | What it does |
|---|---|
| `3dgut` | 3DGRUT rasterization (default) |
| `3dgrt` | 3DGRUT OptiX ray tracing — for secondary rays (reflections, refraction) or non-pinhole cameras |

`render.mode` controls reuse: `continue` (default) resumes from existing
outputs, `replace` recomputes from the COLMAP dataset.

### Post-processing

`render.post_processing.method` defaults to `ppisp` — the Physically-Plausible
ISP, trained jointly with the field: per-frame exposure, per-camera vignetting
and CRF, per-frame colour correction, plus a controller CNN that predicts
exposure and colour for novel views. The `nurec` export authors it as Omniverse
SPG shader prims on every RenderProduct, so an SPG-capable viewer (Omniverse
Kit / RTX) reproduces the capture's look at render time; other USD viewers
ignore the prims and see the uncorrected field.

The last `n_distillation_steps` iterations (default 5000 of `n_iterations`,
itself 30000 by default) freeze the Gaussians and the PPISP parameters and train
only the controller. Set it to `0` to drop that phase and let the controller
train alongside everything else from 80% of the budget onward. Set
`use_controller: false` to skip the controller entirely — novel views then get
zero correction rather than predicted values.

Set `method: null` for the previous behaviour (no post-processing);
`linear-to-srgb` is a fixed transfer with nothing learned.

**PPISP cannot be added to a finished run.** Its optimizer and controller
schedules span the whole `n_iterations` budget — the controller activates only
after PPISP itself has taken `n_iterations - n_distillation_steps` steps — and
a resume restores no PPISP state from a checkpoint that never had any. So
`mode: continue` on a pre-PPISP checkpoint is refused rather than exporting an
untrained ISP; use `mode: replace` or a fresh `--project`.

`spg-runtime` is the only integration mode reachable from this pipeline: the
`nurec` exporter is constructed without config, so 3DGRUT's `export_usd.ppisp-*`
keys (including `sh-optimized`, which bakes PPISP into the SH coefficients for
non-SPG viewers) apply only to the standalone
`python -m threedgrut.export.scripts.export_usd` CLI.

## Configuration

`config.yaml` sections map one-to-one onto the stage names — `keyframe`, `sfm`,
`render`. To pass 3DGRUT options not exposed there, call `src/render.py`
directly; it forwards anything after `--` to Hydra.

## Comparing runs

`src/compare_renders.py` scores render directories against the real images on
PSNR / SSIM / LPIPS, over the views every run has in common.

A run trained with `test_split_interval=8` is scored on held-out views, while a
run trained on every view is scored on views it trained on. Those two numbers
are not comparable — check the overlap before ranking.

## Environment notes

`docker/Dockerfile` builds the image from the public NGC PyTorch image
(`nvcr.io/nvidia/pytorch:25.04-py3`, Ubuntu 24.04 / Python 3.12); nothing has to
be built or pulled beforehand. Override it with `BASE_IMAGE=<image> ./install.sh`.
On top of the base it installs:

- **CUDA 13.0 toolkit and `torch 2.11.0+cu130`**, replacing the base's CUDA 12
  pair. 3DGRUT JIT-compiles its tracers with `nvcc` against the installed torch,
  so the two have to match, and cu130 carries the sm_120 (Blackwell) kernels.
- **`slangc`**, which 3DGUT shells out to for its Slang kernels.
- **COLMAP 4.1.1**, built from source. `src/sfm.py` shells out to
  `colmap image_undistorter`, and Ubuntu 24.04 only packages COLMAP 3.9.1,
  which predates the `pycolmap >= 3.13` HLoc requires. Built statically with
  CUDA/GUI/ONNX off, since only CPU paths are used.
- **Python dependencies** of 3DGRUT and HLoc — `pycolmap`, `lightglue`,
  `kornia`, `hydra-core`, `nvidia-ncore`, `usd-core`, `ppisp`, `fused-ssim`,
  OpenCV with FFmpeg, and the rest listed in the Dockerfile.

HLoc and 3DGRUT are *not* installed into the image — they are mounted from
`third_party/` and put on `PYTHONPATH`, so the source stays editable. After
moving the 3DGRUT submodule, check its `pyproject.toml` and
`scripts/install_slangc.sh` against the Dockerfile.

`tinycudann` and `kaolin` are omitted: the former is only reached by a lazy
import for `*_nht` configs, the latter only by `threedgrut_playground`.

### vGPU limitations

Developed on NVIDIA vGPU partitions (`RTX Pro 6000 Blackwell DC-96Q`), which do
not expose several low-level CUDA primitives. Each limitation is handled:

| Missing | Breaks | Handled by |
|---|---|---|
| memory pools (`cudaMallocAsync`) | both 3DGRUT tracers | `src/vgpu_patch.py` |
| CUDA IPC | NCCL, so multi-GPU is unavailable | single-GPU training only |

`install.sh` also applies `src/ppisp_report_patch.py`, which stops 3DGRUT from
writing a `ppisp_report/` directory after every run; upstream has no config key
for it.

Both patches are applied by `install.sh`, are idempotent, and fail loudly rather
than silently no-op'ing if upstream changes shape. **Re-run `./install.sh` after
updating a submodule.** Opt out of the allocator shim with
`THREEDGRUT_NO_ALLOC_COMPAT=1`.

## Troubleshooting

**`keyframe` produces no frames.** Every frame failed the sharpness gate. Lower
`keyframe.min_blur_score`.

**`sfm` registers few images.** Increase `window_size` / `long_range_steps` for
wider baselines, or lower `keyframe.max_match_ratio` to keep more frames.

**Rebuilding the CUDA extensions.** Cached in `.cache/torch_extensions/`; delete
it to force a rebuild.
