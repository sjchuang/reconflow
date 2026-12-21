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
| `dense` | Optional: densifies the SfM point cloud for viewing and export | `<project>/sfm/undistorted/` | `<project>/dense/` |

`<project>` is the directory passed as `--project`: every stage writes its
results there and reads the previous stage's from there.

Everything runs in a Python virtual environment that `install.sh` creates in
`.venv/`. Nothing is installed outside the project directory.

## Quick start

```bash
git clone https://github.com/SJ-Chuang/reconflow.git
cd reconflow
./install.sh
./run.sh all --video data/clip.mp4 --project outputs/clip
```

`install.sh` initialises the submodules (recursively) itself, so a plain clone
is enough. The host has to provide:

- **Python >= 3.11** with the `venv` module
- **CUDA 13.0 toolkit** (`nvcc` on `PATH`, or `CUDA_HOME` set) and a C++
  compiler — 3DGRUT compiles its tracers on the machine it runs on
- an NVIDIA driver recent enough for CUDA 13; `3dgrt` also uses the OptiX
  runtime that ships with the driver

## Layout

```
├── install.sh              # init submodules, apply patches, create .venv
├── run.sh                  # run the pipeline, whole or one stage at a time
├── config.yaml             # per-stage settings
├── requirements.txt        # Python dependencies installed into .venv
├── src/
│   ├── keyframe.py         # stage 1
│   ├── sfm.py              # stage 2
│   ├── render.py           # stage 3
│   ├── metric_scale.py     # scale a reconstruction to metres from an AprilTag
│   ├── dense.py            # optional stage: densify the SfM point cloud
│   ├── viewer.py           # browse a project: key frames, point cloud, rendering
│   ├── vgpu_patch.py       # vGPU allocator shim for a 3DGRUT tree
│   ├── ppisp_report_patch.py  # stop 3DGRUT writing ppisp_report/
│   ├── compare_renders.py  # score renders against the real images
│   └── hloc_matching.py    # debug tool: visualize matching between two images
└── third_party/            # submodules, pinned to validated revisions
    ├── 3dgrut/                     # NVIDIA 3DGRUT
    ├── Hierarchical-Localization/  # HLoc (+ SuperGlue weights in its submodule)
    └── patches/                    # vGPU allocator shim header
```

Not in git: `.venv/`, `outputs/`, `.cache/`, `data/`, `videos/`.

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

# optional: a denser point cloud than SfM gives (needs only the sfm stage)
./run.sh dense --project outputs/clip

# look at the result
./run.sh viewer --project outputs/clip
```

Options: `--video`, `--images`, `--project`, `--config`, `--gpu` (default `0`),
`--algorithm`, `--mode`, `--shell` for an interactive shell with the pipeline
environment active. `./run.sh --help` for the full list.

## Viewer

```bash
./run.sh viewer --project outputs/clip
```

Serves an interactive 3D view of the project at `http://localhost:8080` and
opens it in the browser when a display is available. It shows whatever the
project contains so far, so it is useful after any stage:

| Layer | Needs | Shows |
|---|---|---|
| Key frames | `keyframe` | Each frame as a camera frustum at its SfM pose, with a preview in the side panel. Before `sfm` has run, a plain gallery. |
| Point cloud | `sfm` | The sparse reconstruction, or the densified one once `dense` has run; switch between them under *Source*. |
| Rendering | `render` | The trained field, rendered live from the browser camera with the newest checkpoint and its post-processing. |

Click a frustum, or pick a frame and press *View from this key frame*, to stand
exactly where that photo was taken: the rendering behind is then directly
comparable with the photo in the side panel. Frusta the camera is standing
inside are hidden while it is there, since their image planes would otherwise
cover the view.

`--port` changes the port. The viewer listens on `127.0.0.1` only; pass
`--host 0.0.0.0` to open it from another machine, or forward the port over SSH.
The rendering layer loads the checkpoint onto the GPU selected with `--gpu`.

Results land in `<project>/render/<dataset>-<timestamp>/`:

```
ckpt_last.pt              trained model
export_last_nurec.usdz    exported USD
metrics.json              PSNR / SSIM / LPIPS
```

## SfM pairing

`sfm.pairing` chooses which images the sfm stage matches against each other:

| Pairing | Matches | Use for |
|---|---|---|
| `sequential` (default) | Each image with its neighbours in file order: the next `window_size` images, those `long_range_steps` ahead, and (with `quadratic`) those 64, 128, … ahead. About N log N pairs. | Frames extracted from a video. |
| `exhaustive` | Every image with every other. N·(N−1)/2 pairs. | Unordered image sets, and footage that returns to places it has already seen — sequential pairing links those only by chance. |

```bash
./run.sh sfm --project outputs/clip --pairing exhaustive
```

`--pairing` overrides the config for one run. Exhaustive pairing does not
scale: 80 images are 3,160 pairs, 500 are about 125k, 2000 about 2M.

An existing reconstruction is reused only when it was built from the same
pairs, so changing the pairing (or the sequential window) on a finished project
recomputes the reconstruction. `render` and `dense` results are then out of
date: `render` notices and retrains on its next run, `dense` has to be run
again by hand.

## Metric scale

SfM recovers a scene only up to an unknown scale factor. An AprilTag of known
size in the footage fixes it:

```bash
./run.sh sfm --project outputs/clip --tag-size 0.10
```

`--tag-size` (or `sfm.tag_size` in the config) is the side of the tag's black
square in metres, measured on the print, without the white margin. The sfm
stage then finds the tag in every image that shows it, triangulates its four
corners with the SfM camera poses, and scales the undistorted reconstruction
so that one unit is one metre. Everything built on it follows: the rendering,
the exported USD (which declares `metersPerUnit = 1` either way), the dense
point cloud.

- Measure the black square with a ruler rather than trusting the size a tag
  PDF is labelled with. That size often includes the white margin — a 36h11 tag
  labelled 200 mm then has a 160 mm black square — and printers shrink pages to
  fit the printable area.
- The tag has to be visible in at least two images taken from clearly
  different positions; a handful, from different sides, is better. It has to
  lie still and flat.
- `sfm.tag_family` selects the family (`36h11` by default). If several tags are
  visible they must all be the same size.
- The stage prints, and writes to `sfm/scale.json`, how well the measurement
  agrees with itself: how much the tag's sides differ from one another, and how
  far the result moves when any one image is left out. A few percent there is a
  few percent of scale error.
- If no tag can be measured, the stage fails instead of passing an unscaled
  reconstruction for a metric one.

Only the scale is set; the origin and orientation of the world stay where SfM
put them. Scaling is redone on every `sfm` run, without recomputing the
reconstruction, so the tag size can be set or corrected on a finished project.
As after a change of pairing, `render` then retrains on its next run and
`dense` has to be run again by hand.

## Dense point cloud

```bash
./run.sh dense --project outputs/clip
```

The sfm stage triangulates only SuperPoint keypoints, which is enough to pose
the cameras but leaves a thin cloud. `dense` matches the key frames again with
LoFTR — a detector-free matcher that finds correspondences on a regular grid —
and triangulates those matches under the poses sfm already estimated. Poses
are never re-estimated, so the result lines up with the sparse cloud and the
rendering. It writes:

```
<project>/dense/points.ply    coloured point cloud
<project>/dense/sparse/       the same points as a COLMAP model
```

This is *semi*-dense: on an 80-frame 720p capture it gives about 95k points
against 17k from SfM, in under a minute. Textureless surfaces stay empty, and
density is capped by image resolution, since LoFTR matches on a grid of 1/8
the image size. It is not multi-view stereo; COLMAP's PatchMatch needs a
CUDA build of COLMAP, which this pipeline does not use.

The stage is not part of `all` and does not feed `render`. Settings are under
`dense` in `config.yaml`: `num_matched` (images matched per image),
`resize_max`, and the `min_track_length` / `max_reproj_error` filters applied
to the PLY. Each image is paired with the images it shares the most sparse
points with, so pairing does not depend on frame order.

## Render algorithms

`render.algorithm` selects how the field is built:

| Algorithm | What it does |
|---|---|
| `3dgut` | 3DGRUT rasterization (default) |
| `3dgrt` | 3DGRUT OptiX ray tracing — for secondary rays (reflections, refraction) or non-pinhole cameras |

`render.mode` controls reuse. `continue` (default) keeps the latest finished
run if it was trained from the current SfM result with the current settings,
and trains a new one otherwise — so after recomputing SfM or editing the
config, `render` retrains by itself, and running it twice in a row does
nothing the second time. `replace` always trains a new one. Runs are never
overwritten: each lands in its own `<dataset>-<timestamp>/` directory.

Neither mode resumes a run part-way. 3DGRUT writes `ckpt_last.pt` only when a
run finishes, and a finished run cannot be trained further, because PPISP's
closing distillation phase freezes the Gaussians and they are saved frozen.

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
after PPISP itself has taken `n_iterations - n_distillation_steps` steps — so
switching `method` trains a new run from scratch rather than adapting the
existing one.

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

`install.sh` builds `.venv/` from three sources:

- **`torch 2.11.0+cu130`** from the PyTorch CUDA 13.0 wheel index. 3DGRUT
  JIT-compiles its tracers with `nvcc` against the installed torch, so the
  host toolkit has to be the same CUDA release; `install.sh` checks this and
  stops if they differ. To use another release, set `TORCH_INDEX_URL` (and
  `TORCH_VERSION` / `TORCHVISION_VERSION` if that index lacks the defaults).
- **`requirements.txt`** — the dependencies of 3DGRUT and HLoc plus what `src/`
  uses. `ppisp` and `fused-ssim` come from 3DGRUT's own
  `requirements_extra.txt`, because they compile CUDA code against that torch.
- **`slangc`**, which 3DGUT shells out to for its Slang kernels, unpacked into
  the venv by 3DGRUT's `scripts/install_slangc.sh`.

HLoc and 3DGRUT are *not* installed into the venv — `run.sh` puts their
submodules on `PYTHONPATH`, so the source stays editable. After moving a
submodule, check its dependency list against `requirements.txt`.

No COLMAP binary is needed: reconstruction and undistortion both go through
`pycolmap`.

`tinycudann` and `kaolin` are omitted: the former is only reached by a lazy
import for `*_nht` configs, the latter only by `threedgrut_playground`.

`./install.sh --recreate` deletes `.venv/` and installs from scratch.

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
