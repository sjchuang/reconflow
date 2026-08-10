#!/usr/bin/env python3
"""
artifixer.py

ArtiFixer rendering backend: refine a reconstruction with the ArtiFixer
diffusion model, then distill a fresh 3D Gaussian field from the refined frames
and export it to USD.

Phases:
    1. prepare   3DGRUT reconstruction of the COLMAP scene + render + captions,
                 producing split.json   (data_processing.prepare_colmap_artifixer_inputs)
    2. inference ArtiFixer applied to those renders, producing fixed frames
                 (model_eval.run_inference --evalset reconstructed_colmap)
    3. distill   a fresh 3DGRUT optimization supervised by the fixed frames,
                 i.e. ArtiFixer3D    (data_processing.run_artifixer3d)
    4. export    the distilled checkpoint to USD

Modes:
    continue  reuse whatever this backend already produced, so a re-run picks up
              where it stopped
    replace   recompute every phase from the COLMAP scene

Note that continue does NOT reuse a checkpoint from the 3dgut/3dgrt algorithms.
ArtiFixer overrides keys such as `selected_indices_file` on the config embedded
in the checkpoint, and that key exists only in its own fork's configs, so an
upstream-3DGRUT checkpoint fails in omegaconf. The prepare phase therefore
builds its own reconstruction with the fork.

ArtiFixer vendors its own 3DGRUT fork (thirdparty/3DGRUT-ArtiFixer) with the
sparse/LPIPS configs the distillation step needs. That fork — not the
third_party/3dgrut used by the 3dgut/3dgrt algorithms — must be the one on
PYTHONPATH here, which is why this backend builds the child environment itself
instead of inheriting the caller's.

Example:
    python3 src/artifixer.py \
        --dataset runs/clip/sfm/undistorted \
        --output runs/clip/render \
        --mode continue \
        --base-checkpoint runs/clip/render/<run>/ckpt_last.pt
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import checkpoints as ckpt_util  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parent.parent
ARTIFIXER_ROOT = REPO_ROOT / "third_party" / "ArtiFixer"
ARTIFIXER_3DGRUT = ARTIFIXER_ROOT / "thirdparty" / "3DGRUT-ArtiFixer"

PHASES = ("prepare", "inference", "distill", "export")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Refine a reconstruction with ArtiFixer and distill it back to a 3D Gaussian field.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument("--dataset", type=Path, required=True,
                        help="COLMAP dataset (the sfm stage's 'undistorted' directory).")
    parser.add_argument("--output", type=Path, required=True,
                        help="Render stage output directory.")
    parser.add_argument("--mode", choices=["continue", "replace"], default="continue",
                        help="continue: reuse existing artifacts. replace: recompute everything.")
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help=f"ArtiFixer model checkpoint (default: {ckpt_util.DEFAULT_DIR}/"
                             f"{ckpt_util.DEFAULT_FILENAME}).")
    parser.add_argument("--skip-checkpoint-check", action="store_true",
                        help="Do not inspect/repair the ArtiFixer checkpoint before running.")
    parser.add_argument("--verify-hash", action="store_true",
                        help="Verify the checkpoint sha256 as well as its size (slow).")

    parser.add_argument("--base-checkpoint", type=Path, default=None,
                        help="Existing 3DGRUT checkpoint to reuse instead of reconstructing. "
                             "Must have been trained by ArtiFixer's 3DGRUT fork: checkpoints "
                             "from third_party/3dgrut carry a different config schema and fail "
                             "with \"Key 'selected_indices_file' is not in struct\".")
    parser.add_argument("--reconstruction-steps", type=int, default=10000,
                        help="3DGRUT iterations for the prepare phase reconstruction.")
    parser.add_argument("--distill-steps", type=int, default=None,
                        help="3DGRUT iterations for the ArtiFixer3D distillation (ArtiFixer default: 30000).")
    parser.add_argument("--distill-config", type=str, default=None,
                        help="3DGRUT config for distillation "
                             "(ArtiFixer default: apps/colmap_3dgut_sparse_mcmc_lpips).")
    parser.add_argument("--distill-phases", type=str, default="distill,render",
                        help="Phases for run_artifixer3d. ArtiFixer also offers "
                             "'prepare_artifixer3d_plus', which only sets up a second "
                             "ArtiFixer pass and is off by default.")
    parser.add_argument("--anchor-count", type=int, default=45,
                        help="Number of anchor views sampled from the scene for ArtiFixer.")
    parser.add_argument("--metric-scale", type=str, default=None,
                        help="Metric scale passed to the prepare phase.")
    parser.add_argument("--render-trajectory", type=str, default="all_frames",
                        choices=["val_frames", "all_frames", "trajectory"],
                        help="Which views ArtiFixer inference renders.")
    parser.add_argument("--num-views", type=int, default=None,
                        help="Number of context (anchor) views per inference item. Must not "
                             "exceed --anchor-count; ArtiFixer asserts otherwise. This does NOT "
                             "control how many frames get refined.")
    parser.add_argument("--inference-pipeline", type=str, default=None,
                        choices=["kv_cache", "bidirectional"],
                        help="ArtiFixer inference pipeline. 'bidirectional' caps the frames held "
                             "per item to --bidirectional-chunk-size, which is the practical way "
                             "to bound host memory; 'kv_cache' (ArtiFixer's default) holds every "
                             "test frame at once.")
    parser.add_argument("--bidirectional-chunk-size", type=int, default=None,
                        help="Frames per item when --inference-pipeline=bidirectional "
                             "(ArtiFixer default: 81). Each 1915x1077 frame costs ~25 MB as "
                             "float32, and the fp32 14B model already holds ~56 GB of host RAM, "
                             "so all 1304 frames at once needs ~88 GB and gets OOM-killed "
                             "(exit 137) on a 94 GB host.")
    parser.add_argument("--nproc", type=int, default=1,
                        help="Processes (GPUs) for the inference phase. >1 launches it under "
                             "torchrun; ArtiFixer then splits inference items across ranks "
                             "(range(rank, len(dataset), world_size)). Each rank loads its own "
                             "copy of the model, so host RAM scales with this.")
    parser.add_argument("--usd-format", type=str, default="nurec", choices=["standard", "nurec"])

    parser.add_argument("--phases", type=str, default=",".join(PHASES),
                        help=f"Comma-separated subset of: {','.join(PHASES)}.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the commands without running them.")
    return parser.parse_args()


def vmm_supported() -> bool:
    """Whether the GPU supports CUDA virtual memory management (cuMemCreate & co).

    vGPU profiles report 0 here. torch's expandable_segments allocator is built
    on those APIs, so enabling it on such a device makes the very first CUDA
    allocation fail with "CUDA driver error: operation not supported" — which
    surfaces somewhere unhelpful, e.g. inside torch.load() while restoring a
    checkpoint's tensors.
    """
    try:
        import ctypes

        lib = ctypes.CDLL("libcuda.so.1")
        if lib.cuInit(0) != 0:
            return False
        device = ctypes.c_int()
        if lib.cuDeviceGet(ctypes.byref(device), 0) != 0:
            return False
        value = ctypes.c_int()
        # CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED
        if lib.cuDeviceGetAttribute(ctypes.byref(value), 102, device) != 0:
            return False
        return value.value != 0
    except Exception:  # noqa: BLE001 - no driver, no libcuda, API drift
        return False


def child_env() -> dict[str, str]:
    """Environment for ArtiFixer subprocesses.

    PYTHONPATH deliberately points at ArtiFixer and its vendored 3DGRUT fork,
    replacing whatever the caller had, so `import threedgrut` resolves to the
    fork whose configs the distillation step references.
    """
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(ARTIFIXER_ROOT), str(ARTIFIXER_3DGRUT)])

    # ArtiFixer pulls large base models (Wan2.1 text encoder, etc). Keep them in
    # a shared cache so they are fetched once; HF_HOME from the caller wins.
    env.setdefault("HF_HOME", str(REPO_ROOT / ".cache" / "huggingface"))
    env.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".cache" / "matplotlib"))
    env.setdefault("QT_QPA_PLATFORM", "offscreen")

    # expandable_segments cuts fragmentation on the long diffusion runs, but it
    # needs VMM. Force it off where VMM is missing rather than merely leaving it
    # unset, so an inherited PYTORCH_CUDA_ALLOC_CONF cannot reintroduce it.
    alloc_conf = env.get("PYTORCH_CUDA_ALLOC_CONF", "")
    if vmm_supported():
        if "expandable_segments" not in alloc_conf:
            env["PYTORCH_CUDA_ALLOC_CONF"] = (
                f"{alloc_conf},expandable_segments:True" if alloc_conf else "expandable_segments:True"
            )
    elif "expandable_segments:True" in alloc_conf:
        env["PYTORCH_CUDA_ALLOC_CONF"] = alloc_conf.replace(
            "expandable_segments:True", "expandable_segments:False"
        )
        print("[artifixer] GPU lacks virtual memory management; disabled expandable_segments")

    return env


def run(cmd: list[str], cwd: Path, dry_run: bool) -> None:
    printable = " ".join(str(c) for c in cmd)
    print(f"\n[RUN] (cwd={cwd})\n  {printable}\n", flush=True)
    if dry_run:
        return
    result = subprocess.run(cmd, cwd=str(cwd), env=child_env())
    if result.returncode != 0:
        # subprocess reports a signal as a negative code; SystemExit would turn
        # -9 into a baffling exit status of 247, so name it instead.
        if result.returncode < 0:
            import signal as _signal

            sig = -result.returncode
            name = _signal.Signals(sig).name if sig in {s.value for s in _signal.Signals} else f"signal {sig}"
            print(f"\n[artifixer] child killed by {name}.", file=sys.stderr)
            if sig == _signal.SIGKILL:
                print(
                    "[artifixer] SIGKILL with no traceback is almost always the host OOM killer.\n"
                    "[artifixer] The distill phase loads every view into host RAM: 1350 views at\n"
                    "[artifixer] 1915x1077 peaks near 93 GB. Add swap, cut the view count, or run\n"
                    "[artifixer] the distillation at reduced resolution.",
                    file=sys.stderr,
                )
        raise SystemExit(128 + (-result.returncode) if result.returncode < 0 else result.returncode)


def preflight() -> None:
    if not ARTIFIXER_ROOT.is_dir():
        raise FileNotFoundError(
            f"ArtiFixer not found at {ARTIFIXER_ROOT}.\nRun ./install.sh to fetch it."
        )
    if not ARTIFIXER_3DGRUT.is_dir() or not (ARTIFIXER_3DGRUT / "threedgrut").is_dir():
        raise FileNotFoundError(
            f"ArtiFixer's 3DGRUT fork is missing at {ARTIFIXER_3DGRUT}.\n"
            "It is a git submodule; re-run ./install.sh (it clones recursively)."
        )


def write_anchor_list(dataset: Path, scene_root: Path, count: int) -> Path:
    """Evenly sample anchor views across the scene, always keeping the ends."""
    images_dir = dataset / "images"
    names = sorted(p.name for p in images_dir.iterdir() if p.is_file())
    if not names:
        raise RuntimeError(f"No images found in {images_dir}")

    if count >= len(names):
        selected = names
    else:
        step = len(names) / float(count)
        selected = [names[min(len(names) - 1, int(i * step))] for i in range(count)]
        if names[-1] not in selected:
            selected.append(names[-1])

    deduped: list[str] = []
    seen: set[str] = set()
    for name in selected:
        if name not in seen:
            deduped.append(name)
            seen.add(name)

    scene_root.mkdir(parents=True, exist_ok=True)
    out = scene_root / "anchors.txt"
    out.write_text("\n".join(deduped) + "\n")
    print(f"[artifixer] {len(names)} views -> {len(deduped)} anchors: {out}")
    return out


def find_frames_dir(inference_root: Path) -> Path | None:
    """Locate the ArtiFixer prediction frames (…/frames/batch_0000/pred)."""
    candidates = sorted(inference_root.rglob("frames/batch_*/pred"))
    return candidates[0] if candidates else None


def find_distilled_checkpoint(artifixer3d_root: Path) -> Path | None:
    candidates = sorted(artifixer3d_root.rglob("ckpt_*.pt"))
    if not candidates:
        return None
    # Prefer ckpt_last.pt, else the highest-numbered checkpoint.
    for candidate in candidates:
        if candidate.name == "ckpt_last.pt":
            return candidate
    return candidates[-1]


def main() -> int:
    args = parse_args()
    preflight()

    phases = [p.strip() for p in args.phases.split(",") if p.strip()]
    for phase in phases:
        if phase not in PHASES:
            raise ValueError(f"Unknown phase '{phase}'. Valid: {', '.join(PHASES)}")

    dataset = args.dataset.resolve()
    if not (dataset / "sparse" / "0").is_dir():
        raise FileNotFoundError(
            f"Expected a COLMAP model at {dataset / 'sparse' / '0'}.\n"
            "Point --dataset at the sfm stage's 'undistorted' directory."
        )

    output = args.output.resolve()
    scene_root = output / "artifixer" / "scene"
    inference_root = output / "artifixer" / "inference"
    artifixer3d_root = output / "artifixer" / "artifixer3d"
    for directory in (scene_root, inference_root, artifixer3d_root):
        directory.mkdir(parents=True, exist_ok=True)

    replace = args.mode == "replace"

    # The model checkpoint is the one thing worth validating up front: a
    # truncated 63 GB file would otherwise surface only after the prepare and
    # reconstruction phases have already spent GPU time.
    model_ckpt = args.checkpoint.resolve() if args.checkpoint else ckpt_util.checkpoint_path()
    if "inference" in phases and not args.skip_checkpoint_check and not args.dry_run:
        model_ckpt = ckpt_util.ensure(
            directory=model_ckpt.parent,
            filename=model_ckpt.name,
            verify_hash=args.verify_hash,
        )

    print("")
    print("=== ArtiFixer Render Setup ===")
    print(f"Dataset        : {dataset}")
    print(f"Output         : {output}")
    print(f"Mode           : {args.mode}")
    print(f"Phases         : {', '.join(phases)}")
    print(f"Model ckpt     : {model_ckpt}")
    print(f"Base 3DGRUT    : {args.base_checkpoint or '(train during prepare)'}")
    print(f"ArtiFixer      : {ARTIFIXER_ROOT}")
    print(f"3DGRUT fork    : {ARTIFIXER_3DGRUT}")
    print("==============================")

    # --- 1. prepare ---------------------------------------------------------
    split_path = scene_root / "split.json"
    if "prepare" in phases:
        anchors = write_anchor_list(dataset, scene_root, args.anchor_count)

        cmd = [
            sys.executable, "-m", "data_processing.prepare_colmap_artifixer_inputs",
            "--colmap_dir", str(dataset),
            "--output_root", str(scene_root),
            "--selected_image_names_file", str(anchors),
            "--reconstruction_steps", str(args.reconstruction_steps),
        ]
        if args.metric_scale is not None:
            cmd += ["--metric_scale", str(args.metric_scale)]
        # continue mode: hand ArtiFixer the field we already trained so the
        # prepare phase skips its own reconstruction entirely.
        if args.base_checkpoint is not None:
            cmd += ["--reconstruction_checkpoint", str(args.base_checkpoint.resolve())]
        if replace:
            cmd.append("--replace")

        run(cmd, ARTIFIXER_ROOT, args.dry_run)

        if not args.dry_run and not split_path.is_file():
            raise RuntimeError(f"prepare phase did not produce {split_path}")

    # --- 2. inference -------------------------------------------------------
    if "inference" in phases:
        if args.nproc > 1:
            cmd = ["torchrun", "--nproc_per_node", str(args.nproc), "--standalone",
                   "-m", "model_eval.run_inference"]
        else:
            cmd = [sys.executable, "-m", "model_eval.run_inference"]
        cmd += [
            "--evalset", "reconstructed_colmap",
            "--checkpoint_pt", str(model_ckpt),
            "--save_dir", str(inference_root),
            "--split_path", str(split_path),
            "--render_trajectory", args.render_trajectory,
        ]
        if args.num_views is not None:
            cmd += ["--num_views", str(args.num_views)]
        if args.inference_pipeline is not None:
            cmd += ["--inference_pipeline", args.inference_pipeline]
        if args.bidirectional_chunk_size is not None:
            cmd += ["--bidirectional_chunk_size", str(args.bidirectional_chunk_size)]
        if replace:
            cmd.append("--replace_if_exists")

        run(cmd, ARTIFIXER_ROOT, args.dry_run)

    # --- 3. distill (ArtiFixer3D) ------------------------------------------
    if "distill" in phases:
        frames_dir = find_frames_dir(inference_root)
        if frames_dir is None and not args.dry_run:
            raise RuntimeError(
                f"No ArtiFixer frames found under {inference_root}.\n"
                "The inference phase must run before distillation."
            )

        cmd = [
            sys.executable, "-m", "data_processing.run_artifixer3d",
            "--scene_root", str(scene_root),
            "--artifixer_frames_dir", str(frames_dir if frames_dir else inference_root),
            "--split_path", str(split_path),
            "--output_root", str(artifixer3d_root),
            "--phases", args.distill_phases,
        ]
        if args.distill_steps is not None:
            cmd += ["--artifixer3d_steps", str(args.distill_steps)]
        if args.distill_config is not None:
            cmd += ["--config_name", args.distill_config]
        # continue mode: warm-start the distillation from the field we already
        # have rather than optimizing from scratch.
        if not replace and args.base_checkpoint is not None:
            cmd += ["--base_checkpoint", str(args.base_checkpoint.resolve())]
        if replace:
            cmd.append("--replace")

        run(cmd, ARTIFIXER_ROOT, args.dry_run)

    # --- 4. export ----------------------------------------------------------
    if "export" in phases:
        distilled = find_distilled_checkpoint(artifixer3d_root)
        if distilled is None:
            if args.dry_run:
                distilled = artifixer3d_root / "<distilled>" / "ckpt_last.pt"
            else:
                raise RuntimeError(f"No distilled checkpoint found under {artifixer3d_root}")

        usd_out = output / f"artifixer3d_{args.usd_format}.usdz"
        # ArtiFixer's 3DGRUT fork predates upstream's
        # threedgrut.export.scripts.export_usd CLI and instead exposes a
        # USDZExporter class driven by the export_usdz config block, which its
        # trainer only invokes at the end of a training run. The distillation
        # writes its checkpoint without that flag, so export happens here via a
        # small driver against the fork's own API. That exporter already emits
        # NuRec, so the result matches upstream's --format nurec.
        cmd = [
            sys.executable, str(Path(__file__).resolve().parent / "export_usdz.py"),
            str(distilled),
            str(usd_out),
        ]
        run(cmd, ARTIFIXER_3DGRUT, args.dry_run)

        if not args.dry_run and usd_out.is_file():
            print(f"\n[artifixer] exported USD: {usd_out}")

    print("\n[artifixer] done.")
    print(f"  scene        : {scene_root}")
    print(f"  fixed frames : {find_frames_dir(inference_root) or inference_root}")
    print(f"  artifixer3d  : {artifixer3d_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
