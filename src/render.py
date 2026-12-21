#!/usr/bin/env python3
"""
render.py

Stage 3: turn the COLMAP dataset from the sfm stage into a 3D Gaussian
radiance field and export it to USD.

Algorithms:
    3dgut      3DGRUT rasterization       (default)
    3dgrt      3DGRUT OptiX ray tracing

Modes:
    continue   reuse the latest finished run if it was trained from this
               dataset with these settings; otherwise train a new one
    replace    always train a new one

Neither mode resumes a run part-way. 3DGRUT writes ckpt_last.pt only when a
run finishes, and a finished run cannot be trained further: PPISP's closing
distillation phase freezes the Gaussians, and they are saved frozen.

Post-processing:
    ppisp      Physically-Plausible ISP -- per-frame exposure, per-camera
               vignetting and CRF, colour correction, plus a controller CNN
               for novel views. Trained with the field and authored into the
               USD as Omniverse SPG shaders. Default.
    linear-to-srgb
               fixed linear->sRGB transfer, nothing learned
    null       no post-processing

This is a thin wrapper around third_party/3dgrut/train.py. 3DGRUT is driven by
Hydra, so options are forwarded as `key=value` overrides; anything not covered
by an explicit flag can be passed through after `--`.

Example:
    python3 src/render.py \
        --dataset runs/clip/sfm/undistorted \
        --output runs/clip/render \
        --algorithm 3dgut
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import subprocess
import sys
import time
import zipfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
TRAIN_SCRIPT = REPO_ROOT / "third_party" / "3dgrut" / "train.py"

ALGORITHM_CONFIGS = {
    "3dgut": "apps/colmap_3dgut.yaml",
    "3dgrt": "apps/colmap_3dgrt.yaml",
}

# Written next to ckpt_last.pt once a run finishes: what it was trained from.
RUN_RECORD = "reconflow_run.json"


def latest_checkpoint(output: Path) -> Path | None:
    """Most recent ckpt_last.pt from a previous 3DGRUT run under `output`."""
    candidates = sorted(
        output.glob("*/ckpt_last.pt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def dataset_fingerprint(dataset: Path) -> str:
    """Identifies the reconstruction a run is trained from.

    Hashes the COLMAP model (poses, intrinsics, points) and the image list.
    Re-running the sfm stage without changing its result reproduces the same
    bytes, so only a recomputed reconstruction changes the fingerprint.
    """
    digest = hashlib.sha1()
    for name in ("cameras.bin", "images.bin", "points3D.bin"):
        digest.update(name.encode())
        with open(dataset / "sparse" / "0" / name, "rb") as f:
            while chunk := f.read(1 << 20):
                digest.update(chunk)
    for image in sorted((dataset / "images").iterdir()):
        digest.update(f"{image.name}:{image.stat().st_size}".encode())
    return digest.hexdigest()


def find_finished_run(output: Path, request: dict) -> Path | None:
    """Newest finished run under `output` that was trained from `request`."""
    checkpoints = sorted(output.glob("*/ckpt_last.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    for checkpoint in checkpoints:
        record = checkpoint.parent / RUN_RECORD
        try:
            if json.loads(record.read_text()) == request:
                return checkpoint.parent
        except (OSError, ValueError):
            continue  # no record: a run this cannot vouch for
    return None


class _Opaque:
    """Stand-in for any non-builtin object inside a checkpoint's pickle.

    Swallows construction and every form of state restoration pickle may
    apply, so an object graph can be walked without importing torch,
    omegaconf or ppisp.
    """

    def __new__(cls, *args, **kwargs):
        return super().__new__(cls)

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass

    def __setitem__(self, key, value):
        pass

    def append(self, item):
        pass

    def extend(self, items):
        pass


class _StructureUnpickler(pickle.Unpickler):
    """Unpickler that recovers a checkpoint's dict structure and nothing else.

    Every non-builtin class becomes _Opaque and every storage becomes None, so
    the top-level keys come back without any tensor data being read. A plain
    torch.load of a multi-GB checkpoint to test for one key is wasteful, and
    grepping the raw pickle does not work: the embedded Hydra config carries
    the literal string "post_processing" whether or not a module was trained.
    """

    def persistent_load(self, pid):
        return None

    def find_class(self, module, name):
        if module in ("builtins", "collections", "collections.abc"):
            return super().find_class(module, name)
        return _Opaque


def checkpoint_has_ppisp(checkpoint: Path) -> bool:
    """True if `checkpoint` carries trained post-processing state.

    Trainer.save_checkpoint only writes the "post_processing" key when a
    post-processing module was active, so its presence is the evidence that
    the run trained one.
    """
    try:
        with zipfile.ZipFile(checkpoint) as archive:
            index = next(n for n in archive.namelist() if n.endswith("data.pkl"))
            with archive.open(index) as stream:
                parameters = _StructureUnpickler(stream).load()
        return isinstance(parameters, dict) and "post_processing" in parameters
    except Exception:
        # Any surprise in the archive layout: fall back to the real loader
        # rather than guessing, since a wrong answer either blocks a valid
        # resume or exports an untrained ISP.
        import torch

        parameters = torch.load(checkpoint, weights_only=False, map_location="cpu")
        return "post_processing" in parameters


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="Run 3DGRUT training and USD export on a COLMAP dataset.",
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="COLMAP dataset directory (expects images/ and sparse/0/). "
             "This is the 'undistorted' directory produced by the sfm stage.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory for checkpoints, renders and the exported USD.",
    )
    parser.add_argument(
        "--algorithm",
        type=str,
        default="3dgut",
        choices=["3dgut", "3dgrt"],
        help="Rendering algorithm: 3dgut rasterizes, 3dgrt ray traces with OptiX.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="continue",
        choices=["continue", "replace"],
        help="continue: reuse the latest finished run if it was trained from this "
             "dataset with these settings, otherwise train a new one. "
             "replace: always train a new one.",
    )
    parser.add_argument(
        "--config-name",
        type=str,
        default=None,
        help="3DGRUT Hydra config name (relative to third_party/3dgrut/configs). "
             "Defaults to the config matching --algorithm.",
    )
    parser.add_argument(
        "--usd-format",
        type=str,
        default="nurec",
        choices=["standard", "nurec"],
        help="USD export format: 'nurec' for Omniverse, 'standard' for USDVol.",
    )
    parser.add_argument(
        "--post-processing",
        type=str,
        default="ppisp",
        choices=["ppisp", "linear-to-srgb", "null"],
        help="Post-processing trained with the field and carried into the USD "
             "export. 'ppisp' is the Physically-Plausible ISP (per-frame "
             "exposure, per-camera vignetting and CRF, colour correction); "
             "'null' disables post-processing.",
    )
    parser.add_argument(
        "--no-ppisp-controller",
        action="store_true",
        help="Train PPISP without the controller CNN. Novel views then get zero "
             "exposure/colour correction instead of predicted values.",
    )
    parser.add_argument(
        "--distillation-steps",
        type=int,
        default=5000,
        help="Trailing iterations spent training only the PPISP controller, with "
             "Gaussians and PPISP parameters frozen. 0 skips that phase.",
    )
    parser.add_argument(
        "--no-export-usd",
        action="store_true",
        help="Train only; skip the USD export.",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Continue training from an intermediate checkpoint such as ckpt_7000.pt. "
             "A finished run (ckpt_last.pt) cannot be trained further.",
    )
    parser.add_argument(
        "--n-iterations",
        type=int,
        default=None,
        help="Override the number of training iterations (default: config value).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the 3DGRUT command without running it.",
    )

    # Everything after `--` is forwarded to Hydra untouched.
    return parser.parse_known_args()


def main() -> int:
    args, passthrough = parse_args()

    if not TRAIN_SCRIPT.is_file():
        raise FileNotFoundError(
            f"3DGRUT not found at {TRAIN_SCRIPT}.\n"
            "Run ./install.sh to fetch third-party sources."
        )

    dataset = args.dataset.resolve()
    if not dataset.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset}")

    sparse = dataset / "sparse" / "0"
    if not sparse.is_dir():
        raise FileNotFoundError(
            f"Expected a COLMAP model at {sparse}.\n"
            "Point --dataset at the 'undistorted' directory produced by the sfm stage."
        )

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    config_name = args.config_name or ALGORITHM_CONFIGS[args.algorithm]

    cmd = [
        sys.executable,
        str(TRAIN_SCRIPT),
        "--config-name",
        config_name,
        f"path={dataset}",
        f"out_dir={output}",
    ]

    if args.no_export_usd:
        cmd.append("export_usd.enabled=false")
    else:
        cmd.append("export_usd.enabled=true")
        cmd.append(f"export_usd.format={args.usd_format}")

    ppisp = args.post_processing == "ppisp"
    cmd.append(f"post_processing.method={args.post_processing}")
    if ppisp:
        cmd.append(f"post_processing.use_controller={str(not args.no_ppisp_controller).lower()}")
        cmd.append(f"post_processing.n_distillation_steps={args.distillation_steps}")

    if args.n_iterations is not None:
        cmd.append(f"n_iterations={args.n_iterations}")

    # Drop a leading "--" separator if argparse handed it through.
    if passthrough and passthrough[0] == "--":
        passthrough = passthrough[1:]
    cmd += passthrough

    # What this run is trained from: the reconstruction and every setting,
    # leaving out the two paths, which say where and not what.
    request = {
        "dataset": dataset_fingerprint(dataset),
        "settings": [arg for arg in cmd[2:] if not arg.startswith(("path=", "out_dir="))],
    }

    resume = args.resume
    if resume is None and args.mode == "continue":
        finished = find_finished_run(output, request)
        if finished is not None:
            print(f"[render] mode=continue: {finished} was already trained from this")
            print("[render] dataset with these settings. Nothing to do; use mode 'replace' to retrain.")
            return 0
        if latest_checkpoint(output) is not None:
            print("[render] mode=continue: no earlier run matches this dataset and these settings")
            print("[render] (the reconstruction or the config changed since). Training a new one.")

    # PPISP cannot be bolted onto a field trained without it. Its optimizer and
    # controller schedules are keyed to the whole n_iterations budget, and a
    # resume restores no PPISP state from a checkpoint that never had any, so
    # the USD would carry an untrained ISP, which looks worse than none.
    if resume is not None and ppisp and not checkpoint_has_ppisp(resume):
        print(
            f"Error: {resume} was trained without PPISP, so it cannot be resumed "
            "with\npost_processing.method=ppisp — the ISP would be exported "
            "untrained.\nResume it with --post-processing null, or train from "
            "scratch without --resume.",
            file=sys.stderr,
        )
        return 1

    if resume is not None:
        cmd.append(f"resume={resume.resolve()}")

    print("")
    print("=== 3DGRUT Render Setup ===")
    print(f"Dataset      : {dataset}")
    print(f"Output       : {output}")
    print(f"Algorithm    : {args.algorithm}")
    print(f"Mode         : {args.mode}")
    print(f"Config       : {config_name}")
    print(f"USD export   : {'disabled' if args.no_export_usd else args.usd_format}")
    print("===========================")
    print("")
    print("[RUN]", " ".join(cmd))
    print("")

    if args.dry_run:
        return 0

    started = time.time()
    returncode = subprocess.run(cmd).returncode

    # Vouch for the run only if it finished, and only for a run trained from
    # scratch: a resumed one also carries whatever its checkpoint was built on.
    checkpoint = latest_checkpoint(output)
    if returncode == 0 and resume is None and checkpoint is not None and checkpoint.stat().st_mtime >= started:
        (checkpoint.parent / RUN_RECORD).write_text(json.dumps(request, indent=2) + "\n")

    return returncode


if __name__ == "__main__":
    raise SystemExit(main())
