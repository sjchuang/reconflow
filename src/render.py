#!/usr/bin/env python3
"""
render.py

Stage 3: turn the COLMAP dataset from the sfm stage into a 3D Gaussian
radiance field and export it to USD.

Algorithms:
    3dgut      3DGRUT rasterization       (default)
    3dgrt      3DGRUT OptiX ray tracing
    artifixer  refine with the ArtiFixer diffusion model, then distill a fresh
               field from the refined frames (ArtiFixer3D) and export that

Modes:
    continue   reuse existing outputs; for artifixer this also hands the
               previous run's 3DGRUT checkpoint to ArtiFixer so it does not
               retrain the field from scratch
    replace    recompute from the COLMAP dataset

For 3dgut/3dgrt this is a thin wrapper around third_party/3dgrut/train.py.
3DGRUT is driven by Hydra, so options are forwarded as `key=value` overrides;
anything not covered by an explicit flag can be passed through after `--`.
The artifixer algorithm is delegated to src/artifixer.py.

Examples:
    python3 src/render.py \
        --dataset runs/clip/sfm/undistorted \
        --output runs/clip/render \
        --algorithm 3dgut

    # refine an existing render with ArtiFixer, reusing its checkpoint
    python3 src/render.py \
        --dataset runs/clip/sfm/undistorted \
        --output runs/clip/render \
        --algorithm artifixer --mode continue
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
TRAIN_SCRIPT = REPO_ROOT / "third_party" / "3dgrut" / "train.py"
ARTIFIXER_SCRIPT = Path(__file__).resolve().parent / "artifixer.py"

ALGORITHM_CONFIGS = {
    "3dgut": "apps/colmap_3dgut.yaml",
    "3dgrt": "apps/colmap_3dgrt.yaml",
}


def latest_checkpoint(output: Path) -> Path | None:
    """Most recent ckpt_last.pt from a previous 3DGRUT run under `output`."""
    candidates = sorted(
        output.glob("*/ckpt_last.pt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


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
        choices=["3dgut", "3dgrt", "artifixer"],
        help="Rendering algorithm. 3dgut/3dgrt train 3DGRUT directly; artifixer "
             "refines with the ArtiFixer diffusion model and distills the result.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="continue",
        choices=["continue", "replace"],
        help="continue: reuse existing outputs where possible. "
             "replace: recompute from the COLMAP dataset.",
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
        "--no-export-usd",
        action="store_true",
        help="Train only; skip the USD export.",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Resume from an existing ckpt_last.pt instead of training from scratch.",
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


def run_artifixer(args, dataset: Path, output: Path, passthrough: list[str]) -> int:
    """Delegate to the ArtiFixer backend.

    Kept in its own process because ArtiFixer must run against its vendored
    3DGRUT fork rather than third_party/3dgrut, which means a different
    PYTHONPATH than this stage was launched with.
    """
    cmd = [
        sys.executable,
        str(ARTIFIXER_SCRIPT),
        "--dataset", str(dataset),
        "--output", str(output),
        "--mode", args.mode,
        "--usd-format", args.usd_format,
    ]

    # Deliberately NOT reusing the 3dgut/3dgrt checkpoint here. ArtiFixer runs
    # against its own 3DGRUT fork, and applies overrides such as
    # `selected_indices_file` onto the config stored inside the checkpoint —
    # a key that exists only in the fork's configs. Feeding it a checkpoint
    # trained by third_party/3dgrut therefore dies in omegaconf with
    # "Key 'selected_indices_file' is not in struct".
    #
    # In continue mode ArtiFixer instead resumes from its own prior artifacts
    # (scene prep, reconstruction, inference frames), which is what its skip
    # logic is built for. Pass --resume explicitly to override, but only with a
    # checkpoint trained by the fork.
    if args.resume is not None:
        print(f"[render] artifixer base checkpoint (must be fork-trained): {args.resume}")
        cmd += ["--base-checkpoint", str(args.resume.resolve())]

    if args.n_iterations is not None:
        cmd += ["--reconstruction-steps", str(args.n_iterations)]
    if args.dry_run:
        cmd.append("--dry-run")

    if passthrough and passthrough[0] == "--":
        passthrough = passthrough[1:]
    cmd += passthrough

    print("[RUN]", " ".join(cmd))
    return subprocess.run(cmd).returncode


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

    if args.algorithm == "artifixer":
        return run_artifixer(args, dataset, output, passthrough)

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

    resume = args.resume
    if resume is None and args.mode == "continue":
        # Pick up where a previous run of this algorithm left off.
        resume = latest_checkpoint(output)
        if resume is not None:
            print(f"[render] mode=continue: resuming from {resume}")
    if resume is not None:
        cmd.append(f"resume={resume.resolve()}")

    if args.n_iterations is not None:
        cmd.append(f"n_iterations={args.n_iterations}")

    # Drop a leading "--" separator if argparse handed it through.
    if passthrough and passthrough[0] == "--":
        passthrough = passthrough[1:]
    cmd += passthrough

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

    return subprocess.run(cmd).returncode


if __name__ == "__main__":
    raise SystemExit(main())
