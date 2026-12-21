#!/usr/bin/env python3
"""
run_hloc_sfm.py

Run HLoc sparse reconstruction from an ordered image folder using the Python API,
which avoids CLI wrapper inconsistencies across local HLoc versions.

Pipeline:
1. Build image pairs: sequential (for video-derived frames) or exhaustive
2. Extract local features
3. Match local features
4. Run reconstruction

Example:
    python3 run_hloc_sfm.py \
        --images exp/IMG_1254/images \
        --workspace exp/IMG_1254/hloc_api \
        --feature-conf superpoint_max \
        --matcher-conf superglue \
        --camera-mode SINGLE \
        --window-size 5 \
        --long-range-steps 10,20
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path
from typing import List, Sequence


VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run HLoc sparse reconstruction from selected images via Python API.")

    parser.add_argument("--images", type=Path, required=True, help="Directory containing selected images.")
    parser.add_argument("--workspace", type=Path, required=True, help="Output workspace directory.")

    parser.add_argument(
        "--feature-conf",
        type=str,
        default="superpoint_max",
        help="HLoc extract_features configuration name."
    )
    parser.add_argument(
        "--matcher-conf",
        type=str,
        default="superpoint+lightglue",
        help="HLoc match_features configuration name."
    )
    parser.add_argument(
        "--camera-mode",
        type=str,
        default="SINGLE",
        choices=["AUTO", "SINGLE", "PER_FOLDER", "PER_IMAGE"],
        help="pycolmap camera mode for HLoc reconstruction."
    )
    parser.add_argument(
        "--camera-model",
        type=str,
        default=None,
        help='Optional camera model for pycolmap (e.g. "PINHOLE", "OPENCV", "SIMPLE_RADIAL").'
    )
    parser.add_argument(
        "--camera-params",
        type=str,
        default=None,
        help='Comma-separated camera parameters (e.g. "1000,1000,960,540" for PINHOLE fx,fy,cx,cy).'
    )

    parser.add_argument(
        "--pairing",
        type=str,
        default="sequential",
        choices=["sequential", "exhaustive"],
        help="sequential: pair each image with its neighbours in file order "
             "(--window-size, --long-range-steps, --quadratic); for video frames. "
             "exhaustive: pair every image with every other; for unordered image "
             "sets and scenes that revisit places. Costs N*(N-1)/2 pairs."
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=8,
        help="Sequential pairing window size."
    )
    parser.add_argument(
        "--long-range-steps",
        type=str,
        default="16,32",
        help='Comma-separated additional offsets, e.g. "10,20,40". Use "" to disable.'
    )
    parser.add_argument(
        "--quadratic",
        action="store_true",
        help="Also add powers-of-two offsets to bridge larger motions."
    )

    parser.add_argument(
        "--tag-size",
        type=float,
        default=0.0,
        help="Side of the black square of the AprilTag in the images, in metres. "
             "The undistorted reconstruction is scaled so that one unit is one "
             "metre. 0 leaves the scale arbitrary."
    )
    parser.add_argument(
        "--tag-family",
        type=str,
        default="36h11",
        choices=["16h5", "25h9", "36h10", "36h11"],
        help="AprilTag family to look for."
    )

    parser.add_argument(
        "--image-list",
        type=Path,
        default=None,
        help="Optional text file containing image names to use."
    )
    parser.add_argument(
        "--min-match-score",
        type=float,
        default=None,
        help="Optional minimum match score passed to HLoc reconstruction."
    )
    parser.add_argument(
        "--skip-geometric-verification",
        action="store_true",
        help="Skip geometric verification during reconstruction."
    )
    parser.add_argument(
        "--mapper-min-num-matches",
        type=int,
        default=20,
        help="Incremental mapper minimum number of matches."
    )
    parser.add_argument(
        "--mapper-ba-global-max-num-iterations",
        type=int,
        default=100,
        help="Incremental mapper bundle adjustment max iterations."
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute outputs even if existing files are found."
    )
    parser.add_argument(
        "--export-txt",
        action="store_true",
        help="Also export the sparse model in COLMAP TXT format."
    )
    parser.add_argument(
        "--no-undistort",
        action="store_true",
        help="Disable automatic COLMAP image undistortion post-processing."
    )
    return parser.parse_args()


def list_images(images_dir: Path) -> List[str]:
    names = [
        p.name for p in sorted(images_dir.iterdir())
        if p.is_file() and p.suffix.lower() in VALID_EXTS
    ]
    return names


def read_image_list(image_list_path: Path) -> List[str]:
    names = []
    for line in image_list_path.read_text().splitlines():
        line = line.strip()
        if line:
            names.append(line)
    return names


def parse_long_range_steps(text: str) -> List[int]:
    if not text.strip():
        return []
    values = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        val = int(item)
        if val > 0:
            values.append(val)
    return sorted(set(values))


def write_pairs_video_sequence(
    image_names: Sequence[str],
    output_path: Path,
    window_size: int,
    long_range_steps: Sequence[int],
    quadratic: bool = False,
) -> int:
    pairs = []
    n = len(image_names)

    for i in range(n):
        for step in range(1, window_size + 1):
            j = i + step
            if j < n:
                pairs.append((image_names[i], image_names[j]))

        for step in long_range_steps:
            j = i + step
            if j < n:
                pairs.append((image_names[i], image_names[j]))

        if quadratic:
            power = 1
            while True:
                j = i + (2 ** power)
                if j >= n:
                    break
                if (j - i) > window_size:
                    pairs.append((image_names[i], image_names[j]))
                power += 1

    unique_pairs = []
    seen = set()
    for a, b in pairs:
        if a == b:
            continue
        key = (a, b)
        if key not in seen and (b, a) not in seen:
            unique_pairs.append((a, b))
            seen.add(key)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(f"{a} {b}" for a, b in unique_pairs))
    return len(unique_pairs)


def write_pairs_exhaustive(image_names: Sequence[str], output_path: Path) -> int:
    n = len(image_names)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for i in range(n):
            for j in range(i + 1, n):
                f.write(f"{image_names[i]} {image_names[j]}\n")
    return n * (n - 1) // 2


def export_txt_model(sfm_dir: Path) -> None:
    import pycolmap

    txt_dir = sfm_dir / "txt"
    txt_dir.mkdir(parents=True, exist_ok=True)
    pycolmap.Reconstruction(str(sfm_dir)).write_text(str(txt_dir))
    print(f"[OK] Exported TXT model to: {txt_dir}")


def run_undistortion(image_dir: Path, sfm_dir: Path, output_dir: Path) -> None:
    # pycolmap runs the same undistorter as `colmap image_undistorter`, so the
    # pipeline does not need a COLMAP binary matching the pycolmap that wrote
    # the sparse model.
    import pycolmap

    print("\n[INFO] Undistorting images...")
    # Start clean: the model below is moved into sparse/0 only where no file
    # exists yet, so leftovers from an earlier reconstruction would win.
    shutil.rmtree(output_dir, ignore_errors=True)
    output_dir.mkdir(parents=True)
    pycolmap.undistort_images(
        output_path=str(output_dir),
        input_path=str(sfm_dir),
        image_path=str(image_dir),
        output_type="COLMAP",
    )

    sparse_dir = output_dir / "sparse"
    sparse_0_dir = sparse_dir / "0"
    if sparse_dir.exists():
        sparse_0_dir.mkdir(parents=True, exist_ok=True)
        for fname in ["cameras.bin", "images.bin", "points3D.bin", "cameras.txt", "images.txt", "points3D.txt"]:
            src = sparse_dir / fname
            if src.exists() and not (sparse_0_dir / fname).exists():
                src.rename(sparse_0_dir / fname)
        
    print(f"[OK] Undistorted images and model saved to: {output_dir}")


def apply_metric_scale(workspace: Path, undistorted_dir: Path, tag_size: float, tag_family: str,
                       had_dataset: bool) -> None:
    """Scale the freshly undistorted model to metres, and keep a record of it.

    The record, <workspace>/scale.json, is there only while the dataset next
    to it is scaled, so it also tells the scale of the dataset it replaces.
    """
    from metric_scale import scale_to_tag

    record_path = workspace / "scale.json"
    previous = json.loads(record_path.read_text())["scale"] if record_path.exists() else None
    # Removed first: if the measurement fails, the dataset is left unscaled.
    record_path.unlink(missing_ok=True)

    scale = None
    if tag_size > 0.0:
        record = scale_to_tag(undistorted_dir, tag_size, tag_family)
        record_path.write_text(json.dumps(record, indent=2) + "\n")
        scale = record["scale"]

    unchanged = (previous is None and scale is None) or (
        previous is not None and scale is not None and math.isclose(previous, scale, rel_tol=1e-9)
    )
    if had_dataset and not unchanged:
        print("[WARN] The scale of the reconstruction changed. Results derived from it are out of date:")
        print("[WARN] 'render' notices and retrains on its next run, 'dense' has to be run again by hand.")


def main() -> None:
    args = parse_args()

    if not args.images.exists():
        raise FileNotFoundError(f"Image directory does not exist: {args.images}")
    if args.tag_size < 0.0:
        raise ValueError(f"--tag-size must not be negative, got {args.tag_size}.")
    if args.tag_size > 0.0 and args.no_undistort:
        raise ValueError("--tag-size scales the undistorted dataset and cannot be combined with --no-undistort.")

    try:
        import pycolmap
        from hloc import extract_features, match_features, reconstruction
    except Exception as exc:
        raise RuntimeError(
            "Failed to import hloc/pycolmap.\n"
            "Please install HLoc and pycolmap first.\n"
            "Example:\n"
            "  pip install pycolmap\n"
            "  git clone --recursive https://github.com/cvg/Hierarchical-Localization\n"
            "  cd Hierarchical-Localization\n"
            "  pip install -e .\n"
            f"\nOriginal error: {exc}"
        ) from exc

    workspace = args.workspace
    workspace.mkdir(parents=True, exist_ok=True)

    features_dir = workspace / "features"
    sfm_dir = workspace / "sfm_hloc"
    # One pairs file per pairing mode: the matches file is named after it, so
    # the two modes never share (or overwrite) each other's matches.
    pairs_path = workspace / ("pairs-video.txt" if args.pairing == "sequential" else "pairs-exhaustive.txt")
    # The pairs the existing reconstruction was built from, if any.
    pairs_used_path = sfm_dir / "pairs.txt"

    if args.image_list is not None:
        image_names = read_image_list(args.image_list)
    else:
        image_names = list_images(args.images)

    if len(image_names) < 2:
        raise RuntimeError("Need at least 2 images to reconstruct a scene.")

    long_range_steps = parse_long_range_steps(args.long_range_steps)

    if args.pairing == "exhaustive":
        num_pairs = write_pairs_exhaustive(image_names, pairs_path)
    else:
        num_pairs = write_pairs_video_sequence(
            image_names=image_names,
            output_path=pairs_path,
            window_size=args.window_size,
            long_range_steps=long_range_steps,
            quadratic=args.quadratic,
        )

    print("")
    print("=== HLoc Reconstruction Setup ===")
    print(f"Images            : {len(image_names)}")
    print(f"Pairing           : {args.pairing}")
    print(f"Pairs             : {num_pairs}")
    print(f"Feature config    : {args.feature_conf}")
    print(f"Matcher config    : {args.matcher_conf}")
    print(f"Camera mode       : {args.camera_mode}")
    print("Metric scale      : " + (f"AprilTag {args.tag_family}, {args.tag_size} m" if args.tag_size > 0.0 else "off"))
    if args.pairing == "sequential":
        print(f"Window size       : {args.window_size}")
        print(f"Long-range steps  : {long_range_steps}")
        print(f"Quadratic links   : {args.quadratic}")
    print(f"Workspace         : {workspace}")
    print("=================================")
    print("")

    if args.feature_conf not in extract_features.confs:
        available = ", ".join(sorted(extract_features.confs.keys()))
        raise ValueError(f"Unknown feature config: {args.feature_conf}\nAvailable: {available}")

    if args.matcher_conf not in match_features.confs:
        available = ", ".join(sorted(match_features.confs.keys()))
        raise ValueError(f"Unknown matcher config: {args.matcher_conf}\nAvailable: {available}")

    feature_conf = extract_features.confs[args.feature_conf]
    matcher_conf = match_features.confs[args.matcher_conf]

    sfm_completed = (sfm_dir / "cameras.bin").exists() and (sfm_dir / "images.bin").exists() and (sfm_dir / "points3D.bin").exists()

    # An existing reconstruction is reused only if it was built from the same
    # pairs; otherwise a changed pairing setting would silently do nothing.
    # Reconstructions that predate this record carry none: they were all
    # sequential, so they are trusted for that mode.
    if pairs_used_path.exists():
        same_pairs = pairs_used_path.read_text() == pairs_path.read_text()
    else:
        same_pairs = args.pairing == "sequential"

    if sfm_completed and not same_pairs and not args.overwrite:
        print("\n[INFO] The existing reconstruction was built from different image pairs. Recomputing.")
        print("[WARN] Results derived from it will be out of date once this finishes: 'render' notices")
        print("[WARN] and retrains on its next run, 'dense' has to be run again by hand.")

    if sfm_completed and same_pairs and not args.overwrite:
        print("\n[INFO] Found existing reconstruction results. Skipping HLoc features, matching, and SfM.")
        matches_path = workspace / f"{matcher_conf['output']}_{pairs_path.stem}.h5"
        features_path = features_dir
    else:
        print("[1/4] Extracting local features...")
        features_path = extract_features.main(
            conf=feature_conf,
            image_dir=args.images,
            export_dir=features_dir,
            image_list=image_names,
            overwrite=args.overwrite,
        )

        print("[2/4] Matching local features...")
        matches_path = match_features.main(
            conf=matcher_conf,
            pairs=pairs_path,
            features=features_path,
            matches=workspace / f"{matcher_conf['output']}_{pairs_path.stem}.h5",
            overwrite=args.overwrite,
        )

        print("[3/4] Running HLoc reconstruction...")
        mapper_options = {
            "min_num_matches": args.mapper_min_num_matches,
            "ba_global_max_num_iterations": args.mapper_ba_global_max_num_iterations,
        }

        camera_mode = getattr(pycolmap.CameraMode, args.camera_mode)

        image_options = None
        if args.camera_model is not None or args.camera_params is not None:
            image_options = {}
            if args.camera_model is not None:
                image_options["camera_model"] = args.camera_model
            if args.camera_params is not None:
                image_options["camera_params"] = args.camera_params

        model = reconstruction.main(
            sfm_dir=sfm_dir,
            image_dir=args.images,
            pairs=pairs_path,
            features=features_path,
            matches=matches_path,
            camera_mode=camera_mode,
            skip_geometric_verification=args.skip_geometric_verification,
            min_match_score=args.min_match_score,
            image_list=image_names,
            mapper_options=mapper_options,
            image_options=image_options,
        )

        if model is None:
            raise RuntimeError("HLoc reconstruction failed: no model was produced.")

        shutil.copyfile(pairs_path, pairs_used_path)

    print("[4/4] SfM Done.")

    print("")
    print("[OK] Pairs file     :", pairs_path)
    print("[OK] Features file  :", features_path)
    print("[OK] Matches file   :", matches_path)
    print("[OK] Sparse model   :", sfm_dir)

    if args.export_txt:
        export_txt_model(sfm_dir)

    if not args.no_undistort:
        undistorted_dir = workspace / "undistorted"
        had_dataset = (undistorted_dir / "sparse" / "0" / "images.bin").exists()
        run_undistortion(args.images, sfm_dir, undistorted_dir)
        apply_metric_scale(workspace, undistorted_dir, args.tag_size, args.tag_family, had_dataset)
        print("\nNext suggested step:")
        print("  Proceed to 3D Gaussian Splatting training with the undistorted dataset:")
        print(f"  {undistorted_dir}")
    else:
        print("\nNext suggested step:")
        print("  Inspect registered images and sparse points before moving to rendering / Gaussian / mesh stages.")


if __name__ == "__main__":
    main()
