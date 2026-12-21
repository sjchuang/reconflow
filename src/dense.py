#!/usr/bin/env python3
"""
dense.py

Densify the sparse SfM point cloud.

The sfm stage triangulates a few thousand SuperPoint keypoints per image. This
matches the key frames again with LoFTR, a detector-free matcher that finds
correspondences on a regular grid rather than only at keypoints, and
triangulates those matches with the camera poses the sfm stage already
estimated.

Poses are taken as given and never re-estimated, so the result sits in the same
world frame as the sparse model and the trained radiance field.

Steps:
    1. pair each image with the images it shares the most sparse points with
    2. match every pair with LoFTR
    3. triangulate the matches under the known poses
    4. drop weakly supported points and export a PLY

Example:
    python3 src/dense.py \
        --dataset runs/clip/sfm/undistorted \
        --output runs/clip/dense
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np


# hloc's "loftr" preset: one keypoint per pixel cell, the densest it offers.
LOFTR_CONF = {
    "output": "matches-loftr",
    "model": {"name": "loftr", "weights": "outdoor"},
    "preprocessing": {"grayscale": True, "resize_max": 1024, "dfactor": 8},
    "max_error": 1,
    "cell_size": 1,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Densify the sparse SfM point cloud with LoFTR matches and known poses.",
    )
    parser.add_argument("--dataset", type=Path, required=True,
                        help="COLMAP dataset directory (expects images/ and sparse/0/). "
                             "This is the 'undistorted' directory produced by the sfm stage.")
    parser.add_argument("--output", type=Path, required=True,
                        help="Output directory for the dense model and points.ply.")
    parser.add_argument("--num-matched", type=int, default=8,
                        help="Images each image is matched against: the ones it shares the "
                             "most sparse points with. Matching time grows linearly with it.")
    parser.add_argument("--resize-max", type=int, default=1600,
                        help="Longer image side LoFTR runs at; larger images are shrunk to "
                             "it, smaller ones are left alone. LoFTR matches on a grid of 1/8 "
                             "this resolution, which bounds how dense the result can get.")
    parser.add_argument("--max-keypoints", type=int, default=0,
                        help="Cap on matched points kept per image (0 = no cap).")
    parser.add_argument("--min-track-length", type=int, default=3,
                        help="Keep only points observed in at least this many images. "
                             "Two-view points are the main source of stray points.")
    parser.add_argument("--max-reproj-error", type=float, default=2.0,
                        help="Keep only points whose mean reprojection error is below this (px).")
    return parser.parse_args()


def export_ply(reconstruction, path: Path, min_track_length: int, max_reproj_error: float) -> tuple[int, int]:
    """Write the well-supported points as a binary PLY. Returns (kept, total)."""
    from plyfile import PlyData, PlyElement

    points3d = list(reconstruction.points3D.values())
    keep = [
        p for p in points3d
        if p.track.length() >= min_track_length and p.error <= max_reproj_error
    ]

    vertices = np.empty(len(keep), dtype=[
        ("x", "f4"), ("y", "f4"), ("z", "f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ])
    if keep:
        xyz = np.array([p.xyz for p in keep], dtype=np.float32)
        rgb = np.array([p.color for p in keep], dtype=np.uint8)
        vertices["x"], vertices["y"], vertices["z"] = xyz.T
        vertices["red"], vertices["green"], vertices["blue"] = rgb.T

    path.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(vertices, "vertex")]).write(str(path))
    return len(keep), len(points3d)


def main() -> int:
    args = parse_args()

    dataset = args.dataset.resolve()
    images_dir = dataset / "images"
    sparse_dir = dataset / "sparse" / "0"
    if not (sparse_dir / "images.bin").is_file() or not images_dir.is_dir():
        raise FileNotFoundError(
            f"Expected a COLMAP dataset at {dataset} (images/ and sparse/0/).\n"
            "Point --dataset at the 'undistorted' directory produced by the sfm stage."
        )

    import pycolmap
    from hloc import match_dense, pairs_from_covisibility, triangulation

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    model_dir = output / "sparse"
    ply_path = output / "points.ply"

    # Pairs, matches and the triangulation database are only a means to the
    # model. hloc would silently reuse matches left over from a run with other
    # settings, so they live in a scratch directory that never outlives a run.
    work = output / "_work"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    pairs_path = work / "pairs.txt"

    sparse = pycolmap.Reconstruction(str(sparse_dir))
    print("")
    print("=== Dense Setup ===")
    print(f"Dataset      : {dataset}")
    print(f"Output       : {output}")
    print(f"Images       : {sparse.num_reg_images()}")
    print(f"Sparse points: {sparse.num_points3D()}")
    print(f"Matched per image: {args.num_matched}")
    print("===================")
    print("")

    print("[1/4] Selecting covisible image pairs...")
    pairs_from_covisibility.main(sparse_dir, pairs_path, num_matched=args.num_matched)

    print("[2/4] Matching pairs with LoFTR...")
    conf = {**LOFTR_CONF, "preprocessing": {**LOFTR_CONF["preprocessing"], "resize_max": args.resize_max}}
    features_path, matches_path = match_dense.main(
        conf,
        pairs_path,
        images_dir,
        export_dir=work,
        max_kps=args.max_keypoints or None,
    )

    print("[3/4] Triangulating under the SfM poses...")
    dense = triangulation.main(
        sfm_dir=work / "model",
        reference_model=sparse_dir,
        image_dir=images_dir,
        pairs=pairs_path,
        features=features_path,
        matches=matches_path,
    )

    print("[4/4] Exporting the point cloud...")
    shutil.rmtree(model_dir, ignore_errors=True)
    model_dir.mkdir()
    dense.write(str(model_dir))
    kept, total = export_ply(dense, ply_path, args.min_track_length, args.max_reproj_error)
    shutil.rmtree(work)

    print("")
    print(f"[OK] Dense model   : {model_dir}")
    print(f"[OK] Point cloud   : {ply_path}")
    print(f"[OK] Points        : {kept}  ({total} triangulated, {sparse.num_points3D()} in the sparse model)")
    if kept == 0:
        print("[WARN] No point passed the filters; try a lower --min-track-length.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
