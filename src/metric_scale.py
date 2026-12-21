#!/usr/bin/env python3
"""
metric_scale.py

Give a reconstruction real-world scale from an AprilTag of known size.

SfM recovers a scene only up to an unknown scale factor. A tag in the footage
fixes it: its four corners are found in every image that shows the tag,
triangulated with the SfM camera poses, and the side length they span in SfM
units is compared with the printed one. The reconstruction is then scaled so
that one unit is one metre.

Works on an undistorted (PINHOLE) COLMAP dataset: <dataset>/images and
<dataset>/sparse/0. Called by sfm.py; standalone it only measures, unless
--apply is given.

Example:
    python3 src/metric_scale.py --dataset runs/clip/sfm/undistorted --tag-size 0.10
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import cv2
import numpy as np


TAG_FAMILIES = {
    "16h5": cv2.aruco.DICT_APRILTAG_16h5,
    "25h9": cv2.aruco.DICT_APRILTAG_25h9,
    "36h10": cv2.aruco.DICT_APRILTAG_36h10,
    "36h11": cv2.aruco.DICT_APRILTAG_36h11,
}

# A tag is measured only if two of its views differ by at least this angle:
# without parallax the corners' depth, and with it the side length, is a guess.
MIN_PARALLAX_DEG = 3.0


def detect_tags(images_dir: Path, names: list[str], family: str) -> dict[int, dict[str, np.ndarray]]:
    """Tag corners per tag id and image name, each a [4, 2] array in COLMAP pixels.

    The corners are those of the tag's black square, in the tag's own order,
    so corner k is the same physical point in every image.
    """
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(TAG_FAMILIES[family]), parameters)

    detections: dict[int, dict[str, np.ndarray]] = {}
    for name in names:
        image = cv2.imread(str(images_dir / name), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        corners, ids, _ = detector.detectMarkers(image)
        if ids is None:
            continue
        counts = np.bincount(ids.ravel())
        for tag_id, quad in zip(ids.ravel(), corners):
            if counts[tag_id] > 1:
                continue  # the same id twice in one image: cannot tell which is which
            # OpenCV puts pixel centres at integers, COLMAP at half-integers.
            detections.setdefault(int(tag_id), {})[name] = quad.reshape(4, 2).astype(np.float64) + 0.5
    return detections


def triangulate(projections: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    """Point seen at `pixels` [N, 2] by the cameras `projections` [N, 3, 4]."""
    from scipy.optimize import least_squares

    # Linear solution, then the reprojection error it should have minimised.
    rows = np.concatenate([
        pixels[:, 0:1] * projections[:, 2] - projections[:, 0],
        pixels[:, 1:2] * projections[:, 2] - projections[:, 1],
    ])
    homogeneous = np.linalg.svd(rows)[2][-1]
    initial = homogeneous[:3] / homogeneous[3]

    def residuals(point: np.ndarray) -> np.ndarray:
        return (project(projections, point) - pixels).ravel()

    # soft_l1 keeps one poor detection from dragging the point along.
    return least_squares(residuals, initial, loss="soft_l1", f_scale=1.0).x


def project(projections: np.ndarray, point: np.ndarray) -> np.ndarray:
    projected = projections @ np.append(point, 1.0)
    return projected[:, :2] / projected[:, 2:3]


def tag_side(projections: np.ndarray, pixels: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """Triangulated corners [4, 3] of a tag seen at `pixels` [views, 4, 2], the
    side length they span, how much the sides disagree, and the RMS
    reprojection error in pixels."""
    corners = np.array([triangulate(projections, pixels[:, k]) for k in range(4)])
    errors = np.array([project(projections, corners[k]) - pixels[:, k] for k in range(4)])
    # Six estimates of the side: the four sides and the two diagonals.
    sides = [float(np.linalg.norm(corners[k] - corners[(k + 1) % 4])) for k in range(4)]
    sides += [float(np.linalg.norm(corners[k] - corners[k + 2])) / math.sqrt(2.0) for k in range(2)]
    side = float(np.mean(sides))
    return corners, side, (max(sides) - min(sides)) / side, float(np.sqrt(np.mean(np.sum(errors ** 2, axis=-1))))


def measure_tags(reconstruction, images_dir: Path, family: str) -> list[dict]:
    """Side length, in reconstruction units, of every tag that can be measured."""
    cameras = {}
    for image in reconstruction.images.values():
        if not image.has_pose:
            continue
        camera = reconstruction.cameras[image.camera_id]
        if camera.model.name != "PINHOLE":
            raise RuntimeError(
                f"Tag measurement needs undistorted (PINHOLE) images, but {image.name} has a "
                f"{camera.model.name} camera."
            )
        pose = image.cam_from_world().matrix()
        cameras[image.name] = (camera.calibration_matrix() @ pose, -pose[:, :3].T @ pose[:, 3])

    tags = []
    detections = detect_tags(images_dir, sorted(cameras), family)
    for tag_id, views in sorted(detections.items()):
        names = sorted(views)
        tag = {"id": tag_id, "views": len(names), "images": names}
        tags.append(tag)
        if len(names) < 2:
            tag["skipped"] = "seen in one image only"
            continue

        projections = np.array([cameras[name][0] for name in names])
        centers = np.array([cameras[name][1] for name in names])
        pixels = np.array([views[name] for name in names])  # [views, 4, 2]
        corners, side, spread, reprojection = tag_side(projections, pixels)

        rays = corners.mean(axis=0) - centers
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        parallax = max(
            math.degrees(math.acos(float(np.clip(a @ b, -1.0, 1.0))))
            for a, b in itertools.combinations(rays, 2)
        )
        tag["parallax_deg"] = round(parallax, 2)
        if parallax < MIN_PARALLAX_DEG:
            tag["skipped"] = f"views differ by only {parallax:.1f} degrees"
            continue

        tag["side"], tag["spread"], tag["reprojection_px"] = side, spread, reprojection
        # How far the result moves when any one view is left out: what a
        # single poor detection or camera pose can do to it.
        if len(names) >= 3:
            keep = ~np.eye(len(names), dtype=bool)
            without = [tag_side(projections[mask], pixels[mask])[1] for mask in keep]
            tag["leave_one_out"] = (max(without) - min(without)) / side
    return tags


def scale_to_tag(dataset: Path, tag_size: float, family: str, apply: bool = True) -> dict:
    """Scale <dataset>/sparse/0 so the tags in its images have side `tag_size`.

    Returns what was measured. Raises if no tag in the images can be measured:
    a reconstruction asked to be metric must not pass for one silently.
    """
    import pycolmap

    if family not in TAG_FAMILIES:
        raise ValueError(f"Unknown tag family '{family}'. Available: {', '.join(TAG_FAMILIES)}")
    if tag_size <= 0.0:
        raise ValueError(f"The tag size must be positive, got {tag_size}.")

    sparse_dir = dataset / "sparse" / "0"
    reconstruction = pycolmap.Reconstruction(str(sparse_dir))
    tags = measure_tags(reconstruction, dataset / "images", family)

    print(f"\n[INFO] Metric scale from AprilTag ({family}, side {tag_size} m)")
    measured = [tag for tag in tags if "side" in tag]
    for tag in tags:
        if "side" in tag:
            stability = f"   leave-one-out {100.0 * tag['leave_one_out']:.1f}%" if "leave_one_out" in tag else ""
            print(f"  tag {tag['id']:<4d} {tag['views']:3d} views   side {tag['side']:.5f} units   "
                  f"sides differ {100.0 * tag['spread']:.1f}%{stability}   "
                  f"reprojection {tag['reprojection_px']:.2f} px")
        else:
            print(f"  tag {tag['id']:<4d} {tag['views']:3d} views   not used: {tag['skipped']}")
    if not measured:
        raise RuntimeError(
            f"No {family} AprilTag could be measured: "
            + ("none was detected in any image." if not tags else "none is seen from two sufficiently different views.")
            + " The reconstruction was left unscaled. Check sfm.tag_family, or set sfm.tag_size to 0 to skip."
        )

    # Several tags are taken to be prints of the same size.
    side = float(np.median([tag["side"] for tag in measured]))
    scale = tag_size / side
    result = {"tag_family": family, "tag_size": tag_size, "scale": scale, "tags": tags}

    if len(measured) > 1:
        disagreement = (max(t["side"] for t in measured) - min(t["side"] for t in measured)) / side
        print(f"  tags disagree by {100.0 * disagreement:.1f}% (all taken to be {tag_size} m)")
    worst = max(max(tag["spread"], tag.get("leave_one_out", 0.0)) for tag in measured)
    if worst > 0.05:
        print(f"[WARN] The tag measurement is only consistent to {100.0 * worst:.0f}%: "
              "expect a scale error of that order.")

    if apply:
        reconstruction.transform(pycolmap.Sim3d(scale, pycolmap.Rotation3d(), np.zeros(3)))
        reconstruction.write(str(sparse_dir))
        print(f"[OK] Scaled the reconstruction by {scale:.5f}: 1 unit = 1 m")
    else:
        print(f"[OK] Scale factor {scale:.5f} (not applied)")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure an AprilTag in an undistorted COLMAP dataset.")
    parser.add_argument("--dataset", type=Path, required=True,
                        help="Undistorted dataset: contains images/ and sparse/0/.")
    parser.add_argument("--tag-size", type=float, required=True,
                        help="Side of the tag's black square, in metres.")
    parser.add_argument("--tag-family", type=str, default="36h11", choices=sorted(TAG_FAMILIES))
    parser.add_argument("--apply", action="store_true",
                        help="Scale the dataset's sparse model in place. Applying twice scales twice.")
    args = parser.parse_args()

    result = scale_to_tag(args.dataset, args.tag_size, args.tag_family, apply=args.apply)
    print(json.dumps({"scale": result["scale"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
