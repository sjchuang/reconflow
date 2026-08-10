#!/usr/bin/env python3
import argparse
import json
import math
import os
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract key frames from a video using SuperPoint + SuperGlue."
    )
    parser.add_argument("--video", type=str, required=True, help="Path to input video.")
    parser.add_argument(
        "--output", "-o", type=str, required=True, help="Directory to save extracted frames."
    )
    parser.add_argument(
        "--max-frames", type=int, default=1500, help="Maximum number of final output frames."
    )
    parser.add_argument(
        "--sample-stride",
        type=int,
        default=8,
        help="Evaluate one frame every N frames.",
    )
    parser.add_argument(
        "--resize-width",
        type=int,
        default=960,
        help="Resize frame width before matching. Height is scaled automatically.",
    )
    parser.add_argument(
        "--min-blur-score",
        type=float,
        default=80.0,
        help="Minimum Laplacian variance for accepting a frame.",
    )
    parser.add_argument(
        "--min-match-ratio",
        type=float,
        default=0.08,
        help="Minimum match ratio to consider two frames sufficiently overlapping.",
    )
    parser.add_argument(
        "--max-match-ratio",
        type=float,
        default=0.35,
        help="If match ratio is above this and motion is small, treat as too redundant.",
    )
    parser.add_argument(
        "--min-avg-motion",
        type=float,
        default=20.0,
        help="Minimum average matched keypoint displacement in pixels.",
    )
    parser.add_argument(
        "--scene-change-match-ratio",
        type=float,
        default=0.03,
        help="If match ratio falls below this, treat it as a scene/layout change and keep it.",
    )
    parser.add_argument(
        "--superpoint-max-keypoints",
        type=int,
        default=1024,
        help="Maximum number of SuperPoint keypoints.",
    )
    parser.add_argument(
        "--superpoint-keypoint-threshold",
        type=float,
        default=0.005,
        help="SuperPoint keypoint threshold.",
    )
    parser.add_argument(
        "--superpoint-nms-radius",
        type=int,
        default=4,
        help="SuperPoint NMS radius.",
    )
    parser.add_argument(
        "--superglue-weights",
        type=str,
        default="outdoor",
        choices=["indoor", "outdoor"],
        help="SuperGlue weight preset.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Inference device.",
    )
    parser.add_argument(
        "--save-metadata",
        action="store_true",
        help="Save metadata JSON files.",
    )
    parser.add_argument(
        "--keep-cache",
        action="store_true",
        help="Keep candidate cache images after finishing.",
    )
    return parser.parse_args()


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def variance_of_laplacian(image_gray: np.ndarray) -> float:
    return cv2.Laplacian(image_gray, cv2.CV_64F).var()


def resize_keep_aspect(image: np.ndarray, target_width: int) -> np.ndarray:
    h, w = image.shape[:2]
    if w == target_width:
        return image
    scale = target_width / float(w)
    new_h = int(round(h * scale))
    return cv2.resize(image, (target_width, new_h), interpolation=cv2.INTER_AREA)


def frame_to_gray_tensor(image_bgr: np.ndarray, device: str) -> torch.Tensor:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray = gray.astype(np.float32) / 255.0
    tensor = torch.from_numpy(gray)[None, None].to(device)
    return tensor


def load_matching_model(args):
    """
    This script expects the SuperGluePretrainedNetwork repository to be available:
    https://github.com/magicleap/SuperGluePretrainedNetwork

    Example:
        git clone https://github.com/magicleap/SuperGluePretrainedNetwork.git
        export PYTHONPATH=$PYTHONPATH:/path/to/SuperGluePretrainedNetwork
    """
    try:
        from models.matching import Matching
    except ImportError as e:
        # Try to export python path
        superglue_path = (
            Path(__file__).resolve().parent.parent
            / "third_party"
            / "Hierarchical-Localization"
            / "third_party"
            / "SuperGluePretrainedNetwork"
        )
        if superglue_path.exists():
            import sys
            sys.path.append(str(superglue_path))
            from models.matching import Matching
        else:
            raise ImportError(
                "Cannot import SuperGluePretrainedNetwork. "
                "Please clone the repository and add it to PYTHONPATH.\n"
                "Example:\n"
                "  git clone https://github.com/magicleap/SuperGluePretrainedNetwork.git\n"
            "  export PYTHONPATH=$PYTHONPATH:/path/to/SuperGluePretrainedNetwork"
        ) from e

    config = {
        "superpoint": {
            "nms_radius": args.superpoint_nms_radius,
            "keypoint_threshold": args.superpoint_keypoint_threshold,
            "max_keypoints": args.superpoint_max_keypoints,
        },
        "superglue": {
            "weights": args.superglue_weights,
            "sinkhorn_iterations": 20,
            "match_threshold": 0.2,
        },
    }

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    model = Matching(config).eval().to(device)
    return model, device


@torch.no_grad()
def match_frames(model, device, img0_bgr: np.ndarray, img1_bgr: np.ndarray):
    inp0 = frame_to_gray_tensor(img0_bgr, device)
    inp1 = frame_to_gray_tensor(img1_bgr, device)

    pred = model({"image0": inp0, "image1": inp1})

    kpts0 = pred["keypoints0"][0].cpu().numpy()
    kpts1 = pred["keypoints1"][0].cpu().numpy()
    matches0 = pred["matches0"][0].cpu().numpy()
    scores0 = pred["matching_scores0"][0].cpu().numpy()

    valid = matches0 > -1
    matched_kpts0 = kpts0[valid]
    matched_kpts1 = kpts1[matches0[valid]]
    matched_scores = scores0[valid]

    n_kpts0 = len(kpts0)
    n_kpts1 = len(kpts1)
    n_matches = len(matched_kpts0)

    denom = max(1, min(n_kpts0, n_kpts1))
    match_ratio = n_matches / float(denom)

    if n_matches > 0:
        motion = np.linalg.norm(matched_kpts1 - matched_kpts0, axis=1)
        avg_motion = float(np.mean(motion))
        median_motion = float(np.median(motion))
        avg_score = float(np.mean(matched_scores))
    else:
        avg_motion = 0.0
        median_motion = 0.0
        avg_score = 0.0

    return {
        "n_kpts0": int(n_kpts0),
        "n_kpts1": int(n_kpts1),
        "n_matches": int(n_matches),
        "match_ratio": float(match_ratio),
        "avg_motion": avg_motion,
        "median_motion": median_motion,
        "avg_score": avg_score,
    }


def should_keep_frame(stats, args):
    match_ratio = stats["match_ratio"]
    avg_motion = stats["avg_motion"]

    if match_ratio < args.scene_change_match_ratio:
        return True, "scene_change"

    if match_ratio < args.min_match_ratio:
        return False, "insufficient_overlap"

    if match_ratio > args.max_match_ratio and avg_motion < args.min_avg_motion:
        return False, "too_redundant"

    if avg_motion < args.min_avg_motion:
        return False, "motion_too_small"

    return True, "good_overlap"


def compute_candidate_score(record):
    """
    Higher score means more useful as a representative frame.
    """
    blur_score = record.get("blur_score", 0.0)
    avg_motion = record.get("avg_motion", 0.0)
    match_ratio = record.get("match_ratio", 0.0)
    reason = record.get("reason", "")

    score = 0.0
    score += min(blur_score, 500.0) * 0.15
    score += min(avg_motion, 100.0) * 1.0

    # Prefer moderate overlap over extremely high redundancy.
    score += max(0.0, 1.0 - abs(match_ratio - 0.20) / 0.20) * 50.0

    if reason == "scene_change":
        score += 15.0
    if reason == "first_frame":
        score += 1000.0
    if reason == "last_frame":
        score += 1000.0

    return float(score)


def select_distributed_candidates(candidates, max_frames, total_frames):
    """
    Select up to max_frames candidates while preserving temporal coverage
    across the whole video.
    """
    if len(candidates) <= max_frames:
        return sorted(candidates, key=lambda x: x["frame_index"])

    # Reserve first and last candidates.
    candidates_sorted = sorted(candidates, key=lambda x: x["frame_index"])
    first_candidate = candidates_sorted[0]
    last_candidate = candidates_sorted[-1]

    reserved = {first_candidate["frame_index"], last_candidate["frame_index"]}
    selected = [first_candidate]
    if last_candidate["frame_index"] != first_candidate["frame_index"]:
        selected.append(last_candidate)

    remaining_budget = max_frames - len(selected)
    if remaining_budget <= 0:
        return sorted(selected, key=lambda x: x["frame_index"])

    middle_candidates = [
        c for c in candidates_sorted
        if c["frame_index"] not in reserved
    ]

    if not middle_candidates:
        return sorted(selected, key=lambda x: x["frame_index"])

    # Create temporal bins so that the selected frames span the full video.
    num_bins = remaining_budget
    bins = [[] for _ in range(num_bins)]

    total_frames_safe = max(total_frames, 1)
    for cand in middle_candidates:
        pos = cand["frame_index"] / float(total_frames_safe)
        idx = min(num_bins - 1, int(pos * num_bins))
        bins[idx].append(cand)

    picked_indices = set(x["frame_index"] for x in selected)

    # First pass: take the best candidate from each occupied bin.
    for bucket in bins:
        if not bucket:
            continue
        best = max(bucket, key=lambda x: x["selection_score"])
        if best["frame_index"] not in picked_indices:
            selected.append(best)
            picked_indices.add(best["frame_index"])

    # Second pass: if still not enough, fill by global score.
    if len(selected) < max_frames:
        leftovers = [
            c for c in middle_candidates
            if c["frame_index"] not in picked_indices
        ]
        leftovers = sorted(
            leftovers,
            key=lambda x: (-x["selection_score"], x["frame_index"])
        )
        need = max_frames - len(selected)
        selected.extend(leftovers[:need])

    # If slightly over due to many occupied bins, trim while preserving order.
    selected = sorted(selected, key=lambda x: x["frame_index"])
    if len(selected) > max_frames:
        indices = np.linspace(0, len(selected) - 1, max_frames).round().astype(int)
        selected = [selected[i] for i in indices]

    return sorted(selected, key=lambda x: x["frame_index"])


def save_candidate_frame(candidate_cache_dir: Path, candidate_id: int, frame_bgr: np.ndarray):
    path = candidate_cache_dir / f"candidate_{candidate_id:06d}.png"
    cv2.imwrite(str(path), frame_bgr)
    return str(path)


def clean_output_dir(output_dir: Path):
    ensure_dir(output_dir)
    for item in output_dir.iterdir():
        if item.is_file():
            item.unlink()


def main():
    args = parse_args()

    output_dir = Path(args.output)
    ensure_dir(output_dir)
    clean_output_dir(output_dir)

    candidate_cache_dir = output_dir / "_candidate_cache"
    if candidate_cache_dir.exists():
        shutil.rmtree(candidate_cache_dir)
    ensure_dir(candidate_cache_dir)

    all_records = []
    candidate_records = []

    model, device = load_matching_model(args)
    print(f"[INFO] Using device: {device}")

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {args.video}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    duration_sec = total_frames / fps if fps > 0 else 0.0

    print(f"[INFO] Video: {args.video}")
    print(f"[INFO] Total frames: {total_frames}")
    print(f"[INFO] FPS: {fps:.3f}")
    print(f"[INFO] Duration: {duration_sec:.2f} sec")

    frame_idx = 0
    candidate_id = 0

    prev_selected_frame_resized = None
    prev_selected_frame_index = None

    last_valid_fullres = None
    last_valid_resized = None
    last_valid_frame_index = None
    last_valid_blur = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_idx % args.sample_stride != 0:
            frame_idx += 1
            continue

        frame_resized = resize_keep_aspect(frame, args.resize_width)
        frame_gray = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2GRAY)
        blur_score = variance_of_laplacian(frame_gray)

        timestamp_sec = frame_idx / max(fps, 1e-6)

        # Track the last valid frame for optional end coverage.
        if blur_score >= args.min_blur_score:
            last_valid_fullres = frame.copy()
            last_valid_resized = frame_resized.copy()
            last_valid_frame_index = frame_idx
            last_valid_blur = float(blur_score)

        if blur_score < args.min_blur_score:
            all_records.append(
                {
                    "frame_index": frame_idx,
                    "timestamp_sec": timestamp_sec,
                    "selected_candidate": False,
                    "reason": "blur_too_high",
                    "blur_score": float(blur_score),
                }
            )
            frame_idx += 1
            continue

        if prev_selected_frame_resized is None:
            cache_path = save_candidate_frame(candidate_cache_dir, candidate_id, frame)
            record = {
                "candidate_id": candidate_id,
                "frame_index": frame_idx,
                "timestamp_sec": timestamp_sec,
                "selected_candidate": True,
                "reason": "first_frame",
                "blur_score": float(blur_score),
                "cache_path": cache_path,
                "selection_score": 0.0,
            }
            record["selection_score"] = compute_candidate_score(record)
            candidate_records.append(record)
            all_records.append(record.copy())

            prev_selected_frame_resized = frame_resized.copy()
            prev_selected_frame_index = frame_idx
            candidate_id += 1

            print(f"[CANDIDATE] frame={frame_idx} reason=first_frame")
            frame_idx += 1
            continue

        stats = match_frames(model, device, prev_selected_frame_resized, frame_resized)
        keep, reason = should_keep_frame(stats, args)

        record = {
            "frame_index": frame_idx,
            "timestamp_sec": timestamp_sec,
            "selected_candidate": keep,
            "reason": reason,
            "blur_score": float(blur_score),
            "reference_frame_index": prev_selected_frame_index,
            **stats,
        }

        if keep:
            cache_path = save_candidate_frame(candidate_cache_dir, candidate_id, frame)
            record["candidate_id"] = candidate_id
            record["cache_path"] = cache_path
            record["selection_score"] = compute_candidate_score(record)

            candidate_records.append(record.copy())

            prev_selected_frame_resized = frame_resized.copy()
            prev_selected_frame_index = frame_idx
            candidate_id += 1

            print(
                "[CANDIDATE] "
                f"frame={frame_idx} "
                f"reason={reason} "
                f"matches={stats['n_matches']} "
                f"ratio={stats['match_ratio']:.4f} "
                f"avg_motion={stats['avg_motion']:.2f}"
            )
        else:
            print(
                "[SKIP] "
                f"frame={frame_idx} "
                f"reason={reason} "
                f"matches={stats['n_matches']} "
                f"ratio={stats['match_ratio']:.4f} "
                f"avg_motion={stats['avg_motion']:.2f}"
            )

        all_records.append(record)
        frame_idx += 1

    cap.release()

    # Ensure the tail of the video can still be represented.
    if last_valid_frame_index is not None:
        need_last = True
        if candidate_records:
            last_candidate_idx = candidate_records[-1]["frame_index"]
            if last_candidate_idx == last_valid_frame_index:
                need_last = False

        if need_last and last_valid_fullres is not None:
            cache_path = save_candidate_frame(candidate_cache_dir, candidate_id, last_valid_fullres)
            tail_record = {
                "candidate_id": candidate_id,
                "frame_index": last_valid_frame_index,
                "timestamp_sec": last_valid_frame_index / max(fps, 1e-6),
                "selected_candidate": True,
                "reason": "last_frame",
                "blur_score": float(last_valid_blur),
                "cache_path": cache_path,
                "selection_score": 0.0,
            }
            tail_record["selection_score"] = compute_candidate_score(tail_record)
            candidate_records.append(tail_record)
            all_records.append(tail_record.copy())
            print(f"[CANDIDATE] frame={last_valid_frame_index} reason=last_frame")

    # De-duplicate candidates by frame index, keeping the highest score.
    best_by_frame = {}
    for cand in candidate_records:
        frame_number = cand["frame_index"]
        if frame_number not in best_by_frame:
            best_by_frame[frame_number] = cand
        else:
            if cand["selection_score"] > best_by_frame[frame_number]["selection_score"]:
                best_by_frame[frame_number] = cand

    candidate_records = sorted(best_by_frame.values(), key=lambda x: x["frame_index"])

    print(f"[INFO] Total candidate frames from full video scan: {len(candidate_records)}")

    final_selected = select_distributed_candidates(
        candidate_records,
        args.max_frames,
        total_frames,
    )

    print(f"[INFO] Final selected frames: {len(final_selected)}")

    final_metadata = []
    for out_idx, cand in enumerate(final_selected):
        src = Path(cand["cache_path"])
        dst = output_dir / f"frame_{out_idx:06d}.png"
        shutil.copy2(src, dst)

        final_metadata.append(
            {
                "output_index": out_idx,
                "frame_index": cand["frame_index"],
                "timestamp_sec": cand["timestamp_sec"],
                "reason": cand["reason"],
                "blur_score": cand.get("blur_score", None),
                "match_ratio": cand.get("match_ratio", None),
                "avg_motion": cand.get("avg_motion", None),
                "selection_score": cand.get("selection_score", None),
                "output_path": str(dst),
            }
        )

    if args.save_metadata:
        with open(output_dir / "all_records.json", "w", encoding="utf-8") as f:
            json.dump(all_records, f, indent=2, ensure_ascii=False)

        with open(output_dir / "candidate_records.json", "w", encoding="utf-8") as f:
            json.dump(candidate_records, f, indent=2, ensure_ascii=False)

        with open(output_dir / "final_selected.json", "w", encoding="utf-8") as f:
            json.dump(final_metadata, f, indent=2, ensure_ascii=False)

        print(f"[INFO] Metadata saved to: {output_dir}")

    if not args.keep_cache:
        shutil.rmtree(candidate_cache_dir, ignore_errors=True)
        print("[INFO] Candidate cache removed.")
    else:
        print(f"[INFO] Candidate cache kept at: {candidate_cache_dir}")

    print("[INFO] Done.")


if __name__ == "__main__":
    main()