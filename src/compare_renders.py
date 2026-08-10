#!/usr/bin/env python3
"""
compare_renders.py

Score rendered views against the real captured images, so competing render
configurations can be compared on numbers rather than impressions.

Each render directory is matched to the ground-truth images by frame index
parsed from the filename (renders are usually 00000.png while the captured
frames are frame_000000.png), then compared on PSNR / SSIM / LPIPS. Renders are
resized to the ground-truth resolution when they differ, so configurations that
train at reduced resolution stay comparable.

Only the frames a run actually rendered are scored, and the intersection across
all runs is reported so every configuration is measured on the same views.

Usage:
    python3 src/compare_renders.py \\
        --gt outputs/cpc_8f/sfm/undistorted/images \\
        --renders baseline=outputs/.../ours_30000/renders \\
        --renders artifixer3d=outputs/.../ours_30000/renders \\
        --limit 100
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path


INDEX_RE = re.compile(r"(\d+)")


def index_of(path: Path) -> int | None:
    matches = INDEX_RE.findall(path.stem)
    return int(matches[-1]) if matches else None


def index_map(directory: Path) -> dict[int, Path]:
    out: dict[int, Path] = {}
    for p in sorted(directory.iterdir()):
        if p.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        idx = index_of(p)
        if idx is not None:
            out.setdefault(idx, p)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gt", type=Path, required=True, help="Ground-truth image directory.")
    parser.add_argument("--renders", action="append", required=True, metavar="NAME=DIR[:STRIDE]",
                        help="Render directory to score, as name=path or name=path:stride. "
                             "Repeatable. Stride maps render index i to ground-truth index "
                             "i*stride, which is how a run that rendered only its test split "
                             "(test_split_interval=8 -> every 8th frame) lines up with the "
                             "captured frames. Inferred from the frame counts when omitted.")
    parser.add_argument("--limit", type=int, default=None, help="Score at most N evenly spaced views.")
    parser.add_argument("--no-lpips", action="store_true", help="Skip LPIPS (avoids loading a network).")
    args = parser.parse_args()

    import numpy as np
    import torch
    from PIL import Image
    from torchmetrics.functional import peak_signal_noise_ratio, structural_similarity_index_measure

    lpips_metric = None
    if not args.no_lpips:
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

        lpips_metric = LearnedPerceptualImagePatchSimilarity(net_type="vgg", normalize=True).cuda()

    gt = index_map(args.gt)
    if not gt:
        raise SystemExit(f"No ground-truth images in {args.gt}")

    runs: dict[str, dict[int, Path]] = {}
    for spec in args.renders:
        if "=" not in spec:
            raise SystemExit(f"--renders expects name=path[:stride], got {spec!r}")
        name, _, path = spec.partition("=")

        stride = None
        if ":" in path:
            path, _, stride_text = path.rpartition(":")
            stride = int(stride_text)

        directory = Path(path)
        if not directory.is_dir():
            raise SystemExit(f"Not a directory: {directory}")

        rendered = index_map(directory)

        # A run that rendered only its test split has ~len(gt)/interval frames;
        # matching index-to-index would score it against the wrong images and
        # make it look far worse than it is.
        if stride is None:
            stride = max(1, round(len(gt) / max(1, len(rendered))))
            # A partial run also has "too few" frames, but its indices are the
            # real frame numbers. Inferring a stride there maps past the end of
            # the ground truth, so fall back to 1:1 rather than scoring against
            # the wrong images.
            if stride > 1 and max(rendered) * stride > max(gt):
                print(f"{name:<16} inferred stride={stride} exceeds ground-truth range; "
                      f"using 1:1 (looks like a partial run)")
                stride = 1

        runs[name] = {idx * stride: p for idx, p in sorted(rendered.items())}
        print(f"{name:<16} {len(rendered):>5} renders  stride={stride}"
              f"  -> gt indices {min(runs[name])}..{max(runs[name])}")

    # Score every run on the same views, so the comparison is like for like.
    common = set(gt)
    for mapping in runs.values():
        common &= set(mapping)
    shared = sorted(common)
    if not shared:
        raise SystemExit("No frame indices shared between ground truth and all render dirs.")

    if args.limit and args.limit < len(shared):
        step = len(shared) / args.limit
        shared = [shared[min(len(shared) - 1, int(i * step))] for i in range(args.limit)]

    print(f"ground truth : {args.gt}  ({len(gt)} frames)")
    print(f"scoring      : {len(shared)} shared views\n")

    def load(path: Path, size=None) -> torch.Tensor:
        img = Image.open(path).convert("RGB")
        if size is not None and img.size != size:
            img = img.resize(size, Image.LANCZOS)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).cuda()

    header = f"{'run':<16} {'PSNR':>8} {'SSIM':>8}" + ("" if args.no_lpips else f" {'LPIPS':>8}")
    print(header)
    print("-" * len(header))

    for name, mapping in runs.items():
        psnrs, ssims, lpipss = [], [], []
        for idx in shared:
            target = load(gt[idx])
            size = (target.shape[-1], target.shape[-2])
            pred = load(mapping[idx], size=size)
            psnrs.append(peak_signal_noise_ratio(pred, target, data_range=1.0).item())
            ssims.append(structural_similarity_index_measure(pred, target, data_range=1.0).item())
            if lpips_metric is not None:
                lpipss.append(lpips_metric(pred.clamp(0, 1), target.clamp(0, 1)).item())
        line = f"{name:<16} {np.mean(psnrs):>8.3f} {np.mean(ssims):>8.4f}"
        if lpipss:
            line += f" {np.mean(lpipss):>8.4f}"
        print(line)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
