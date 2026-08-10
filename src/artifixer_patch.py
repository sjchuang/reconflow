#!/usr/bin/env python3
"""
artifixer_patch.py

Collapse duplicate cameras in ArtiFixer's distillation input.

ArtiFixer builds the ArtiFixer3D distillation dataset with one COLMAP camera
per image (`camera_id = len(colmap_cameras) + 1`, unconditionally). On a
1350-view scene every one of those cameras carries *identical* intrinsics —
verified as model=OPENCV, 1915x1077, same params for all 1350.

3DGRUT then precomputes ray tensors per unique camera id. At that resolution
each camera costs ~50 MB (rays_ori + rays_dir, float32), so 1350 identical
cameras allocate ~67 GB of pure duplication. On a 94 GB host that means the
distill phase is OOM-killed (exit 137 / -SIGKILL) while loading the dataset,
before it ever touches the GPU — and adding swap does not help, because the
requirement scales with view count rather than being a fixed near-miss.

This patch dedupes cameras with identical (model, width, height, params) just
before cameras.bin/images.bin are written, remapping image camera_ids to match.
It is lossless: cameras that genuinely differ are still written separately, so
scenes with per-image intrinsics are unaffected.

Usage:
    python3 src/artifixer_patch.py third_party/ArtiFixer
    python3 src/artifixer_patch.py --check third_party/ArtiFixer
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


MARKER = "_dedupe_identical_cameras"

HELPER = '''

def _dedupe_identical_cameras(cameras, images):
    """Collapse cameras with identical intrinsics and remap image camera ids.

    3DGRUT allocates ray tensors per unique camera id, so emitting one camera
    per image costs ~50 MB per view at 1915x1077 and OOM-kills the distill
    phase on large scenes. Cameras that genuinely differ are preserved.
    """
    key_to_new_id: dict[tuple, int] = {}
    old_to_new: dict[int, int] = {}
    deduped = []

    for camera in cameras:
        key = (camera.model, camera.width, camera.height, tuple(camera.params))
        new_id = key_to_new_id.get(key)
        if new_id is None:
            new_id = len(deduped) + 1
            key_to_new_id[key] = new_id
            deduped.append(camera._replace(id=new_id))
        old_to_new[camera.id] = new_id

    remapped = [
        (image_id, qvec, tvec, old_to_new[camera_id], name)
        for image_id, qvec, tvec, camera_id, name in images
    ]

    if len(deduped) != len(cameras):
        print(
            f"[artifixer-patch] collapsed {len(cameras)} cameras -> {len(deduped)} "
            f"unique (saves ~{(len(cameras) - len(deduped)) * 0.05:.1f} GB of ray tensors)"
        )

    return deduped, remapped
'''

ANCHOR = '    write_colmap_cameras(sparse_dir / "cameras.bin", colmap_cameras)\n'
REPLACEMENT = (
    "    colmap_cameras, colmap_images = _dedupe_identical_cameras(colmap_cameras, colmap_images)\n"
    '    write_colmap_cameras(sparse_dir / "cameras.bin", colmap_cameras)\n'
)

HELPER_ANCHOR = "def write_colmap_cameras("


def target(root: Path) -> Path:
    path = root / "data_processing" / "artifixer3d.py"
    if not path.is_file():
        raise FileNotFoundError(f"Not an ArtiFixer checkout (missing {path})")
    return path


def is_patched(root: Path) -> bool:
    return MARKER in target(root).read_text()


def patch(root: Path) -> bool:
    path = target(root)
    text = path.read_text()

    if MARKER in text:
        return False

    if ANCHOR not in text:
        raise RuntimeError(
            f"Could not find the cameras.bin write in {path}.\n"
            "ArtiFixer has changed shape; port this patch before distilling large scenes."
        )
    if HELPER_ANCHOR not in text:
        raise RuntimeError(f"Could not find write_colmap_cameras in {path}.")

    # Define the helper above write_colmap_cameras, then call it at the write site.
    text = text.replace(HELPER_ANCHOR, HELPER.lstrip("\n") + "\n\n" + HELPER_ANCHOR, 1)
    text = text.replace(ANCHOR, REPLACEMENT, 1)

    path.write_text(text)
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, nargs="+", help="ArtiFixer checkout(s) to patch.")
    parser.add_argument("--check", action="store_true", help="Report status only.")
    args = parser.parse_args()

    failed = False
    for root in args.root:
        root = root.resolve()
        try:
            if args.check:
                print(f"{'patched  ' if is_patched(root) else 'UNPATCHED'} {root}")
                continue
            print(f"{'patched  ' if patch(root) else 'already  '} {root}")
        except Exception as exc:  # noqa: BLE001
            print(f"FAILED    {root}: {exc}", file=sys.stderr)
            failed = True

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
