#!/usr/bin/env python3
"""
vgpu_patch.py

Make a 3DGRUT tree usable on GPUs without CUDA memory-pool support.

NVIDIA vGPU profiles (e.g. "RTX Pro 6000 Blackwell DC-96Q") report
cudaDevAttrMemoryPoolsSupported == 0, so every cudaMallocAsync call fails with
cudaErrorNotSupported (801) while plain cudaMalloc works. 3DGRUT allocates its
OptiX BVH/GAS/IAS and 3DGUT scratch buffers exclusively through the async API,
so unpatched it leaves null device pointers behind and dies with a misleading
cudaErrorIllegalAddress at the next, unrelated CUDA call.

This installs vgpu_malloc_compat.h into the tree and makes jit.py force-include
it into every native translation unit. The probe happens at runtime inside the
header, so on hardware that does support pools the real async API is used and
behaviour is unchanged.

Two different 3DGRUT trees need this — our own third_party/3dgrut and the
3DGRUT-ArtiFixer fork vendored inside ArtiFixer — and they sit at different
revisions, so this patches by structure rather than applying a git diff.

Usage:
    python3 src/vgpu_patch.py third_party/3dgrut
    python3 src/vgpu_patch.py --check third_party/3dgrut
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
HEADER_SRC = REPO_ROOT / "third_party" / "patches" / "vgpu_malloc_compat.h"
HEADER_NAME = "vgpu_malloc_compat.h"

MARKER = "vgpu_malloc_compat.h"

CFLAGS_ANCHOR = '    cflags = [\n        "-DNVDR_TORCH",\n    ]\n'
CUDA_ANCHOR = '    cuda_cflags = [\n        "-DNVDR_TORCH",\n'

CFLAGS_INJECT = '''
    # Route cudaMallocAsync/cudaFreeAsync through a shim that falls back to the
    # synchronous allocator on devices without CUDA memory-pool support (vGPU
    # profiles). The probe is done at runtime inside the header, so this is a
    # no-op on hardware that supports pools. See vgpu_malloc_compat.h.
    _alloc_compat_header = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vgpu_malloc_compat.h")
    _alloc_compat = os.environ.get("THREEDGRUT_NO_ALLOC_COMPAT", "0") != "1" and os.path.isfile(
        _alloc_compat_header
    )
    if _alloc_compat:
        if os.name == "nt":
            cflags.append(f"/FI{_alloc_compat_header}")
        else:
            # nvcc rejects the glued "-include<path>" form, so keep flag and
            # path as separate tokens (gcc accepts that spelling too).
            cflags += ["-include", _alloc_compat_header]
'''

CUDA_INJECT = '''    if _alloc_compat:
        cuda_cflags += ["-include", _alloc_compat_header]
'''


def find_jit(root: Path) -> Path:
    jit = root / "threedgrut" / "utils" / "jit.py"
    if not jit.is_file():
        raise FileNotFoundError(f"Not a 3DGRUT tree (missing {jit})")
    return jit


def is_patched(root: Path) -> bool:
    jit = find_jit(root)
    header = jit.parent / HEADER_NAME
    return header.is_file() and MARKER in jit.read_text()


def patch(root: Path) -> bool:
    """Returns True if the tree was modified, False if it was already patched."""
    jit = find_jit(root)

    if is_patched(root):
        return False

    if not HEADER_SRC.is_file():
        raise FileNotFoundError(f"Missing shim header: {HEADER_SRC}")

    shutil.copy2(HEADER_SRC, jit.parent / HEADER_NAME)

    text = jit.read_text()

    if "import os" not in text:
        raise RuntimeError(f"{jit} does not import os; cannot patch safely.")

    # Anchor on the flag lists that torch.utils.cpp_extension.load is called
    # with. Both trees build them the same way; bail loudly if that changes so
    # the failure is a clear error rather than a silently unpatched build.
    if CFLAGS_ANCHOR not in text:
        raise RuntimeError(
            f"Could not find the cflags block in {jit}.\n"
            "The 3DGRUT tree has changed shape; port this patch before using vGPU hardware."
        )
    if CUDA_ANCHOR not in text:
        raise RuntimeError(
            f"Could not find the cuda_cflags block in {jit}.\n"
            "The 3DGRUT tree has changed shape; port this patch before using vGPU hardware."
        )

    text = text.replace(CFLAGS_ANCHOR, CFLAGS_ANCHOR + CFLAGS_INJECT, 1)

    # Insert after the cuda_cflags list literal closes.
    start = text.index(CUDA_ANCHOR)
    close = text.index("    ]\n", start) + len("    ]\n")
    text = text[:close] + CUDA_INJECT + text[close:]

    jit.write_text(text)
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, nargs="+", help="3DGRUT tree(s) to patch.")
    parser.add_argument("--check", action="store_true", help="Report status only; do not modify anything.")
    args = parser.parse_args()

    failed = False
    for root in args.root:
        root = root.resolve()
        try:
            if args.check:
                print(f"{'patched  ' if is_patched(root) else 'UNPATCHED'} {root}")
                continue
            changed = patch(root)
            print(f"{'patched  ' if changed else 'already  '} {root}")
        except Exception as exc:  # noqa: BLE001 - surface the reason, keep going
            print(f"FAILED    {root}: {exc}", file=sys.stderr)
            failed = True

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
