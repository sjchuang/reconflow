#!/usr/bin/env python3
"""
ppisp_report_patch.py

Stop a 3DGRUT tree from writing ppisp_report/ at the end of training.

3DGRUT's trainer exports a per-camera PPISP report whenever PPISP is the
post-processing method, with no config key to turn it off. PPISP is this
pipeline's default, so every run would write one. The report is diagnostic
only: neither the checkpoint nor the USD export depends on it.

This patches by structure rather than applying a git diff, so it survives
moving the third_party/3dgrut submodule to another revision.

Usage:
    python3 src/ppisp_report_patch.py third_party/3dgrut
    python3 src/ppisp_report_patch.py --check third_party/3dgrut
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


MARKER = "disabled by reconflow (src/ppisp_report_patch.py)"

ANCHOR = (
    "        # Export post-processing report (PPISP-based)\n"
    '        if self.post_processing is not None and conf.post_processing.method == "ppisp":\n'
    "            from ppisp.report import export_ppisp_report\n"
)

REPLACEMENT = (
    "        # Export post-processing report (PPISP-based)\n"
    f"        export_ppisp_report_enabled = False  # {MARKER}\n"
    "        if (\n"
    "            export_ppisp_report_enabled\n"
    "            and self.post_processing is not None\n"
    '            and conf.post_processing.method == "ppisp"\n'
    "        ):\n"
    "            from ppisp.report import export_ppisp_report\n"
)


def find_trainer(root: Path) -> Path:
    trainer = root / "threedgrut" / "trainer.py"
    if not trainer.is_file():
        raise FileNotFoundError(f"Not a 3DGRUT tree (missing {trainer})")
    return trainer


def is_patched(root: Path) -> bool:
    return MARKER in find_trainer(root).read_text()


def patch(root: Path) -> bool:
    """Returns True if the tree was modified, False if it was already patched."""
    trainer = find_trainer(root)
    text = trainer.read_text()

    if MARKER in text:
        return False

    # Bail loudly if the block changes shape, so the failure is a clear error
    # rather than a report that quietly comes back.
    if text.count(ANCHOR) != 1:
        raise RuntimeError(
            f"Could not find the PPISP report block in {trainer}.\n"
            "The 3DGRUT tree has changed shape; port this patch."
        )

    trainer.write_text(text.replace(ANCHOR, REPLACEMENT, 1))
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
