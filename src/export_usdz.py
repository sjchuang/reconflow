#!/usr/bin/env python3
"""
export_usdz.py

Export a 3DGRUT checkpoint to a NuRec USDZ using the exporter that belongs to
the tree the checkpoint came from.

ArtiFixer vendors an older 3DGRUT fork whose export API differs from upstream:
upstream has `threedgrut.export.scripts.export_usd` (a CLI taking
--format nurec), while the fork has no such module and instead exposes a
`USDZExporter` class driven by the `export_usdz` config block, invoked from its
trainer at the end of a run. Since the ArtiFixer3D distillation finishes and
writes its checkpoint without that flag set, the USD has to be produced
afterwards — which is what this does.

The fork's USDZExporter already emits NuRec (it builds the payload through
nurec_templates / serialize_nurec_usd), so the output is the same family as the
upstream `--format nurec` export.

Run this with the fork on PYTHONPATH:

    PYTHONPATH=third_party/ArtiFixer/thirdparty/3DGRUT-ArtiFixer \\
        python3 src/export_usdz.py <checkpoint.pt> <output.usdz>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path, help="3DGRUT checkpoint (.pt).")
    parser.add_argument("output", type=Path, help="Output .usdz path.")
    parser.add_argument("--no-normalizing-transform", action="store_true",
                        help="Skip the upright/normalizing transform.")
    args = parser.parse_args()

    import torch
    from threedgrut.export.usdz_exporter import USDZExporter
    from threedgrut.model.model import MixtureOfGaussians

    checkpoint_path = args.checkpoint.resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    print(f"[export] loading {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    conf = checkpoint["config"]

    print(f"[export] global_step={checkpoint.get('global_step')} render.method={conf['render']['method']}")

    # The exporter reads apply_normalizing_transform off the config block, and
    # skips the transform when no dataset is supplied.
    if args.no_normalizing_transform:
        conf["export_usdz"]["apply_normalizing_transform"] = False

    model = MixtureOfGaussians(conf)
    model.init_from_checkpoint(checkpoint)
    model.build_acc()

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    USDZExporter().export(model, output, dataset=None, conf=conf)

    if not output.is_file():
        raise RuntimeError(f"Exporter did not produce {output}")

    print(f"[export] wrote {output} ({output.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
