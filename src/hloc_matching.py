"""Visualize SuperPoint + SuperGlue matching between two images.

Usage:
    python hloc_matching.py /path/to/image1.png /path/to/image2.png

Optional flags let you tune the SuperPoint/SuperGlue configs and where the
visualization is written. Run with -h for details.
"""

import argparse
import os
from pathlib import Path

import cv2
import imageio.v2 as imageio
import matplotlib

if not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")  # headless: render frames off-screen
import matplotlib.pyplot as plt
import numpy as np
import torch

from hloc import extract_features, match_features
from hloc.extract_features import resize_image
from hloc.utils.base_model import dynamic_load
from hloc.utils.io import read_image
from hloc.utils import viz  # official hloc 2D visualization primitives
from hloc import extractors, matchers


def preprocess(path, grayscale, resize_max):
    """Load an image and resize it like hloc's ImageDataset does.

    Returns the float tensor fed to SuperPoint (grayscale if the config asks
    for it) plus a *color* RGB image resized to the same dimensions, kept for
    visualization so keypoint coordinates line up with the displayed pixels.
    """
    image = read_image(path, grayscale).astype(np.float32)
    color = read_image(path, grayscale=False).astype(np.float32)  # RGB for plotting
    size = image.shape[:2][::-1]  # (w, h)

    size_new = size
    if resize_max:
        scale = resize_max / max(size)
        if scale < 1.0:
            size_new = tuple(int(round(x * scale)) for x in size)
            image = resize_image(image, size_new, "cv2_area")
    if size_new != size:
        color = resize_image(color, size_new, "cv2_area")

    if grayscale:
        tensor = image[None]  # (1, H, W)
    else:
        tensor = image.transpose((2, 0, 1))  # (3, H, W)
    tensor = torch.from_numpy(tensor / 255.0).float()[None]  # add batch dim

    return tensor, color.astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image1", type=Path)
    parser.add_argument("image2", type=Path)
    parser.add_argument(
        "--feature_conf",
        default="superpoint_aachen",
        choices=list(extract_features.confs.keys()),
        help="hloc feature extractor config (default: superpoint_aachen)",
    )
    parser.add_argument(
        "--matcher_conf",
        default="superglue",
        choices=list(match_features.confs.keys()),
        help="hloc matcher config (default: superglue)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("hloc_matching.gif"),
        help="where to save the animated GIF visualization",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=10.0,
        help="total length of the GIF in seconds (default: 10)",
    )
    parser.add_argument(
        "--max-matches",
        type=int,
        default=None,
        help="cap the number of match lines drawn, keeping the most confident "
        "ones and truncating the rest (default: no limit)",
    )
    parser.add_argument(
        "--lw",
        type=float,
        default=0.5,
        help="match line width (default: 0.5 — thin, like the hloc notebooks)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=150,
        help="render DPI; higher = more resolution so thin lines stay crisp "
        "(default: 150)",
    )
    parser.add_argument(
        "--max_width",
        type=int,
        default=1800,
        help="downscale GIF frames to this max width to limit file size "
        "(default: 1800; 0 disables)",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="torch device (default: cuda if available else cpu)",
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    feature_conf = extract_features.confs[args.feature_conf]
    matcher_conf = match_features.confs[args.matcher_conf]
    print(f"Device: {device}")
    print(f"Extractor: {args.feature_conf} -> {feature_conf['model']}")
    print(f"Matcher:   {args.matcher_conf} -> {matcher_conf['model']}")

    # --- Load models ---------------------------------------------------------
    Extractor = dynamic_load(extractors, feature_conf["model"]["name"])
    extractor = Extractor(feature_conf["model"]).eval().to(device)
    Matcher = dynamic_load(matchers, matcher_conf["model"]["name"])
    matcher = Matcher(matcher_conf["model"]).eval().to(device)

    prep = feature_conf.get("preprocessing", {})
    grayscale = prep.get("grayscale", True)
    resize_max = prep.get("resize_max", None)

    tensor0, img0 = preprocess(args.image1, grayscale, resize_max)
    tensor1, img1 = preprocess(args.image2, grayscale, resize_max)
    tensor0, tensor1 = tensor0.to(device), tensor1.to(device)

    # --- Extract features ----------------------------------------------------
    with torch.no_grad():
        feats0 = extractor({"image": tensor0})
        feats1 = extractor({"image": tensor1})

    kpts0 = feats0["keypoints"][0].cpu().numpy()
    kpts1 = feats1["keypoints"][0].cpu().numpy()
    print(f"SuperPoint: {len(kpts0)} keypoints in image1, {len(kpts1)} in image2")

    # --- Match ---------------------------------------------------------------
    # The extractor returns keypoints/scores/descriptors as length-1 lists
    # (one entry per batch element); SuperGlue wants batched tensors, so stack.
    def batched(v):
        if isinstance(v, (list, tuple)):
            return torch.stack(list(v), dim=0)
        return v

    data = {}
    for k in feats0:
        data[k + "0"] = batched(feats0[k])
    for k in feats1:
        data[k + "1"] = batched(feats1[k])
    data["image0"] = tensor0
    data["image1"] = tensor1
    with torch.no_grad():
        pred = matcher(data)

    matches0 = pred["matches0"][0].cpu().numpy()  # index into kpts1, or -1
    scores0 = pred["matching_scores0"][0].cpu().numpy()
    valid = matches0 > -1
    mkpts0 = kpts0[valid]
    mkpts1 = kpts1[matches0[valid]]
    mscores = scores0[valid]
    print(f"SuperGlue: {valid.sum()} matches")

    # --- Visualize -----------------------------------------------------------
    animate(
        img0, img1, kpts0, kpts1, mkpts0, mkpts1, mscores,
        args.output, args.duration, args.max_width, args.lw, args.dpi,
        args.max_matches,
    )


def fig_to_array(fig):
    """Rasterize the current Matplotlib figure to an (H, W, 3) uint8 array."""
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    return buf[..., :3].copy()


def render_frame(img0, img1, kpts0, kpts1, mk0, mk1, colors, k, n, lw, dpi):
    """Render one frame with the official hloc viz: image pair + the first
    ``k`` matches drawn as thin ConnectionPatch lines colored by confidence
    (hloc's ``cm_RdGn``: red = low, green = high)."""
    # Image pair on two side-by-side axes (same primitive as the hloc notebooks).
    viz.plot_images([img0, img1], dpi=dpi)
    # All detected keypoints, faint and small.
    viz.plot_keypoints([kpts0, kpts1], colors="lime", ps=1)
    if k > 0:
        viz.plot_matches(mk0[:k], mk1[:k], color=colors[:k], lw=lw, ps=2, a=0.9)
    viz.add_text(0, f"SuperPoint + SuperGlue  {k}/{n} matches", fs=12)
    frame = fig_to_array(plt.gcf())
    plt.close("all")
    return frame


def animate(
    img0, img1, kpts0, kpts1, mkpts0, mkpts1, mscores, output, duration, max_width,
    lw, dpi, max_matches=None,
):
    """Render a GIF that reveals every match connection one at a time.

    Built on hloc's ``utils.viz`` primitives (``plot_images`` / ``plot_matches``)
    like the official InLoc pipeline notebook, so lines are thin
    ``ConnectionPatch`` segments colored by SuperGlue confidence via ``cm_RdGn``
    (red = low, green = high). The strongest matches appear first and the whole
    clip lasts ``duration`` seconds. If ``max_matches`` is set, only that many
    of the most confident matches are drawn and the rest are truncated.
    """
    # Reveal most confident matches first.
    order = np.argsort(-mscores)
    if max_matches is not None and max_matches >= 0:
        order = order[:max_matches]
    mk0, mk1 = mkpts0[order], mkpts1[order]
    colors = viz.cm_RdGn(mscores[order]).tolist()
    n = len(order)

    frames = []
    for k in range(1, n + 1):
        frames.append(render_frame(img0, img1, kpts0, kpts1, mk0, mk1, colors, k, n, lw, dpi))

    if not frames:  # no matches found
        frames = [render_frame(img0, img1, kpts0, kpts1, mk0, mk1, colors, 0, 0, lw, dpi)]

    # tight_layout can wobble the canvas by a pixel; pin every frame to one shape.
    h, w = frames[0].shape[:2]
    frames = [
        f if f.shape[:2] == (h, w) else cv2.resize(f, (w, h)) for f in frames
    ]

    # Optionally downscale to keep the GIF a sane size.
    if max_width and w > max_width:
        size = (max_width, int(round(h * max_width / w)))
        frames = [cv2.resize(f, size, interpolation=cv2.INTER_AREA) for f in frames]

    # Spread all frames evenly across the requested total duration.
    per_frame_ms = max(20.0, duration * 1000.0 / len(frames))  # ms per frame
    imageio.mimsave(output, frames, duration=per_frame_ms, loop=0)
    print(
        f"Saved {n}-match animation ({len(frames)} frames, "
        f"~{len(frames) * per_frame_ms / 1000:.1f}s) to {output}"
    )


if __name__ == "__main__":
    main()
