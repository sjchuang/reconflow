#!/usr/bin/env python3
"""
viewer.py

Browse a project in the browser. One 3D scene with a layer per stage, each
shown only if the stage that produces it has run:

    key frames    the selected frames, as camera frusta at their SfM poses
                  (a plain gallery while the sfm stage has not run yet)
    point cloud   the sparse SfM reconstruction, and the densified one once the
                  dense stage has run
    rendering     the trained radiance field, rendered live from wherever the
                  browser camera is

The rendering layer loads the newest checkpoint under <project>/render and
applies the post-processing it was trained with, so stepping onto a key frame
puts the field's rendering directly behind the photo it was trained on.

Example:
    python3 src/viewer.py --project runs/clip
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile
import time
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from render import latest_checkpoint


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

THUMBNAIL_WIDTH = 240  # frustum textures
PREVIEW_WIDTH = 960  # side panel image

FRUSTUM_COLOR = (90, 130, 220)
SELECTED_COLOR = (255, 170, 40)


@dataclass
class KeyFrame:
    path: Path
    # Camera-to-world pose (OpenCV convention: x right, y down, z forward) and
    # vertical field of view. None until the sfm stage has registered the frame.
    c2w: np.ndarray | None = None
    fov_y: float | None = None
    aspect: float | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Browse a project's key frames, SfM point cloud and rendering in the browser.",
    )
    parser.add_argument("--project", type=Path, required=True,
                        help="Project directory, as passed to run.sh --project.")
    parser.add_argument("--host", type=str, default="127.0.0.1",
                        help="Address to serve on. Use 0.0.0.0 to reach the viewer from another machine.")
    parser.add_argument("--port", type=int, default=8080, help="Port to serve on.")
    parser.add_argument("--no-browser", action="store_true",
                        help="Do not open the viewer in a browser window.")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Project contents
# ---------------------------------------------------------------------------
def list_images(directory: Path) -> list[Path]:
    return sorted(p for p in directory.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def read_rgb(path: Path, width: int) -> np.ndarray:
    """Image as RGB uint8, shrunk to at most `width` pixels wide."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Could not read image: {path}")
    h, w = image.shape[:2]
    if w > width:
        image = cv2.resize(image, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def load_sfm(sparse_dir: Path, images_dir: Path) -> tuple[list[KeyFrame], np.ndarray, np.ndarray]:
    """Registered key frames with their poses, plus the sparse point cloud."""
    import pycolmap

    reconstruction = pycolmap.Reconstruction(str(sparse_dir))

    frames = []
    for image in sorted(reconstruction.images.values(), key=lambda i: i.name):
        path = images_dir / image.name
        if not image.has_pose or not path.is_file():
            continue
        camera = reconstruction.cameras[image.camera_id]
        world_from_cam = image.cam_from_world().inverse()
        c2w = np.eye(4)
        c2w[:3, :3] = world_from_cam.rotation.matrix()
        c2w[:3, 3] = world_from_cam.translation
        frames.append(KeyFrame(
            path=path,
            c2w=c2w,
            fov_y=2.0 * math.atan(0.5 * camera.height / camera.focal_length_y),
            aspect=camera.width / camera.height,
        ))

    points3d = reconstruction.points3D.values()
    points = np.array([p.xyz for p in points3d], dtype=np.float32).reshape(-1, 3)
    colors = np.array([p.color for p in points3d], dtype=np.uint8).reshape(-1, 3)
    return frames, points, colors


def load_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Points and colours of the PLY the dense stage writes."""
    from plyfile import PlyData

    vertex = PlyData.read(str(path))["vertex"]
    points = np.stack([vertex["x"], vertex["y"], vertex["z"]], axis=1).astype(np.float32)
    colors = np.stack([vertex["red"], vertex["green"], vertex["blue"]], axis=1).astype(np.uint8)
    return points, colors


# ---------------------------------------------------------------------------
# Radiance field
# ---------------------------------------------------------------------------
class FieldRenderer:
    """Renders a trained 3DGRUT checkpoint from an arbitrary pinhole camera."""

    def __init__(self, checkpoint: Path, dataset: Path):
        import torch
        from threedgrut.render import Renderer

        self.torch = torch
        # Renderer.from_checkpoint is 3DGRUT's own loader: it rebuilds the
        # model and whichever post-processing the checkpoint was trained with.
        # It also insists on an output directory for a summary writer nobody
        # needs here, so hand it one that disappears with the viewer.
        self._scratch = tempfile.TemporaryDirectory(prefix="reconflow-viewer-")
        loaded = Renderer.from_checkpoint(
            checkpoint_path=str(checkpoint),
            out_dir=self._scratch.name,
            path=str(dataset),
            save_gt=False,
            computes_extra_metrics=False,
        )
        self.model = loaded.model
        self.conf = loaded.conf
        self.post_processing = loaded.post_processing
        self.feature_decoder = loaded.feature_decoder
        self.step = loaded.global_step

    def render(self, c2w: np.ndarray, fov_y: float, width: int, height: int) -> np.ndarray:
        """RGB uint8 image of shape [height, width, 3]."""
        from threedgrut.datasets.protocols import Batch
        from threedgrut.datasets.utils import create_pixel_coords
        from threedgrut.utils.render import apply_background, apply_feature_decoder, apply_post_processing

        torch = self.torch
        device = "cuda"
        focal = 0.5 * height / math.tan(0.5 * fov_y)

        u, v = torch.meshgrid(
            torch.arange(width, device=device, dtype=torch.float32) + 0.5,
            torch.arange(height, device=device, dtype=torch.float32) + 0.5,
            indexing="xy",
        )
        directions = torch.stack(((u - 0.5 * width) / focal, (v - 0.5 * height) / focal, torch.ones_like(u)), dim=-1)
        directions = torch.nn.functional.normalize(directions, dim=-1)

        batch = Batch(
            intrinsics=[focal, focal, 0.5 * width, 0.5 * height],
            T_to_world=torch.from_numpy(c2w.astype(np.float32)).to(device).unsqueeze(0),
            rays_ori=torch.zeros((1, height, width, 3), device=device, dtype=torch.float32),
            rays_dir=directions.unsqueeze(0),
            # A view no training frame corresponds to: post-processing then
            # predicts exposure and colour instead of looking them up.
            camera_idx=0,
            pixel_coords=create_pixel_coords(width, height, device=device),
        )

        with torch.no_grad():
            outputs = self.model(batch)
            if self.feature_decoder is not None:
                outputs = apply_feature_decoder(
                    self.feature_decoder, outputs, batch, training=False,
                    center_ray_encoding=bool(getattr(self.conf.model.nht_decoder, "center_ray_encoding", False)),
                )
            outputs = apply_background(self.model.background, outputs, batch, training=False)
            if self.post_processing is not None:
                outputs = apply_post_processing(self.post_processing, outputs, batch, training=False)
            image = outputs["pred_features"][0].clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8)
        return image.cpu().numpy()


# ---------------------------------------------------------------------------
# Viewer
# ---------------------------------------------------------------------------
def scene_up(frames: list[KeyFrame]) -> np.ndarray:
    """World up direction: opposite the cameras' average image-down axis.

    A COLMAP world frame has no canonical up, but hand-held and vehicle
    footage is shot roughly upright, so the cameras agree on it.
    """
    down = np.mean([f.c2w[:3, 1] for f in frames], axis=0)
    norm = np.linalg.norm(down)
    return -down / norm if norm > 1e-6 else np.array([0.0, -1.0, 0.0])


def scene_sizes(frames: list[KeyFrame]) -> tuple[float, float]:
    """(frustum scale, point size) that suit the extent the cameras cover."""
    centers = np.array([f.c2w[:3, 3] for f in frames])
    extent = float(np.linalg.norm(centers.max(axis=0) - centers.min(axis=0))) or 1.0
    if len(centers) > 1:
        spacing = float(np.median(np.linalg.norm(np.diff(centers, axis=0), axis=1)))
    else:
        spacing = extent
    frustum = float(np.clip(0.6 * spacing, 0.01 * extent, 0.08 * extent))
    return frustum, 0.001 * extent


class FrustumOcclusion:
    """Which frusta a camera position is standing inside.

    A camera inside a frustum has that frustum's image plane right in front of
    it, filling the view with a thumbnail and hiding everything behind. That
    is exactly the situation after jumping to a key frame, and usually to its
    neighbours' frusta as well.
    """

    def __init__(self, frames: list[KeyFrame]):
        self.apexes = np.array([f.c2w[:3, 3] for f in frames])
        self.rotations = np.array([f.c2w[:3, :3] for f in frames])
        self.tan_y = np.array([math.tan(0.5 * f.fov_y) for f in frames])
        self.tan_x = self.tan_y * np.array([f.aspect for f in frames])
        # viser draws a frustum of unit volume times `scale`, which puts the
        # image plane this far in front of the apex per unit of scale.
        self.depth_per_scale = 1.0 / np.cbrt(self.tan_x * self.tan_y / 3.0)

    def contains(self, position: np.ndarray, scale: float) -> np.ndarray:
        """Boolean mask over the frusta, with some margin around each."""
        depth = scale * self.depth_per_scale
        # Camera position in each frustum's own frame (x right, y down, z forward).
        local = np.einsum("nji,nj->ni", self.rotations, position - self.apexes)
        # Start the test volume half a depth behind the apex: from just behind
        # a frustum, its image plane still covers most of the view.
        z = local[:, 2] + 0.5 * depth
        return (
            (z > 0.0) & (z < 1.6 * depth)
            & (np.abs(local[:, 0]) < 1.1 * z * self.tan_x)
            & (np.abs(local[:, 1]) < 1.1 * z * self.tan_y)
        )


def focus_distance(frame: KeyFrame, points: np.ndarray) -> float:
    """Typical depth of the scene in front of a key frame: the orbit pivot."""
    w2c = np.linalg.inv(frame.c2w)
    depth = points @ w2c[2, :3] + w2c[2, 3]
    depth = depth[depth > 0.0]
    return float(np.median(depth)) if depth.size else 1.0


def main() -> int:
    args = parse_args()
    project = args.project.resolve()
    if not project.is_dir():
        raise FileNotFoundError(f"Project directory does not exist: {project}")

    undistorted = project / "sfm" / "undistorted"
    sparse_dir = undistorted / "sparse" / "0"
    has_sfm = (sparse_dir / "images.bin").is_file() and (undistorted / "images").is_dir()

    points = colors = None
    if has_sfm:
        print(f"[viewer] sfm        : {sparse_dir}")
        frames, points, colors = load_sfm(sparse_dir, undistorted / "images")
        has_sfm = bool(frames)
    if not has_sfm:
        images_dir = project / "images"
        frames = [KeyFrame(path=p) for p in list_images(images_dir)] if images_dir.is_dir() else []

    checkpoint = latest_checkpoint(project / "render") if has_sfm else None

    dense_ply = project / "dense" / "points.ply"
    dense_points = dense_colors = None
    if has_sfm and dense_ply.is_file():
        dense_points, dense_colors = load_ply(dense_ply)

    if not frames:
        print(f"Error: nothing to show in {project}.\n"
              "Run the keyframe stage (or pass --images to 'all') first.", file=sys.stderr)
        return 1

    print(f"[viewer] key frames : {len(frames)}" + ("" if has_sfm else "  (no SfM poses yet: gallery only)"))
    if points is not None:
        print(f"[viewer] points     : {len(points)}")
    if dense_points is not None:
        print(f"[viewer] dense      : {len(dense_points)}")

    field = None
    if checkpoint is not None:
        print(f"[viewer] checkpoint : {checkpoint}")
        field = FieldRenderer(checkpoint, undistorted)

    import viser
    import viser.transforms as vtf

    server = viser.ViserServer(host=args.host, port=args.port, verbose=False)
    server.gui.configure_theme(control_width="large")
    server.gui.main_panel.dock_right()

    # --- scene -----------------------------------------------------------
    frusta = []
    clouds = {}
    if has_sfm:
        server.scene.set_up_direction(tuple(scene_up(frames)))
        frustum_scale, point_size = scene_sizes(frames)

        clouds["Sparse"] = server.scene.add_point_cloud(
            "/points/sparse", points=points, colors=colors, point_size=point_size, point_shape="circle",
        )
        if dense_points is not None and len(dense_points):
            # The densified cloud is what there is to look at once it exists.
            clouds["Sparse"].visible = False
            clouds["Dense"] = server.scene.add_point_cloud(
                "/points/dense", points=dense_points, colors=dense_colors,
                point_size=point_size, point_shape="circle",
            )

        with ThreadPoolExecutor(max_workers=8) as pool:
            thumbnails = list(pool.map(lambda f: read_rgb(f.path, THUMBNAIL_WIDTH), frames))
        for index, (frame, thumbnail) in enumerate(zip(frames, thumbnails)):
            frusta.append(server.scene.add_camera_frustum(
                f"/keyframes/{index:05d}",
                fov=frame.fov_y,
                aspect=frame.aspect,
                scale=frustum_scale,
                color=FRUSTUM_COLOR,
                image=thumbnail,
                format="jpeg",
                wxyz=vtf.SO3.from_matrix(frame.c2w[:3, :3]).wxyz,
                position=frame.c2w[:3, 3],
            ))

    # --- controls --------------------------------------------------------
    state = {"selected": 0, "render_version": 0}

    with server.gui.add_folder("Key frames"):
        show_frames = server.gui.add_checkbox("Show", True, visible=has_sfm)
        frame_slider = server.gui.add_slider(
            "Frame", min=0, max=max(len(frames) - 1, 1), step=1, initial_value=0, disabled=len(frames) < 2,
        )
        frame_name = server.gui.add_markdown(f"`{frames[0].path.name}`")
        preview = server.gui.add_image(read_rgb(frames[0].path, PREVIEW_WIDTH), format="jpeg")
        goto_button = server.gui.add_button("View from this key frame", visible=has_sfm)
        frustum_slider = None
        if has_sfm:
            frustum_slider = server.gui.add_slider(
                "Frustum size", min=frustum_scale * 0.1, max=frustum_scale * 5.0,
                step=frustum_scale * 0.05, initial_value=frustum_scale,
            )
        else:
            server.gui.add_markdown("No SfM result yet. Run the `sfm` stage to see poses and the point cloud.")

    show_points = point_slider = cloud_source = None
    if clouds:
        with server.gui.add_folder("Point cloud"):
            show_points = server.gui.add_checkbox("Show", True)
            counts = {"Sparse": len(points), "Dense": len(dense_points) if dense_points is not None else 0}
            sources = [f"{name} ({counts[name]:,} points)" for name in clouds]
            cloud_source = server.gui.add_dropdown(
                "Source", sources, initial_value=sources[-1], disabled=len(sources) < 2,
            )
            point_slider = server.gui.add_slider(
                "Point size", min=point_size * 0.1, max=point_size * 10.0,
                step=point_size * 0.05, initial_value=point_size,
            )

    show_render = render_width = None
    with server.gui.add_folder("Rendering"):
        if field is not None:
            show_render = server.gui.add_checkbox("Show", True)
            render_width = server.gui.add_slider("Width (px)", min=320, max=1920, step=64, initial_value=1024)
            server.gui.add_markdown(f"`{checkpoint.parent.name}` · step {field.step}")
        elif has_sfm:
            server.gui.add_markdown("No checkpoint yet. Run the `render` stage to see the trained field.")
        else:
            server.gui.add_markdown("Needs the `sfm` and `render` stages.")

    def select(index: int) -> None:
        previous, state["selected"] = state["selected"], index
        frame_name.content = f"`{frames[index].path.name}`"
        preview.image = read_rgb(frames[index].path, PREVIEW_WIDTH)
        if frusta:
            frusta[previous].color = FRUSTUM_COLOR
            frusta[index].color = SELECTED_COLOR

    def view_from(client, index: int) -> None:
        # Position, then a look-at point at scene depth, then the frame's own
        # up: the exact key frame pose, with the orbit pivot on the scene.
        frame = frames[index]
        position, rotation = frame.c2w[:3, 3], frame.c2w[:3, :3]
        with client.atomic():
            client.camera.position = position
            client.camera.look_at = position + rotation[:, 2] * focus_distance(frame, points)
            client.camera.up_direction = -rotation[:, 1]
            client.camera.fov = frame.fov_y

    @frame_slider.on_update
    def _(_event) -> None:
        select(int(frame_slider.value))

    @goto_button.on_click
    def _(event) -> None:
        if event.client is not None:
            view_from(event.client, state["selected"])

    for index, frustum in enumerate(frusta):
        @frustum.on_click
        def _(event, index=index) -> None:
            frame_slider.value = index  # fires select() through on_update
            if event.client is not None:
                view_from(event.client, index)

    if has_sfm:
        frusta[0].color = SELECTED_COLOR

        @frustum_slider.on_update
        def _(_event) -> None:
            for frustum in frusta:
                frustum.scale = frustum_slider.value

        def update_clouds(_event=None) -> None:
            for source, cloud in zip(sources, clouds.values()):
                cloud.visible = show_points.value and cloud_source.value == source
                cloud.point_size = point_slider.value

        show_points.on_update(update_clouds)
        cloud_source.on_update(update_clouds)
        point_slider.on_update(update_clouds)

        # Start every browser tab on the first key frame, so the first thing
        # on screen is a view the reconstruction actually covers.
        first = frames[0]
        server.initial_camera.position = first.c2w[:3, 3]
        server.initial_camera.look_at = first.c2w[:3, 3] + first.c2w[:3, 2] * focus_distance(first, points)
        server.initial_camera.up = -first.c2w[:3, 1]
        server.initial_camera.fov = first.fov_y

    if field is not None:
        @show_render.on_update
        def _(_event) -> None:
            state["render_version"] += 1

        @render_width.on_update
        def _(_event) -> None:
            state["render_version"] += 1

    url = f"http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{server.get_port()}"
    print(f"\n[viewer] {url}   (Ctrl-C to stop)\n", flush=True)
    if not args.no_browser and (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        webbrowser.open(url)

    # --- main loop -------------------------------------------------------
    # Rendering stays on this thread: one CUDA context, one render at a time.
    # A tab is redrawn only when its camera or a render setting changed.
    occlusion = FrustumOcclusion(frames) if has_sfm else None
    frustum_visible = [True] * len(frusta)
    drawn: dict[int, tuple] = {}
    try:
        while True:
            clients = server.get_clients()
            for client_id in [c for c in drawn if c not in clients]:
                del drawn[client_id]

            cameras = {}
            for client_id, client in clients.items():
                try:
                    cameras[client_id] = (
                        float(client.camera.aspect), float(client.camera.fov),
                        np.asarray(client.camera.position, dtype=np.float64),
                        np.asarray(client.camera.wxyz, dtype=np.float64),
                    )
                except Exception:
                    pass  # the tab has not reported its camera yet

            # Hide the frusta a camera is standing inside; they come back as
            # soon as the camera moves out.
            if frusta:
                inside = np.zeros(len(frusta), dtype=bool)
                for _, _, position, _ in cameras.values():
                    inside |= occlusion.contains(position, frustum_slider.value)
                for index, frustum in enumerate(frusta):
                    visible = bool(show_frames.value and not inside[index])
                    if frustum_visible[index] != visible:
                        frustum_visible[index] = frustum.visible = visible

            for client_id, (aspect, fov, position, wxyz) in cameras.items() if field is not None else ():
                client = clients[client_id]
                key = (state["render_version"], aspect, fov, tuple(np.round(position, 5)), tuple(np.round(wxyz, 6)))
                if not math.isfinite(aspect) or aspect <= 0.0 or drawn.get(client_id) == key:
                    continue
                drawn[client_id] = key

                if not show_render.value:
                    client.scene.set_background_image(None)
                    continue

                # The tracer derives the principal point from even dimensions.
                width = int(render_width.value) // 2 * 2
                height = max(int(round(width / aspect)) // 2 * 2, 2)
                c2w = np.eye(4)
                c2w[:3, :3] = vtf.SO3(wxyz).as_matrix()
                c2w[:3, 3] = position
                client.scene.set_background_image(
                    field.render(c2w, fov, width, height), format="jpeg", jpeg_quality=85,
                )
            time.sleep(1.0 / 60.0)
    except KeyboardInterrupt:
        print("\n[viewer] stopped")
    finally:
        server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
