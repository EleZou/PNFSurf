"""Apply one confirmed TSDF and smoothing recipe to the selected depth cache."""

import argparse
import ast
from tempfile import TemporaryDirectory
from pathlib import Path

from scripts.common import ROOT, digest, read, require


def scan_cleanup():
    import numpy as np
    import open3d as o3d

    script = ROOT / "vendor/dtu/extract_general.py"
    if digest(script) != read(ROOT / "configs/assets.json")["dtu_postprocess_sha256"]:
        raise ValueError("DTU cleanup source differs from the pinned AmbiSuR version.")
    nodes = ast.parse(script.read_text()).body
    body, = [node for node in nodes if isinstance(node, ast.FunctionDef) and node.name == "post_process_mesh"]
    scope = {"o3d": o3d, "np": np}
    exec(compile(ast.Module(body=[body], type_ignores=[]), str(script), "exec"), scope)
    return scope["post_process_mesh"]


def fuse(profile, cache, output, work):
    import cv2
    import numpy as np
    import open3d as o3d

    meta = read(cache / "complete.json")
    iteration = meta.get("iteration", meta.get("identity", {}).get("iteration"))
    if iteration != profile["checkpoint"]:
        raise ValueError(f"Depth cache checkpoint {iteration} differs from confirmed {profile['checkpoint']}.")
    dtu = profile["dataset"] == "dtu"
    views = meta["views"]
    if len(views) not in ((49, 64) if dtu else (100,)):
        raise ValueError("Incomplete source depth cache.")
    if len({entry["name"] for entry in views}) != len(views):
        raise ValueError("Depth cache repeats a camera.")
    settings = profile["reconstruction"]
    voxel, truncation, maximum = (settings[k] for k in ("voxel_size", "sdf_trunc", "max_depth"))
    pipeline = settings["depth_pipeline"]
    if pipeline not in ("float32", "legacy_uint16"):
        raise ValueError(f"Unknown confirmed depth format: {pipeline}")
    legacy = pipeline == "legacy_uint16"
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel, sdf_trunc=truncation,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )

    for entry in views:
        name = entry["file"]
        if Path(name).name != name:
            raise ValueError("Expected a flat depth cache.")
        path = require(cache / name)
        if entry.get("sha256") and entry["sha256"] != digest(path):
            raise ValueError(f"Changed depth view: {path}")
        with np.load(path, allow_pickle=False) as frame:
            depth, mask, color = frame["depth"], frame["mask"], frame["color"]
            k, pose = frame["K"], frame["pose"]
        if depth.ndim != 2 or depth.shape != mask.shape or color.shape != (*depth.shape, 3):
            raise ValueError(f"Depth cache shape mismatch: {path}")
        if not np.isfinite(k).all() or not np.isfinite(pose).all():
            raise ValueError(f"Invalid camera in {path}")
        valid = mask.astype(bool) & np.isfinite(depth) & (depth > 0) & (depth <= maximum)
        depth = np.where(valid, depth, 0).astype(np.float32)
        depth_scale = 1.0
        if legacy:
            depth = (depth * 1000).astype(np.uint16)
            ok, encoded = cv2.imencode(".jpg", color[:, :, ::-1])
            if not ok:
                raise ValueError(f"Legacy color JPEG encoding failed: {path}")
            color = cv2.imdecode(encoded, cv2.IMREAD_COLOR)[:, :, ::-1]
            depth_scale = 1000.0
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.ascontiguousarray(color)),
            o3d.geometry.Image(np.ascontiguousarray(depth)),
            depth_scale=depth_scale, depth_trunc=maximum, convert_rgb_to_intensity=False,
        )
        height, width = depth.shape
        intrinsics = o3d.camera.PinholeCameraIntrinsic(width, height, k[0, 0], k[1, 1], k[0, 2], k[1, 2])
        volume.integrate(rgbd, intrinsics, pose)
    raw = volume.extract_triangle_mesh()
    del volume
    if not len(raw.triangles) or not np.isfinite(np.asarray(raw.vertices)).all():
        raise ValueError("TSDF produced invalid geometry.")
    output.mkdir(parents=True, exist_ok=True)
    if dtu:
        official = scan_cleanup()

        def cleanup(mesh):
            return official(mesh, settings["num_cluster"])
    else:
        def cleanup(mesh):
            mesh.remove_degenerate_triangles()
            mesh.remove_duplicated_triangles()
            mesh.remove_unreferenced_vertices()
            return mesh

    def save_mesh(path, mesh):
        if not o3d.io.write_triangle_mesh(str(path), mesh):
            raise IOError(f"Open3D failed to write {path}")

    mesh = cleanup(raw)
    mesh.compute_vertex_normals()
    count = settings["smooth_iterations"]
    with TemporaryDirectory(prefix="mesh-", dir=work) as directory:
        temporary = Path(directory) / "mesh.ply"
        if count:
            # Preserve the PLY round-trip before smoothing without keeping the intermediate mesh.
            save_mesh(temporary, mesh)
            base = o3d.io.read_triangle_mesh(str(temporary))
            smoothed = base.filter_smooth_taubin(number_of_iterations=count,
                                                lambda_filter=settings["taubin_lambda"],
                                                mu=settings["taubin_mu"])
            mesh = cleanup(smoothed)
            np.testing.assert_array_equal(np.asarray(base.triangles), np.asarray(mesh.triangles))
            if len(base.vertices) != len(mesh.vertices):
                raise ValueError("Smoothing changed the vertex count.")
            mesh.compute_vertex_normals()
        if not len(mesh.triangles) or not np.isfinite(np.asarray(mesh.vertices)).all():
            raise ValueError("Postprocessing produced invalid geometry.")
        save_mesh(temporary, mesh)
        temporary.replace(output / "mesh.ply")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Scene directory for mesh.ply.")
    args = parser.parse_args()
    job = read(args.job)
    fuse(job["profile"], args.cache, args.output, args.job.parent)


if __name__ == "__main__":
    main()
