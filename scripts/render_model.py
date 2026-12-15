"""Render the confirmed checkpoint for TSDF and the 30k model for image metrics."""

import argparse
import sys
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from scripts.common import ROOT, digest, read, require, write


def u8(image):
    import numpy as np

    values = image.detach().permute(1, 2, 0).cpu().numpy()
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite render.")
    return (np.clip(values, 0.0, 1.0) * 255).astype(np.uint8)


def ply_for_step(model, loader, step, expected_backbone, force_checkpoint=False):
    import torch
    from gaussian_ply_io import write_gaussian_ply
    from scene import GaussianModel

    location = Path(f"point_cloud/iteration_{step}/point_cloud.ply")
    destination = loader / location
    if destination.is_file():
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    native = model / location
    if native.is_file() and not force_checkpoint:
        destination.symlink_to(native)
        return destination
    checkpoint = require(model / f"chkpnt{step}.pth")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if isinstance(payload, dict):
        gaussians, iteration = payload["gaussians"], payload["iteration"]
        if payload.get("backbone", expected_backbone) != expected_backbone:
            raise ValueError(f"Incorrect checkpoint backbone: {checkpoint}")
    else:
        gaussians, iteration = payload
    if iteration != step:
        raise ValueError(f"Incorrect checkpoint iteration: {checkpoint}")
    cloud = GaussianModel.__new__(GaussianModel)
    for name, i in (("_xyz", 1), ("_features_dc", 3), ("_features_rest", 4),
                    ("_scaling", 5), ("_rotation", 6), ("_opacity", 7)):
        value = gaussians[i]
        if not torch.isfinite(value).all():
            raise ValueError(f"Nonfinite checkpoint attribute: {name}")
        setattr(cloud, name, value)
    write_gaussian_ply(cloud, destination)
    return destination


def open_scene(job, step, loader, force_checkpoint=False):
    import torch
    from scene import GaussianModel, Scene

    model = Path(job["model"])
    data = Path(job["prepared"])
    recipe = job["recipe"]
    init = read(data / "initialization.json")
    settings = dict(recipe["model"], data_device="cpu", source_path=str(data),
                    model_path=str(loader), ambi_prior_ply=str(data / "seed.ply"),
                    ambi_prior_scale=init["prior_depth_scale"])
    ply = ply_for_step(model, loader, step, settings.get("backbone", "pgsr"), force_checkpoint)
    gaussians = GaussianModel(settings["sh_degree"])
    scene = Scene(Namespace(**settings), gaussians, load_iteration=step, shuffle=False)
    split = read(data / "split.json")
    for getter, names in ((scene.getTrainCameras, split["train"]), (scene.getTestCameras, split["test"])):
        views = getter()
        if len(views) != len(names) or {view.image_name for view in views} != set(names):
            raise ValueError("Renderer camera set differs from the prepared split.")
    value = float(settings["white_background"])
    bg = torch.full((3,), value, device="cuda")
    pipe = SimpleNamespace(convert_SHs_python=False, compute_cov3D_python=False,
                           compute_view2gaussian_python=False, depth_ratio=1.0, debug=False)
    return scene, gaussians, pipe, bg, digest(ply)


def render_depth(job, output):
    import numpy as np
    import torch
    from PIL import Image
    from gaussian_renderer import render

    step = job["profile"]["checkpoint"]
    model = Path(job["model"])
    native_ply = model / f"point_cloud/iteration_{step}/point_cloud.ply"
    from_checkpoint = job["geometry_from_checkpoint"] or not native_ply.is_file()
    scene, cloud, pipe, bg, model_digest = open_scene(job, step, output / "loader_model",
                                                      from_checkpoint)
    entries = []
    masks = Path(job["prepared"]) / "alpha_masks"
    with torch.inference_mode():
        for i, view in enumerate(scene.getTrainCameras()):
            package = render(view, cloud, pipe, bg, return_depth_normal=False)
            depth = package["plane_depth"].squeeze().cpu().numpy().astype(np.float32)
            if job["profile"]["dataset"] == "nerf_synthetic":
                path = require(masks / (view.image_name + ".png"))
                with Image.open(path) as alpha:
                    mask = np.array(alpha.resize(depth.shape[::-1], Image.Resampling.NEAREST)) >= 128
            else:
                mask = (view.mask.squeeze().cpu().numpy() >= .5 if view.mask is not None
                        else np.ones(depth.shape, dtype=bool))
            pose = np.eye(4)
            pose[:3, :3], pose[:3, 3] = view.R.T, view.T
            k = np.array([[view.Fx, 0, view.Cx], [0, view.Fy, view.Cy], [0, 0, 1.]])
            name = f"{i:03d}.npz"
            temporary = output / f".{name}"
            np.savez(temporary, depth=depth, color=u8(package["render"]), mask=mask, K=k, pose=pose)
            temporary.replace(output / name)
            entries.append({"file": name, "name": view.image_name, "shape": list(depth.shape),
                            "sha256": digest(output / name)})
            if (i + 1) % 10 == 0:
                print("Depth views", i + 1, len(scene.getTrainCameras()), flush=True)
    checkpoint_digest = digest(model / f"chkpnt{step}.pth") if from_checkpoint else None
    write(output / "complete.json", {"dataset": job["profile"]["dataset"], "scene": job["profile"]["scene"],
          "method": job["profile"]["method"], "backbone": job["profile"]["backbone"],
          "iteration": step, "views": entries,
          "checkpoint_sha256": checkpoint_digest,
          "point_cloud_sha256": model_digest, "inputs": job["render_identity"]})


def exposure_weights(job):
    import torch

    if not job["recipe"]["training"].get("exposure_compensation"):
        return None
    model = Path(job["model"])
    weights = require(model / "app_model/iteration_30000/app.pth")
    result = torch.load(weights, map_location="cpu", weights_only=False)["appear_ab"]
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite exposure weights.")
    return result.cuda()


def render_psnr(job, work):
    import numpy as np
    import torch
    from PIL import Image
    from gaussian_renderer import render

    scene, cloud, pipe, bg, _ = open_scene(job, 30000, work)
    dtu = job["profile"]["dataset"] == "dtu"
    views = scene.getTrainCameras() if dtu else scene.getTestCameras()
    scores = []
    if dtu:
        weights = exposure_weights(job)
        raw_images = Path(job["dtu_reference"]) / "images"
        by_stem = {p.stem: p for p in raw_images.iterdir() if p.is_file()}

    def rgb_tensor(value):
        return torch.from_numpy(value.copy()).permute(2, 0, 1).float().cuda() / 255.

    def psnr(pred, gt):
        return float(20 * torch.log10(1.0 / torch.mean((pred - gt)**2).clamp_min(1e-12).sqrt()))

    with torch.inference_mode():
        for i, view in enumerate(views):
            native = render(view, cloud, pipe, bg, return_plane=False, return_depth_normal=False)["render"][:3]
            if dtu:
                with Image.open(by_stem[view.image_name]) as original:
                    size = (round(original.width / 2), round(original.height / 2))
                    if size != (view.image_width, view.image_height):
                        raise ValueError("Raw DTU and rendered frames differ in size.")
                    if len(original.getbands()) != 4:
                        raise ValueError(f"Expected the registered DTU RGBA image: {view.image_name}")
                    reference = np.stack([np.asarray(c.resize(size)) for c in original.split()[:3]], axis=-1)
                if weights is not None:
                    a, b = weights[view.uid]
                    native = torch.exp(a) * native + b
                scores.append(psnr(rgb_tensor(u8(native)), rgb_tensor(reference)))
            else:
                pred = native.clamp(0, 1)
                gt = view.get_image()[0].cuda().clamp(0, 1)
                scores.append(float(-10 * torch.log10(torch.mean((pred - gt)**2).clamp_min(1e-12))))
            if (i + 1) % 20 == 0:
                print("RGB views", i + 1, len(views), flush=True)
    if dtu:
        return float(torch.tensor(scores, dtype=torch.float32).mean())
    return sum(scores) / len(scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("depth", "psnr"))
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    job = read(args.job)
    branch = ROOT / "branches" / job["profile"]["backbone"]
    sys.path.insert(0, str(branch))
    import torch
    from utils.general_utils import safe_state

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required to render a PNFSurf model.")
    safe_state(True)
    sys.stdout = sys.__stdout__
    if args.stage == "depth":
        args.output.mkdir(parents=True, exist_ok=True)
        render_depth(job, args.output)
    else:
        with TemporaryDirectory(prefix="psnr-", dir=args.job.parent) as scratch:
            score = render_psnr(job, Path(scratch))
        write(args.output, {"PSNR_dB": score})


if __name__ == "__main__":
    main()
