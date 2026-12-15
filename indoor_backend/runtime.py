#!/usr/bin/env python3
"""Small process adapters for the original indoor training/rendering runtime."""

import argparse
import ast
import importlib
import json
import pickle
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def config_namespace(path):
    parsed = ast.parse(path.read_text(), mode="eval").body
    if (not isinstance(parsed, ast.Call) or not isinstance(parsed.func, ast.Name)
            or parsed.func.id != "Namespace" or parsed.args
            or any(item.arg is None for item in parsed.keywords)):
        raise ValueError("Expected a saved training Namespace.")
    return {item.arg: ast.literal_eval(item.value) for item in parsed.keywords}


def colmap_cameras(source):
    from scripts.initialization_io import colmap, sparse_directory

    sparse, ext = sparse_directory(source)
    if ext == "bin":
        return (colmap.read_intrinsics_binary(str(sparse / "cameras.bin")),
                colmap.read_extrinsics_binary(str(sparse / "images.bin")))
    return (colmap.read_intrinsics_text(str(sparse / "cameras.txt")),
            colmap.read_extrinsics_text(str(sparse / "images.txt")))


def exposure(source, output):
    import numpy as np
    from PIL import Image
    from scripts.auto_exposure import analyze_scene

    cameras, images = colmap_cameras(source)
    for image in images.values():
        camera = cameras[image.camera_id]
        if camera.model not in ("PINHOLE", "SIMPLE_PINHOLE", "SIMPLE_RADIAL"):
            raise ValueError(f"Unsupported indoor camera: {camera.model}")
        with Image.open(source / "images" / image.name) as rgb:
            if rgb.size != (camera.width, camera.height):
                raise ValueError(f"Image dimensions differ from COLMAP: {image.name}")
        if not np.isfinite(image.qvec).all() or not np.isfinite(image.tvec).all():
            raise ValueError("Nonfinite indoor camera poses.")
    analyze_scene(source, "input", output)


def checkpoint_iteration(path, backbone):
    import torch

    payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict) or not {"gaussians", "app_model", "iteration"} <= set(payload):
        raise ValueError("Unsupported PNFSurf checkpoint.")
    iteration = int(payload["iteration"])
    if payload.get("backbone") != backbone or not 1 <= iteration <= 30000:
        raise ValueError("Checkpoint backbone or iteration differs.")
    state = payload["gaussians"]
    if not isinstance(state, (tuple, list)) or len(state) not in (16, 17):
        raise ValueError("Unsupported Gaussian checkpoint layout.")
    if not torch.is_tensor(state[1]) or state[1].ndim != 2 or state[1].shape[1] != 3 or not len(state[1]):
        raise ValueError("Invalid Gaussian positions.")
    count = len(state[1])
    for index, tail in ((3, (1, 3)), (4, (15, 3)), (5, (3,)), (6, (4,)), (7, (1,))):
        if not torch.is_tensor(state[index]) or tuple(state[index].shape) != (count,) + tail:
            raise ValueError("Invalid Gaussian attributes.")
    if (not isinstance(state[14], dict) or not isinstance(payload["app_model"], dict)
            or not {"state_dict", "optimizer"} <= set(payload["app_model"])):
        raise ValueError("Missing checkpoint optimizer state.")
    if any(torch.is_tensor(value) and value.is_floating_point() and not torch.isfinite(value).all()
           for value in state):
        raise ValueError("Nonfinite Gaussian parameters.")
    return iteration


def choose_checkpoint(model, backbone, output, require_final):
    from scripts.initialization_io import save

    pointcloud = model / "point_cloud/iteration_30000/point_cloud.ply"
    candidates = sorted((p for p in model.glob("chkpnt*.pth") if p.stem[6:].isdigit()),
                        key=lambda p: int(p.stem[6:]), reverse=True)
    for path in candidates:
        try:
            iteration = checkpoint_iteration(path, backbone)
            if iteration != int(path.stem[6:]):
                raise ValueError("Checkpoint filename and iteration differ.")
        except (EOFError, RuntimeError, ValueError, KeyError, pickle.UnpicklingError) as error:
            print(f"Skipping invalid checkpoint {path.name}: {error}", flush=True)
            continue
        if iteration == 30000 and not (pointcloud.is_file() and (model / "cfg_args").is_file()):
            continue
        if require_final and iteration != 30000:
            break
        save(output, dict(checkpoint=path.name, iteration=iteration))
        return
    raise ValueError("No matching checkpoint; recover its artifacts or choose a fresh output directory.")


def evaluation_setup(model, prepared, original, output):
    import numpy as np
    from scripts.initialization_io import save

    options = config_namespace(model / "cfg_args")
    if Path(options["source_path"]).resolve() != prepared or not options.get("eval", False):
        raise ValueError("Training did not use the supplied held-out scene.")
    split = json.loads((original / "split.json").read_text())
    if json.loads((prepared / "split.json").read_text()) != split:
        raise ValueError("The evaluation split differs from the training split.")
    _, source_images = colmap_cameras(prepared)
    _, original_images = colmap_cameras(original)
    reference = {image.name: image for image in original_images.values()}
    if {image.name for image in source_images.values()} != set(reference):
        raise ValueError("Prepared and reference registered views differ.")
    for image in source_images.values():
        np.testing.assert_allclose(image.qvec, reference[image.name].qvec, rtol=0, atol=1e-10)
        np.testing.assert_allclose(image.tvec, reference[image.name].tvec, rtol=0, atol=1e-10)
    eval_source = output / "scene"
    eval_model = output / "model"

    def link(src, dst):
        if not src.exists():
            raise FileNotFoundError(src)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink() and dst.resolve(strict=True) == src.resolve(strict=True):
            return
        dst.symlink_to(src.resolve(strict=True), target_is_directory=src.is_dir())

    for name in ("images", "sparse/cameras.bin", "sparse/images.bin", "sparse/points3D.bin"):
        link(prepared / name, eval_source / name)
    save(eval_source / "split.json", split)
    ply = "point_cloud/iteration_30000/point_cloud.ply"
    link(model / ply, eval_model / ply)
    options.update(source_path=str(eval_source), model_path=str(eval_model), eval=True, preload_img=False,
                   data_device="cpu", ambi_prior=False, ambi_prior_seed=False,
                   ambi_prior_full_seed=False, ambi_prior_ply="")
    (eval_model / "cfg_args").write_text("Namespace(" + ", ".join(f"{k}={v!r}" for k, v in options.items()) + ")")


def render():
    from scene.cameras import Camera

    original = Camera.__init__

    def without_training_priors(self, *args, **kwargs):
        kwargs.update(prior_depth_path="", prior_conf_path="")
        original(self, *args, **kwargs)

    Camera.__init__ = without_training_priors
    sys.argv[0] = str(ROOT / "render.py")
    runpy.run_path(sys.argv[0], run_name="__main__")


def render_mip360(model):
    from scene.cameras import Camera

    original = Camera.__init__

    def without_training_priors(self, *args, **kwargs):
        kwargs.update(prior_depth_path="", prior_conf_path="")
        original(self, *args, **kwargs)

    Camera.__init__ = without_training_priors
    reference = ROOT / "suite/reference_mip360/mesh_extract/extract_general.py"
    sys.argv = [str(reference), "-m", str(model), "--iteration", "30000", "--skip_train"]
    try:
        runpy.run_path(str(reference), run_name="__main__")
    finally:
        Camera.__init__ = original


def preflight(role, backbone):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("No accessible CUDA GPU. Use --plan or --check-data for CPU validation.")
    if role == "da3":
        from scripts.initialization import check_environment
        print(json.dumps(check_environment()), flush=True)
        return
    for module in ("numpy", "PIL", "open3d", "torchvision", "trimesh", "cv2", "scipy", "plyfile"):
        importlib.import_module(module)
    if role == "train":
        if torch.version.cuda != "11.8" or torch.__version__.split("+")[0] != "2.0.0":
            raise RuntimeError("Indoor training requires the pinned torch 2.0.0+cu118 runtime.")
        nvcc = shutil.which("nvcc")
        if not nvcc or "release 11.8" not in subprocess.check_output([nvcc, "--version"], text=True):
            raise RuntimeError("Missing CUDA Toolkit 11.8; set CUDA_HOME and rerun setup.")
        if not shutil.which("g++") or not shutil.which("ninja"):
            raise RuntimeError("g++ and ninja are required for the accelerated indoor backend.")
        for module in ("triton", "diff_plane_rasterization._C", "simple_knn._C"):
            importlib.import_module(module)
        if backbone == "ambisur":
            importlib.import_module("diff_plane_rasterization_pnfsurf_ambisur._C")
    print(json.dumps({"stage": role, "backbone": backbone, "torch": torch.__version__, "cuda": torch.version.cuda}), flush=True)


def main():
    method = sys.argv[1] if len(sys.argv) > 1 else None
    if method == "render":
        del sys.argv[1]
        return render()
    parser = argparse.ArgumentParser(description=__doc__)
    commands = ("exposure", "checkpoint", "evaluation-setup", "check")
    parser.add_argument("method", choices=commands)
    if method not in commands:
        return parser.parse_args()
    for name in {"exposure": ("source", "output"),
                 "checkpoint": ("model", "output"),
                 "evaluation-setup": ("model", "prepared", "original", "output"), "check": ()}[method]:
        parser.add_argument(name, type=lambda value: Path(value).resolve())
    if method == "checkpoint":
        parser.add_argument("--backbone", required=True, choices=("pgsr", "ambisur"))
        parser.add_argument("--require-final", action="store_true")
    if method == "check":
        parser.add_argument("--backbone", required=True, choices=("pgsr", "ambisur"))
        parser.add_argument("--role", required=True, choices=("train", "da3", "geometry"))
    args = parser.parse_args()
    if method == "exposure":
        exposure(args.source, args.output)
    elif method == "checkpoint":
        choose_checkpoint(args.model, args.backbone, args.output, args.require_final)
    elif method == "check":
        preflight(args.role, args.backbone)
    else:
        evaluation_setup(args.model, args.prepared, args.original, args.output)


if __name__ == "__main__":
    main()
