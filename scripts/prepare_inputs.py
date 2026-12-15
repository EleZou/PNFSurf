"""Stage the fixed-camera inputs used by the two confirmed training recipes."""

import importlib.util
import os
import shutil
import stat
from pathlib import Path
from zipfile import ZipFile

from scripts.common import ROOT, digest, invoke, lock, read, require, signature, write


def import_file(path, name):
    definition = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(definition)
    definition.loader.exec_module(module)
    return module


def link(source, target):
    source = require(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink():
        if target.resolve(strict=True) != source.resolve(strict=True):
            raise ValueError(f"Conflicting staged link: {target}")
    elif target.exists():
        if digest(target) != digest(source):
            raise ValueError(f"Conflicting staged file: {target}")
    else:
        target.symlink_to(source.resolve(strict=True))


def copy_sparse(original, target, resolve):
    target.mkdir(parents=True, exist_ok=True)
    for basename in ("cameras", "images", "points3D"):
        source = require(resolve(original / f"{basename}.bin"))
        file = target / source.name
        if not file.exists():
            shutil.copyfile(source, file)
        elif digest(file) != digest(source):
            raise ValueError(f"Changed staged calibration: {file}")


def initialization_io():
    return import_file(ROOT / "branches/ambisur/scripts/initialization_io.py", "pnfsurf_colmap_io")


def derive_seed(mixed, target, synthetic):
    """Retain the calibrated DA3 suffix in the exact sampled order."""
    import numpy as np
    from plyfile import PlyData, PlyElement

    initial = read(mixed / "initialization.json")
    if int(initial["prior_points"]) != 50000:
        raise ValueError("Expected the confirmed 50,000 DA3 seed points.")
    target.mkdir(parents=True, exist_ok=True)
    for name in ("images", "estimated_depths", "estimated_confs", "split.json"):
        destination = target / name
        if not destination.exists():
            destination.symlink_to((mixed / name).resolve(strict=True))
    calibration = mixed / "calibration.json"
    if calibration.exists():
        link(calibration, target / calibration.name)
    if synthetic:
        io = initialization_io()
        cameras, images, _ = io.read_model(mixed)
        images = {
            key: image._replace(xys=np.zeros((0, 2), dtype=np.float64),
                                point3D_ids=np.zeros(0, dtype=np.int64))
            for key, image in images.items()
        }
        io.write_model(target / "sparse", cameras, images, [])
    else:
        copy_sparse(mixed / "sparse", target / "sparse", lambda p: p)
    cloud = PlyData.read(str(mixed / "seed.ply"))["vertex"].data
    points = cloud[int(initial["base_points"]):].copy()
    if len(points) != 50000 or not all(np.isfinite(points[k]).all() for k in ("x", "y", "z")):
        raise ValueError("Invalid DA3 seed suffix.")
    seed = target / "seed.ply"
    temporary = seed.with_suffix(".partial.ply")
    PlyData([PlyElement.describe(points, "vertex")], text=False).write(str(temporary))
    temporary.replace(seed)
    initial.update(base_points=0, seed_points=50000, initialization_variant="DA3-only",
                   full_concatenation=False, seed_sha256=digest(seed),
                   source_merged_seed_sha256=digest(mixed / "seed.ply"))
    write(target / "initialization.json", initial)


def extract_synthetic_scene(archive, scene, output):
    """Read the fixed release and extract its camera manifests and referenced RGBA."""
    import json
    from pathlib import PurePosixPath

    with ZipFile(archive) as data:
        prefix = f"nerf_synthetic/{scene}/"
        if prefix + "transforms_train.json" not in data.namelist():
            prefix = f"{scene}/"
        for split, count in (("train", 100), ("val", 100), ("test", 200)):
            manifest = f"transforms_{split}.json"
            content = data.read(prefix + manifest)
            frames = json.loads(content)["frames"]
            if len(frames) != count:
                raise ValueError(f"{scene}/{split}: expected {count} calibrated frames.")
            output.mkdir(parents=True, exist_ok=True)
            (output / manifest).write_bytes(content)
            for frame in frames:
                name = PurePosixPath(frame["file_path"])
                if name.is_absolute() or ".." in name.parts or len(name.parts) != 2 or name.parts[0] != split:
                    raise ValueError(f"Invalid archive frame path: {name}")
                name = name.with_suffix(".png") if not name.suffix else name
                info = data.getinfo(prefix + name.as_posix())
                if info.is_dir() or stat.S_ISLNK(info.external_attr >> 16):
                    raise ValueError(f"Expected an RGBA file: {name}")
                target = output / name
                target.parent.mkdir(exist_ok=True)
                temporary = target.with_suffix(".partial")
                with data.open(info) as source, temporary.open("wb") as dest:
                    shutil.copyfileobj(source, dest)
                temporary.replace(target)


def raw_inputs(args, profile, workspace, env, da3_env, asset_identity):
    dataset, scene = profile["dataset"], profile["scene"]
    da3_only = profile["default_initialization"]["DA3_only"]
    inputs = workspace / "inputs"
    identity = signature(asset_identity)
    folder = inputs / dataset / scene / identity[:16]
    private_env = dict(env, PNFSURF_PREP_WORK=str(folder),
                       PNFSURF_BRANCH_SOURCE=str(ROOT / "branches/pgsr"),
                       PNFSURF_DA3_MODEL=str(args.da3_model),
                       PNFSURF_DA3_PYTHON=str(args.da3_python),
                       PNFSURF_COLMAP=args.colmap, PNFSURF_RAW_IDENTITY=identity)
    private_da3 = dict(da3_env, **{key: value for key, value in private_env.items() if key.startswith("PNFSURF_") and not key.startswith("PNFSURF_RUN_")})
    with lock(folder / ".prepare.lock"):
        folder.mkdir(parents=True, exist_ok=True)
        if dataset == "dtu":
            private_env.update(PNFSURF_DTU_DATA=str(args.dtu_data), PNFSURF_DTU_EVAL=str(args.dtu_eval))
            private_da3.update(PNFSURF_DTU_DATA=str(args.dtu_data), PNFSURF_DTU_EVAL=str(args.dtu_eval))
            # The DTU adapter starts the DA3 interpreter with its separate site-packages.
            private_env["PNFSURF_DA3_PATH"] = private_da3["PYTHONPATH"]
            invoke([args.train_python, ROOT / "vendor/dtu_prepare/prepare_dtu.py", "--scans", scene[4:]],
                   folder / "prepare_dtu.log", private_env, identity)
            original = folder / "data/prepared" / scene
            if not da3_only:
                return original, None
            result = folder / "da3_only"
            if not (result / "initialization.json").exists():
                invoke([args.train_python, "-m", "scripts.prepare_inputs", "dtu", original, result],
                       folder / "derive_seed.log", private_env, identity)
            return result, None

        prep = ROOT / "vendor/synthetic_prepare"
        result = folder / "da3_only"
        masks = folder / "prepared" / scene / "train_only" / "masks"
        if not (result / "initialization.json").exists():
            raw = folder / "raw" / scene
            if not (folder / "raw_ready.json").exists():
                extract_synthetic_scene(args.synthetic_zip, scene, raw)
                write(folder / "raw_ready.json", {"archive_sha256": asset_identity["image_archive_sha256"]})
            if not (folder / "manifests" / f"{scene}.json").exists():
                invoke([args.train_python, prep / "prepare_dataset.py", "--raw-root", raw.parent, "--scene", scene],
                       folder / "prepare_dataset.log", private_env, identity)
            if not (folder / "state" / "sfm" / scene / "ready.json").exists():
                invoke([args.train_python, prep / "prepare_sfm.py", "--scenes", scene],
                       folder / "prepare_sfm.log", private_env, identity)
            mixed = folder / "mixed"
            invoke([args.da3_python, prep / "initialize_da3_24gb.py",
                    "--source", folder / "prepared" / scene / "model_input",
                    "--output", mixed, "--split", "input", "--max-points", "50000",
                    "--chunk-size", "64", "--seed", "42", "--model-path", args.da3_model, "--resume"],
                   folder / "prepare_da3.log", private_da3, identity)
            invoke([args.train_python, "-m", "scripts.prepare_inputs", "nerf_synthetic", mixed, result],
                   folder / "derive_seed.log", private_env, identity)
        return result, masks


def stage(original, masks, target, profile, resolve):
    """Copy only writable COLMAP files. Verify the image and prior view sets."""
    split_path = require(resolve(original / "split.json"))
    split = read(split_path)
    train, test = split["train"], split["test"]
    if len(set(train + test)) != len(train) + len(test):
        raise ValueError("Overlapping or repeated camera names.")
    if profile["dataset"] == "dtu" and (len(train) not in (49, 64) or test):
        raise ValueError("DTU expects all 49 or 64 calibrated views to be training views.")
    if profile["dataset"] == "nerf_synthetic" and (len(train), len(test)) != (100, 200):
        raise ValueError("NeRF-Synthetic expects 100 training and 200 test views.")
    if any(Path(name).name != name or name in (".", "..") for name in train + test):
        raise ValueError("Expected flat prepared image names.")
    init_path = require(resolve(original / "initialization.json"))
    init = read(init_path)
    use_da3_only = profile["default_initialization"]["DA3_only"]
    base_points = init.get("base_points")
    if (base_points is None or bool(base_points == 0) != use_da3_only or init.get("prior_points") != 50000):
        raise ValueError("The initialized point cloud does not match this scene's confirmed recipe.")
    if not 0 < init["prior_depth_scale"] < float("inf"):
        raise ValueError("Invalid current prior depth scale.")
    seed = require(resolve(original / "seed.ply"))
    if init.get("seed_sha256") and digest(seed) != init["seed_sha256"]:
        raise ValueError("Prepared seed checksum mismatch.")
    target.mkdir(parents=True, exist_ok=True)
    sources = {"split.json": split_path, "initialization.json": init_path, "seed.ply": seed}
    for name in train + test:
        filename = name + ".png"
        sources[f"images/{filename}"] = resolve(original / "images" / filename)
        if name in train:
            sources[f"estimated_depths/{filename}.npy"] = resolve(original / "estimated_depths" / (filename + ".npy"))
            sources[f"estimated_confs/{filename}.npy"] = resolve(original / "estimated_confs" / (filename + ".npy"))
            if masks:
                sources[f"alpha_masks/{filename}"] = resolve(masks / filename)
    sparse = resolve(original / "sparse")
    copy_sparse(sparse, target / "sparse", resolve)
    for name, path in sources.items():
        link(path, target / name)
    files = {k:digest(v) for k,v in sources.items()}
    files.update({f"sparse/{p.name}":digest(p) for p in (target/"sparse").glob("*.bin")})
    identity = {"files_sha256": files, "train_views": len(train), "test_views": len(test),
                "da3_only": use_da3_only}
    record = target / "prepared.json"
    if record.exists() and read(record) != identity:
        raise ValueError(f"Prepared input contents changed: {target}")
    write(record, identity)
    return identity


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Derive the confirmed DA3-only seed.")
    parser.add_argument("dataset", choices=("dtu", "nerf_synthetic"))
    parser.add_argument("mixed", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    derive_seed(args.mixed, args.output, synthetic=args.dataset == "nerf_synthetic")
