"""Portable registry and immutable PlanarGS inputs for the indoor protocol."""

import os
import struct
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from urllib.parse import quote
from zipfile import ZipFile

from scripts.common import ROOT, digest, lock, read, require
from scripts.download_assets import download, hf_urls

DATASETS = ("replica", "scannetpp", "mushroom")
REGISTRY = ROOT / "configs/indoor_scenes.json"
MANIFEST = ROOT / "configs/indoor_assets.json"
PROTOCOL = ROOT / "configs/indoor_protocol.json"
BACKEND = ROOT / "indoor_backend"


def profile_set(dataset, backbones, scenes):
    registry = read(REGISTRY)
    catalog = registry["datasets"][dataset]
    selected = [row for row in catalog if not scenes or row["name"] in scenes]
    if not selected or (scenes and set(scenes) != {row["name"] for row in selected}):
        raise ValueError(f"Unknown indoor scene for {dataset}.")
    profiles = []
    for backbone in backbones:
        ref = registry["recipes"][dataset][backbone]
        path = ROOT / ref["path"]
        if digest(path) != ref["sha256"]:
            raise ValueError(f"Modified confirmed indoor settings: {path.name}")
        recipe = read(path)
        if recipe["model"]["backbone"] != backbone or recipe["training"]["iterations"] != 30000:
            raise ValueError("Invalid indoor backbone settings.")
        for row in selected:
            profiles.append((dict(row, dataset=dataset, scene=row["name"], backbone=backbone,
                                  checkpoint=30000), recipe, path))
    return profiles


def registered_images(model):
    """Read just the binary COLMAP image records; do not allocate feature arrays."""
    model = Path(model)
    length = model.stat().st_size
    images = []
    with model.open("rb") as handle:
        def take(size):
            blob = handle.read(size)
            if len(blob) != size:
                raise ValueError(f"Truncated COLMAP image model: {model}")
            return blob

        count, = struct.unpack("<Q", take(8))
        if count > length // 73:
            raise ValueError(f"Invalid COLMAP image count: {model}")
        for _ in range(count):
            take(64)  # image ID, qw/qx/qy/qz, tx/ty/tz and camera ID
            filename = bytearray()
            while True:
                char = take(1)
                if char == b"\0":
                    break
                filename += char
                if len(filename) > 1024:
                    raise ValueError(f"Invalid COLMAP filename: {model}")
            name = filename.decode("utf-8")
            if Path(name).name != name or name.count(".") != 1:
                raise ValueError(f"Expected flat registered image filenames: {model}")
            images.append(name)
            observations, = struct.unpack("<Q", take(8))
            if observations > (length - handle.tell()) // 24:
                raise ValueError(f"Truncated COLMAP observations: {model}")
            handle.seek(observations * 24, os.SEEK_CUR)
        if handle.tell() != length or len(images) != len(set(images)):
            raise ValueError(f"Invalid or duplicate COLMAP image records: {model}")
    return sorted(images)


def split_scene(profile, files):
    names = registered_images(files["sparse/images.bin"])
    if any(f"images/{name}" not in files for name in names):
        raise ValueError("A registered indoor image is missing from the pinned dataset.")
    names = sorted(Path(name).stem for name in names)
    if len(names) != len(set(names)):
        raise ValueError("Indoor image stems must be unique.")
    split = {"train": [name for i, name in enumerate(names) if i % 8], "test": names[::8]}
    actual = (len(names), len(split["train"]), len(split["test"]))
    expected = (profile["views"], profile["train_views"], profile["test_views"])
    if actual != expected:
        raise ValueError(f"Indoor split mismatch for {profile['scene']}: {actual} != {expected}")
    return split


def cache_root(args):
    return args.data_dir / "datasets/planargs_indoor"


def resolve_inputs(args, entries, fetch=False, evaluation=True):
    """Match local inputs or fetch only the selected revision; verify once across both backbones."""
    manifest = read(MANIFEST)
    cache = cache_root(args)
    roots = {"PlanarGS_dataset": args.indoor_data, "align_info": args.indoor_gt}
    flags = {"PlanarGS_dataset": "indoor-data", "align_info": "indoor-gt"}
    profiles = {(p["dataset"], p["scene"]): p for p, _, _ in entries}
    pending = []
    for filename, info in manifest["files"].items():
        path = PurePosixPath(filename)
        prefix, dataset, scene, *parts = path.parts
        key = dataset, scene
        if key in profiles and (prefix != "align_info" or evaluation):
            pending.append((prefix, key, "/".join(parts), filename, info))

    def resolve(entry):
        prefix, key, relative, filename, info = entry
        override = roots[prefix]
        target = override.joinpath(*key, relative) if override is not None else cache / filename
        if not target.is_file():
            if not fetch or override is not None:
                raise ValueError(f"Missing {target}. Supply --{flags[prefix]} or populate the cache with --download-only.")
            remote = f"datasets/{manifest['repository']}/resolve/{manifest['revision']}/{quote(filename)}"
            download(target, info, hf_urls(args.hf_endpoint, remote), flags[prefix])
        elif target.stat().st_size != info["bytes"] or digest(target) != info["sha256"]:
            raise ValueError(f"Indoor input differs from the pinned PlanarGS revision: {target}")
        return prefix, key, relative, target.resolve(), info["sha256"]

    def resolve_all():
        # Limit simultaneous network downloads; local verification is sequential to avoid disk contention.
        if fetch and any(value is None for value in roots.values()):
            with ThreadPoolExecutor(max_workers=min(args.threads, 6)) as pool:
                return list(pool.map(resolve, pending))
        return [resolve(entry) for entry in pending]

    if fetch and (args.indoor_data is None or evaluation and args.indoor_gt is None):
        with lock(cache / ".download.lock"):
            resolved = resolve_all()
    else:
        resolved = resolve_all()
    packs = defaultdict(lambda: {"files": {}, "gt": {}, "input_sha256": {}, "gt_sha256": {}})
    for prefix, key, relative, target, checksum in resolved:
        pack = packs[key]
        assets, hashes = ("files", "input_sha256") if prefix == "PlanarGS_dataset" else ("gt", "gt_sha256")
        pack[assets][relative] = target
        pack[hashes][relative] = checksum
    for key, profile in profiles.items():
        pack = packs[key]
        for name in ("cameras.bin", "images.bin", "points3D.bin"):
            require(pack["files"][f"sparse/{name}"])
        pack["split"] = split_scene(profile, pack["files"])
        if evaluation:
            require(pack["gt"]["mesh.ply"])
            with ZipFile(pack["gt"]["align_params.npz"]) as alignment:
                if not {f"{key}.npy" for key in ("align_scale", "align_transform", "icp_transform")} <= set(alignment.namelist()):
                    raise ValueError("Incomplete indoor camera alignment.")
    return dict(packs)
