#!/usr/bin/env python3
"""Run PNFSurf on the bundled reconstruction benchmarks."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from contextlib import nullcontext, redirect_stdout
from pathlib import Path

from scripts.common import (BACKBONES, DATASETS, METHOD, ROOT, STEPS, digest, environment,
                            invoke, lock, profile_set, read, require, signature, write)
from scripts.download_assets import prepare_assets
from scripts.synthetic_references import prepare_references
from scripts import indoor_data, indoor_run, outdoor_run
from scripts.prepare_inputs import raw_inputs, stage

ALL_DATASETS = (*DATASETS, *indoor_data.DATASETS, *outdoor_run.DATASETS)

def parser():
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("--dataset", choices=(*ALL_DATASETS, "indoor", "all"), required=True)
    options.add_argument("--backbone", choices=(*BACKBONES, "both"), default="both")
    options.add_argument("--scene", nargs="+", default=["all"], help="Scene names or all.")
    options.add_argument("--output", type=Path, help="New or existing output directory for this run.")
    modes = options.add_mutually_exclusive_group()
    modes.add_argument("--plan", action="store_true", help="List the selected scenes and output paths.")
    modes.add_argument("--download-only", action="store_true", help="Fetch the data and weights, then exit.")
    modes.add_argument("--prepare-gt", action="store_true",
                       help="Prepare and verify the selected NeRF-Synthetic reference meshes, then exit.")
    modes.add_argument("--check-data", action="store_true", help="Verify existing indoor or outdoor assets and splits without downloads or CUDA.")
    modes.add_argument("--check", action="store_true", help="Check the indoor or outdoor runtime without downloading or training.")
    options.add_argument("--resume", action="store_true", help="Resume an interrupted indoor or outdoor run with the same identity.")
    options.add_argument("--indoor-data", type=Path, help="Local PlanarGS_dataset directory for the indoor scenes.")
    options.add_argument("--indoor-gt", type=Path, help="Local align_info directory for the indoor evaluation assets.")
    options.add_argument("--tnt-data", type=Path, help="Calibrated Tanks and Temples scenes.")
    options.add_argument("--mip360-data", type=Path, help="The nine official Mip-NeRF 360 scenes.")
    options.add_argument("--da2-model", type=Path, help="Local pinned DA2 weights for Mip360 AmbiSuR.")
    options.add_argument("--mono-python", help="Python in the isolated DA2 environment.")
    options.add_argument("--prepared", type=Path, help="Explicit prepared input, for one backbone and scene.")
    options.add_argument("--alpha-masks", type=Path, help="Synthetic training alpha PNGs for --prepared.")
    options.add_argument("--model", type=Path, help="Explicit already trained model, with --prepared.")
    options.add_argument("--depth-cache", type=Path, help="Explicit cache, with --model and --prepared.")
    options.add_argument("--until", choices=("prepare", "mesh", "all"), default="all",
                         help="Stop after point preparation, mesh export, or mesh evaluation.")
    options.add_argument("--paper-metrics", action="store_true",
                         help="Write an additional paper-metrics JSON for DTU and NeRF-Synthetic. Indoor metrics are already compact.")
    options.add_argument("--gpu", help="GPU visible to this process, for example 1.")
    options.add_argument("--threads", type=int, default=8)
    options.add_argument("--data-dir", type=Path, help="Shared download cache (default: ~/.cache/pnfsurf).")
    options.add_argument("--hf-endpoint", default=os.environ.get("HF_ENDPOINT", "https://huggingface.co"),
                         help="Hugging Face host for NeRF-Synthetic and DA3 downloads.")
    options.add_argument("--dtu-archive", type=Path, help="Local copy of the original 2DGS DTU archive.")
    references = options.add_mutually_exclusive_group()
    references.add_argument("--synthetic-gt", type=Path, help="Existing NeRF-Synthetic reference PLY directory.")
    references.add_argument("--synthetic-obj", type=Path,
                            help="NeRF-Synthetic reference OBJ directory, ZIP, or one OBJ with --scene.")
    for name in ("dtu-data", "dtu-eval", "synthetic-zip", "da3-model"):
        options.add_argument("--" + name, type=Path)
    for name in ("colmap", "cuda-home", "runtime-libs"):
        options.add_argument("--" + name)
    for name in ("train", "da3", "geometry"):
        options.add_argument(f"--{name}-python")
        options.add_argument(f"--{name}-path", help=f"Optional additional Python import paths for {name}.")
    return options


def defaults(args):
    configured_cache = args.data_dir or os.environ.get("PNFSURF_DATA_DIR")
    args.data_dir = Path(configured_cache or Path.home() / ".cache/pnfsurf").expanduser().absolute()
    args.cuda_home = args.cuda_home or os.environ.get("CUDA_HOME")
    if args.cuda_home is None and Path("/usr/local/cuda-11.8/bin/nvcc").is_file():
        args.cuda_home = "/usr/local/cuda-11.8"
    args.colmap = args.colmap or shutil.which("colmap") or "colmap"
    for name in ("colmap", "train_python", "da3_python", "geometry_python", "mono_python"):
        command = getattr(args, name)
        if command and "/" in command:
            setattr(args, name, str(Path(command).expanduser().absolute()))
    if args.cuda_home:
        args.cuda_home = str(Path(args.cuda_home).expanduser().absolute())
    for name in ("dtu_data", "dtu_archive", "dtu_eval", "synthetic_zip", "synthetic_gt", "synthetic_obj", "da3_model", "indoor_data", "indoor_gt",
                 "prepared", "alpha_masks", "model", "depth_cache", "output", "tnt_data", "mip360_data", "da2_model"):
        path = getattr(args, name)
        if path is not None:
            setattr(args, name, path.expanduser().absolute())
    return args


def runtimes(args, profile):
    from copy import copy

    runtime = copy(args)
    branch = ROOT / "branches" / profile["backbone"]
    if profile["dataset"] in indoor_data.DATASETS and runtime.geometry_python is None:
        runtime.geometry_python = runtime.train_python
    stages = {"train": (branch / ".venv",),
              "da3": tuple(ROOT / "branches" / backbone / ".da3_venv" for backbone in ("ambisur", "pgsr")),
              "geometry": (ROOT / ".dtu_eval_venv",) if profile["dataset"] == "dtu" else (branch / ".venv",)}
    required = set()
    if not args.prepared:
        required.update(("train", "da3"))
    if args.until != "prepare":
        required.add("geometry")
        if not args.depth_cache or args.paper_metrics:
            required.add("train")
    for name, candidates in stages.items():
        if getattr(runtime, f"{name}_python"):
            continue
        executable = next((root / "bin/python" for root in candidates if (root / "bin/python").is_file()), None)
        if executable is None and name in required:
            raise ValueError(f"Missing the {name} environment. Follow Setup in README.md or set --{name}-python.")
        setattr(runtime, f"{name}_python", str(executable) if executable else sys.executable)
    return runtime, branch


def train_command(args, branch, profile, recipe_path, prepared, model):
    return [args.train_python, branch / "train.py", "--source_path", prepared, "--model_path", model,
            "--method_config", recipe_path, "--scene_dataset", profile["dataset"],
            "--scene_name", profile["scene"], "--save_iterations", *STEPS,
            "--checkpoint_iterations", *STEPS, "--test_iterations", "-1"]


def require_path(value, flag, kind="file"):
    if value is None:
        raise ValueError(f"Set --{flag} for this run.")
    return require(value, kind)


def dtu_assets(args, scene, resolve, need_eval=False, need_raw=False, need_rgb=False):
    raw, gt, identities = None, None, {}
    if need_raw or need_eval or need_rgb:
        data = require_path(args.dtu_data, "dtu-data", "dir")
        raw = require(resolve(data / scene), "dir")
        identities["cameras.npz"] = digest(require(resolve(raw / "cameras.npz")))
        if need_raw:
            candidates = [(f"{folder}/cameras.{ext}", f"{folder}/images.{ext}")
                          for folder in ("sparse/0", "sparse") for ext in ("bin", "txt")]
            names = next((pair for pair in candidates if all(resolve(raw / name).is_file() for name in pair)), None)
            if names is None:
                raise ValueError(f"Missing calibrated COLMAP cameras and poses for {scene}.")
            identities.update({name: digest(resolve(raw / name)) for name in names})
        if need_raw or need_rgb:
            images = require(raw / "images", "dir")
            identities["images"] = {p.name: digest(resolve(p)) for p in sorted(images.glob("*.png"))}
            if len(identities["images"]) not in (49, 64):
                raise ValueError(f"Expected all 49 or 64 DTU reference frames at {images}")
    if need_raw or need_eval:
        gt = require_path(args.dtu_eval, "dtu-eval", "dir")
        number = int(scene[4:])
        names = [f"ObsMask/ObsMask{number}_10.mat"]
        if need_eval:
            names += [f"ObsMask/Plane{number}.mat", f"Points/stl/stl{number:03d}_total.ply"]
        identities["evaluation"] = {name: digest(require(resolve(gt / name))) for name in names}
    return raw, gt, identities


def pinned(path, expected):
    actual = digest(require(path))
    if expected and actual != expected:
        raise ValueError(f"Asset differs from the verified release: {path}")
    return actual


def model_files(model, steps, resolve, exposure=False):
    files = {}
    for step in set(steps):
        relative = Path(f"point_cloud/iteration_{step}/point_cloud.ply")
        path = resolve(model / relative)
        if not path.is_file():
            relative = Path(f"chkpnt{step}.pth")
            path = resolve(model / relative)
        files[str(relative)] = digest(require(path))
    if exposure:
        relative = "app_model/iteration_30000/app.pth"
        files[relative] = digest(require(resolve(model / relative)))
    return files


def cache_identity(cache, profile, prepared, model, resolve, current_model):
    meta_path = require(cache / "complete.json")
    meta = read(meta_path)
    old = meta.get("identity", {})
    dataset, backbone, scene = (profile[key] for key in ("dataset", "backbone", "scene"))
    step = profile["checkpoint"]
    expected_scene = f"scan{old['scan']}" if "scan" in old else meta.get("scene")
    names = read(prepared / "split.json")["train"]
    cached_method = meta.get("method")
    legacy_method = {"pgsr": "pnfsurf_pgsr", "ambisur": "pnfsurf_ambisur"}[backbone]
    backbone_matches = (meta.get("backbone") == backbone if cached_method == METHOD
                        else cached_method == legacy_method or (cached_method is None and "scan" in old))
    if (meta.get("dataset", dataset) != dataset or not backbone_matches or
            expected_scene != scene or meta.get("iteration", old.get("iteration")) != step or
            sorted(v["name"] for v in meta["views"]) != sorted(names)):
        raise ValueError(f"Cache belongs to a different profile or training split: {cache}")
    checkpoint_sha256 = meta.get("checkpoint_sha256") or old.get("checkpoint_sha256")
    if checkpoint_sha256:
        if checkpoint_sha256 != digest(require(resolve(model / f"chkpnt{step}.pth"))):
            raise ValueError(f"Depth checkpoint differs from the selected model: {cache}")
    elif meta.get("point_cloud_sha256") not in current_model.values():
        # Historical Synthetic depth was rendered from a separately
        # serialized 29k checkpoint, not the simultaneous training PLY.
        snapshot = resolve(meta["model"])
        certificate = read(require(snapshot / "serialized.json"))
        parent_checkpoint = require(resolve(model / f"chkpnt{step}.pth"))
        cloud_hash = next(iter(model_files(snapshot, (step,), resolve).values()))
        if (certificate["iteration"] != step or certificate["checkpoint_sha256"] != digest(parent_checkpoint)
                or certificate["ply_sha256"] != cloud_hash or meta["point_cloud_sha256"] != cloud_hash):
            raise ValueError(f"Depth point cloud differs from the selected model: {cache}")
    return digest(meta_path)


def receipt(folder, name, identity, required, action):
    path = folder / "receipts" / f"{name}.json"
    if path.exists():
        result = read(path)
        if result["inputs"] != identity:
            raise ValueError(f"Inputs changed for {name}. Use a fresh --output directory.")
        for filename, checksum in result["files_sha256"].items():
            if digest(require(filename)) != checksum:
                raise ValueError(f"Completed {name} output changed: {filename}")
        return result
    result = action()
    result.update(inputs=identity)
    if "files_sha256" not in result:
        result["files_sha256"] = {str(p): digest(require(p)) for p in required}
    write(path, result)
    return result


def train(args, branch, env, profile, recipe, recipe_path, prepared, folder, identity):
    def execute():
        attempts = folder / "training"
        attempts.mkdir(exist_ok=True)
        number = len(list(attempts.glob("attempt_*"))) + 1
        model = attempts / f"attempt_{number:03d}"
        command = train_command(args, branch, profile, recipe_path, prepared, model)
        log = folder / "logs" / f"training_{number:03d}.log"
        elapsed = invoke(command, log, env, identity, branch)
        ran = read(require(model / "scene_defaults_applied.json"))
        effective = dict(recipe["training"], **recipe["model"])
        if ran["effective_training_and_model"] != effective or ran["selected_mesh_checkpoint"] != profile["checkpoint"]:
            raise ValueError("Training did not use the complete confirmed recipe.")
        files = [model / "scene_defaults_applied.json"]
        for step in STEPS:
            files += [model / f"chkpnt{step}.pth", model / f"point_cloud/iteration_{step}/point_cloud.ply",
                      model / f"app_model/iteration_{step}/app.pth"]
        return {"model": str(model), "wall_seconds": elapsed,
                "files_sha256": {str(path): digest(require(path)) for path in files}}

    return receipt(folder, "training", identity, [], execute)


def subprocess_stage(folder, name, identity, required, argv, env, cwd=ROOT):
    def execute():
        elapsed = invoke(argv, folder / "logs" / f"{name}.log", env, identity, cwd)
        return {"wall_seconds": elapsed}

    return receipt(folder, name, identity, required, execute)


def run_one(args, profile, recipe, recipe_path, verified):
    dataset, backbone, scene = (profile[key] for key in ("dataset", "backbone", "scene"))
    args, branch = runtimes(args, profile)
    work_dir = args.output / ".work"
    base = work_dir / dataset / backbone / scene
    output = args.output / dataset / METHOD / backbone / scene
    resolve = Path.resolve
    train_env = environment(args, branch, "train", recipe)
    geo_env = environment(args, branch, "geometry")
    da3_env = environment(args, branch, "da3")
    reference = gt = None
    dtu = dataset == "dtu"
    use_raw = args.prepared is None
    evaluate = args.until == "all"
    mode = "raw" if use_raw else "prepared"
    with lock(base / ".run.lock"):
        print(f"{METHOD} {dataset}/{backbone}/{scene} [{mode}]", flush=True)
        if dtu:
            reference, gt, data_identity = dtu_assets(args, scene, resolve, evaluate, use_raw, args.paper_metrics)
        elif evaluate:
            gt = resolve(require_path(args.synthetic_gt, "synthetic-gt", "dir") / scene / "mesh.ply")
            data_identity = {"reference_sha256": pinned(gt, verified["synthetic_gt"][scene])}
        else:
            data_identity = {}
        prepared, masks, model, cache = args.prepared, args.alpha_masks, args.model, args.depth_cache
        if use_raw:
            raw_identity = {"da3": verified["da3"], "dataset": dataset, "scene": scene}
            if dtu:
                raw_identity["fixed_cameras_and_images"] = {
                    key: value for key, value in data_identity.items() if key != "evaluation"}
                raw_identity["seed_ObsMask"] = data_identity["evaluation"][f"ObsMask/ObsMask{int(scene[4:])}_10.mat"]
            else:
                raw_identity["image_archive_sha256"] = verified["synthetic_zip"]
            prepared, masks = raw_inputs(args, profile, work_dir, train_env, da3_env, raw_identity)
        prepared = require(resolve(prepared), "dir")
        if not dtu:
            masks = require(resolve(masks or (prepared / "alpha_masks")), "dir")
        input_dir = base / "input"
        staged = stage(prepared, masks, input_dir, profile, resolve)
        identity = signature({"profile": profile, "recipe_sha256": digest(recipe_path), "input": staged})
        if args.until == "prepare":
            print(input_dir / "seed.ply", flush=True)
            return
        training_hours = None
        if model is None:
            trained = train(args, branch, train_env, profile, recipe, recipe_path, input_dir, base, identity)
            model = Path(trained["model"])
            training_hours = trained["wall_seconds"] / 3600
        model = require(resolve(model), "dir")
        step = profile["checkpoint"]
        selected = model_files(model, (step,), resolve)
        # Geometry at 29k used the optimizer checkpoint. The native PLY
        # saved during training at the same step can precede the update.
        checkpoint = resolve(model / f"chkpnt{step}.pth")
        geometry_checkpoint = not cache and step == 29000 and checkpoint.is_file()
        depth_model = {checkpoint.name: digest(checkpoint)} if geometry_checkpoint else selected
        depth_id = signature({"input": identity, "model": depth_model})
        jobfile = base / "job.json"
        job = {"profile": profile, "recipe": recipe, "prepared": str(input_dir), "model": str(model),
               "dtu_reference": str(reference) if reference else None, "geometry_gt": str(gt) if gt else None,
               "render_identity": depth_id, "geometry_from_checkpoint": geometry_checkpoint}
        write(jobfile, job)
        if cache:
            cache = require(resolve(cache), "dir")
            cache_sha = cache_identity(cache, profile, input_dir, model, resolve, selected)
        else:
            cache = base / "depth"
            subprocess_stage(base, "depth", depth_id, [cache / "complete.json"],
                             [args.train_python, "-m", "scripts.render_model", "depth", "--job", jobfile,
                              "--output", cache], train_env)
            cache_sha = digest(cache / "complete.json")
        job["mesh_identity"] = signature({"input": identity, "depth_manifest_sha256": cache_sha})
        write(jobfile, job)
        mesh_path = output / "mesh.ply"
        mesh = subprocess_stage(base, "mesh", job["mesh_identity"], [mesh_path],
                                [args.geometry_python, "-m", "scripts.fixed_mesh", "--job", jobfile,
                                 "--cache", cache, "--output", output], geo_env)
        if evaluate:
            geometry_reference = {key: data_identity[key] for key in ("cameras.npz", "evaluation")
                                  if key in data_identity} if dtu else data_identity
            job["geometry_identity"] = signature({"mesh": mesh["files_sha256"][str(mesh_path)],
                                                  "reference": geometry_reference})
            write(jobfile, job)
            metrics_path = output / "metrics.json"
            subprocess_stage(base, "geometry", job["geometry_identity"], [metrics_path],
                             [args.geometry_python, "-m", "scripts.geometry_metrics", "--job", jobfile,
                              "--mesh", mesh_path, "--output", metrics_path], geo_env)
            if args.paper_metrics:
                exposure = dtu and recipe["training"].get("exposure_compensation", False)
                psnr_id = signature({"input": identity, "reference_images": data_identity.get("images"),
                                     "model": model_files(model, (30000,), resolve, exposure)})
                psnr_path = base / "psnr.json"
                subprocess_stage(base, "psnr", psnr_id, [psnr_path],
                                 [args.train_python, "-m", "scripts.render_model", "psnr", "--job", jobfile,
                                  "--output", psnr_path], train_env)
                paper = {**read(metrics_path), **read(psnr_path)}
                if dtu:
                    paper["Time_h"] = training_hours
                write(output / "paper_metrics.json", paper)
        print(mesh_path, flush=True)


def preview(args, entries):
    run_dir = args.output or ROOT / "runs"
    shared_seeds = set()
    for profile, _, _ in entries:
        dataset, backbone, scene = (profile[k] for k in ("dataset", "backbone", "scene"))
        if dataset in indoor_data.DATASETS and args.until == "prepare":
            seed = indoor_run.work_paths(run_dir, profile)[0] / "prepared/seed.ply"
            if seed not in shared_seeds:
                print(seed)
                shared_seeds.add(seed)
        elif dataset in outdoor_run.DATASETS and args.until == "prepare":
            seed = outdoor_run.work_paths(run_dir, profile)[0] / "prepared/seed.ply"
            if seed not in shared_seeds:
                print(seed)
                shared_seeds.add(seed)
        elif args.until == "prepare":
            print(run_dir / ".work" / dataset / backbone / scene / "input/seed.ply")
        else:
            print(run_dir / dataset / METHOD / backbone / scene / "mesh.ply")


def main():
    cli = parser()
    args = defaults(cli.parse_args())
    if args.dataset in (*outdoor_run.DATASETS, *indoor_data.DATASETS, "indoor") and args.output is None:
        args.output = ROOT / "runs"
    if args.threads < 1 or not (args.plan or args.download_only or args.prepare_gt or args.check_data or args.check) and args.output is None:
        cli.error("Provide --output for a run and a positive --threads.")
    if args.prepare_gt and args.dataset != "nerf_synthetic":
        cli.error("--prepare-gt applies to NeRF-Synthetic.")
    if args.synthetic_obj and args.dataset not in ("nerf_synthetic", "all"):
        cli.error("--synthetic-obj applies to NeRF-Synthetic.")
    if args.paper_metrics and args.until != "all":
        cli.error("--paper-metrics requires the full run through evaluation.")
    if args.dtu_data and args.dtu_archive:
        cli.error("Use --dtu-data or --dtu-archive.")
    if args.download_only and args.prepared:
        cli.error("--download-only expects raw datasets.")
    if ((args.model or args.alpha_masks or args.depth_cache) and not args.prepared
            or args.depth_cache and not args.model):
        cli.error("--model and --alpha-masks require --prepared. --depth-cache also requires --model.")
    if "all" in args.scene and args.scene != ["all"]:
        cli.error("Use all or a list of scenes.")
    if args.dataset in ("indoor", "all") and args.scene != ["all"]:
        cli.error("To name a scene, select its dataset.")
    if args.dataset == "all":
        datasets = ALL_DATASETS
    elif args.dataset == "indoor":
        datasets = indoor_data.DATASETS
    else:
        datasets = (args.dataset,)
    backbones = BACKBONES if args.backbone == "both" else (args.backbone,)
    scenes = tuple(s.lower() if not s.isdigit() else f"scan{s}" for s in args.scene if s != "all")
    indoor = tuple(d for d in datasets if d in indoor_data.DATASETS)
    outdoor = tuple(d for d in datasets if d in outdoor_run.DATASETS)
    if (args.check_data or args.check) and len(indoor) + len(outdoor) != len(datasets):
        cli.error("--check and --check-data require an indoor or outdoor dataset.")
    if (indoor or outdoor) and args.prepared:
        cli.error("--prepared is only for DTU and NeRF-Synthetic.")
    if not indoor and (args.indoor_data or args.indoor_gt):
        cli.error("--indoor-data and --indoor-gt require an indoor dataset.")
    if args.resume and not (indoor or outdoor):
        cli.error("--resume requires an indoor or outdoor dataset.")
    if args.paper_metrics and (indoor or outdoor):
        cli.error("--paper-metrics applies to DTU and NeRF-Synthetic.")
    try:
        entries = [entry for dataset in datasets if dataset not in (*indoor, *outdoor)
                   for entry in profile_set(dataset, backbones, scenes)]
        indoor_entries = [entry for backbone in backbones for dataset in indoor
                          for entry in indoor_data.profile_set(dataset, (backbone,), scenes)]
        entries.extend(indoor_entries)
        outdoor_entries = [entry for backbone in backbones for dataset in outdoor
                           for entry in outdoor_run.profile_set(dataset, (backbone,), scenes)]
        entries.extend(outdoor_entries)
        if args.prepared and len(entries) != 1:
            raise ValueError("--prepared requires one backbone and one scene.")
        if args.plan:
            preview(args, entries)
            return 0
        if args.prepare_gt:
            selected = {profile["scene"] for profile, _, _ in entries}
            assets = read(ROOT / "configs/assets.json")
            with redirect_stdout(sys.stderr):
                root, hashes = prepare_references(args.data_dir, selected, assets, args.synthetic_obj, args.synthetic_gt)
            checks = {scene: "ply_sha256" if value == assets["nerf_synthetic_gt_sha256"][scene]
                      else "ordered_triangles_sha256" for scene, value in hashes.items()}
            print(json.dumps({"directory": str(root), "verified": hashes, "verification": checks}, indent=2))
            return 0
        if args.check_data:
            indoor_inputs = indoor_data.resolve_inputs(args, indoor_entries, evaluation=args.until == "all") if indoor else {}
            exterior_inputs = outdoor_run.check_inputs(args, outdoor_entries, evaluation=args.until == "all")
            verified = {**indoor_inputs, **exterior_inputs}
            print(json.dumps({"status": "verified", "jobs": len(entries), "scenes": {
                f"{dataset}/{scene}": {"train_views": len(pack["split"]["train"]),
                                        "test_views": len(pack["split"]["test"])}
                for (dataset, scene), pack in verified.items()}}, indent=2))
            return 0
        indoor_runtimes = {}
        outdoor_runtimes = {}
        if not args.download_only:
            for profile, _, _ in entries:
                dataset, backbone = profile["dataset"], profile["backbone"]
                if dataset in indoor:
                    if backbone not in indoor_runtimes:
                        indoor_runtimes[backbone], _ = runtimes(args, profile)
                elif dataset in outdoor:
                    key = dataset, backbone
                    if key not in outdoor_runtimes:
                        runtime = outdoor_run.runtime(args, profile)
                        outdoor_run.check_runtime(runtime, profile)
                        outdoor_runtimes[key] = runtime
                else:
                    runtimes(args, profile)
            indoor_run.preflight((runtime, backbone) for backbone, runtime in indoor_runtimes.items())
        if args.check:
            if outdoor:
                print(json.dumps({"status": "verified", "outdoor_jobs": len(outdoor_entries)}))
            return 0
        assets = read(ROOT / "configs/assets.json")
        indoor_inputs = (indoor_data.resolve_inputs(args, indoor_entries, fetch=True, evaluation=args.until == "all")
                         if indoor else {})
        exterior_inputs = (outdoor_run.check_inputs(args, outdoor_entries, evaluation=args.until == "all",
                                                   fingerprint=not args.download_only) if outdoor else {})
        da3_entries = [row for row in entries if row[0]["dataset"] != "mip360"]
        mono_required = any(p["dataset"] == "mip360" and p["backbone"] == "ambisur"
                            for p, _, _ in outdoor_entries) and args.until != "prepare"

        def acquire():
            verified = prepare_assets(args, da3_entries, assets) if da3_entries else {}
            mono_weights = outdoor_run.da2_weights(args) if mono_required else None
            return verified, mono_weights

        if outdoor and not args.download_only:
            log_path = args.output / ".work/asset_downloads.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8") as stream, redirect_stdout(stream):
                verified, mono_weights = acquire()
        else:
            verified, mono_weights = acquire()
        if args.download_only:
            dtu_scenes = {p["scene"] for p, _, _ in entries if p["dataset"] == "dtu"}
            for scene in sorted(dtu_scenes):
                dtu_assets(args, scene, Path.resolve, args.until == "all", True)
            fields = ("dtu_data", "dtu_eval", "synthetic_zip", "synthetic_gt", "da3_model", "indoor_data", "indoor_gt")
            report = {name: str(getattr(args, name)) for name in fields if getattr(args, name)}
            if indoor:
                report.update(indoor_cache=str(indoor_data.cache_root(args)), indoor_scenes=len(indoor_inputs))
            if outdoor:
                report["outdoor_scenes"] = len(exterior_inputs)
                if mono_weights:
                    report["da2_model"] = str(mono_weights)
            print(json.dumps(report, indent=2))
            return 0
        failures = []
        revision = indoor_run.source_revision() if indoor else None
        if outdoor:
            verified["code"] = outdoor_run.revision()
        batch_lock = lock(args.data_dir / ".indoor-gpu.lock") if indoor or outdoor else nullcontext()
        with batch_lock:
            for profile, recipe, recipe_path in entries:
                try:
                    if profile["dataset"] in indoor:
                        runtime = indoor_runtimes[profile["backbone"]]
                        # runtimes() is resolved before downloads; carry in the verified DA3 path.
                        runtime.da3_model = args.da3_model
                        inputs = indoor_inputs[profile["dataset"], profile["scene"]]
                        indoor_run.run_one(runtime, profile, recipe, recipe_path, inputs, revision, verified["da3"])
                    elif profile["dataset"] in outdoor:
                        key = profile["dataset"], profile["backbone"]
                        runtime = outdoor_runtimes[key]
                        runtime.da3_model = args.da3_model
                        outdoor_run.run_one(runtime, profile, recipe, recipe_path,
                                            exterior_inputs[profile["dataset"], profile["scene"]],
                                            verified, mono_weights)
                    else:
                        run_one(args, profile, recipe, recipe_path, verified)
                except (ValueError, OSError, KeyError, subprocess.CalledProcessError, RuntimeError) as error:
                    name = "/".join(profile[key] for key in ("dataset", "backbone", "scene"))
                    failures.append(name)
                    print(f"{name}: {error}", file=sys.stderr, flush=True)
                    if profile["dataset"] in (*indoor, *outdoor):
                        break  # Preserve the failed stage for a checked resume.
            if indoor and args.until == "all":
                indoor_run.summarize(args.output, BACKBONES)
            if outdoor and args.until == "all":
                outdoor_run.summarize(args.output, outdoor_entries)
        if failures:
            print(f"{len(failures)}/{len(entries)} jobs failed. See stage logs in {args.output}.", file=sys.stderr)
        return int(bool(failures))
    except (ValueError, OSError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
