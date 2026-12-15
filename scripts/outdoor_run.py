"""Portable TnT and Mip360 jobs using the shared PNFSurf runtime and mesh pipeline."""
from contextlib import redirect_stdout
from copy import copy
import hashlib
import json
import math
import shutil
from pathlib import Path
import subprocess

from mesh_pipeline.settings import CONFIG as MESH_CONFIG, settings
from scripts.common import BACKBONES, METHOD, ROOT, digest, lock, read, require, write
from scripts.download_assets import download, hf_urls
from scripts.indoor_data import BACKEND, registered_images
from scripts.indoor_run import checked_receipt, indoor_env, publish, run_stage, source_revision

DATASETS = ("tnt", "mip360")
CATALOG = ROOT / "configs/outdoor_scenes.json"
DA2 = ROOT / "configs/da2_model.json"
PLY = "point_cloud/iteration_30000/point_cloud.ply"


def profile_set(dataset, backbones, scenes):
    catalog = read(CATALOG)[dataset]
    choices = [name for name in catalog if not scenes or name.lower() in scenes]
    if not choices or (scenes and set(scenes) != {name.lower() for name in choices}):
        raise ValueError(f"Unknown {dataset} scene.")
    rules = read(ROOT / "configs/outdoor_training.json")
    entries = []
    for backbone in backbones:
        for name in choices:
            row = catalog[name]
            record = row["recipes"][backbone]
            path = ROOT / record["path"]
            if digest(path) != record["sha256"]:
                raise ValueError(f"Changed {dataset} recipe for {backbone}/{name}.")
            recipe = read(path)
            if any(recipe["training"].get(k) != v for k, v in rules.items()):
                raise ValueError(f"Outdoor defaults differ for {backbone}/{name}.")
            if recipe["model"]["backbone"] != backbone or recipe["model"]["eval"] != (dataset == "mip360"):
                raise ValueError(f"Invalid backbone or view split for {backbone}/{name}.")
            profile = dict(row, dataset=dataset, scene=name, backbone=backbone, **row["input"])
            settings(profile)  # Ensure each planned job has its fixed mesh recipe.
            entries.append((profile, recipe, path))
    return entries


def data_root(args, dataset):
    configured = getattr(args, f"{dataset}_data")
    if configured:
        return require(configured, "dir")
    name = "tnt_outdoor" if dataset == "tnt" else "360_v2"
    paths = (args.data_dir / "datasets" / dataset, args.data_dir / name,
             ROOT / "data" / name, ROOT.parent / "data" / name)
    for path in paths:
        if path.is_dir():
            return path
    raise ValueError(f"Place {dataset} under {paths[0]} or provide --{dataset}-data. See DATASETS.md.")


def check_inputs(args, entries, evaluation=True, fingerprint=False):
    packs = {}
    for profile, _, _ in entries:
        dataset, scene = profile["dataset"], profile["scene"]
        if (dataset, scene) in packs:
            continue
        source = require(data_root(args, dataset) / scene, "dir").absolute()
        filenames = ("cameras.bin", "images.bin", "points3D.bin")
        candidates = (source / "sparse", source / "sparse/0")
        sparse = next((path for path in candidates if all((path / f).is_file() for f in filenames)), None)
        if sparse is None:
            raise ValueError(f"Missing binary COLMAP at {source}/sparse.")
        native = {name: digest(sparse / name) for name in filenames}
        if dataset == "mip360" and native != profile["colmap_sha256"]:
            raise ValueError(f"Expected the official Mip360 COLMAP model for {scene}.")
        images = registered_images(sparse / "images.bin")
        names = sorted(Path(name).stem for name in images)
        if len(names) != len(set(names)):
            raise ValueError(f"Duplicate registered image stems for {scene}.")
        test = names[::8] if dataset == "mip360" else []
        heldout = set(test)
        train = [name for name in names if name not in heldout]
        split = {"train": train, "test": test}
        if dataset == "mip360":
            encoded = (json.dumps(split, indent=2) + "\n").encode()
            if hashlib.sha256(encoded).hexdigest() != profile["split_sha256"]:
                raise ValueError(f"Official held-out image names differ for {scene}.")
        if (len(names), len(train), len(test)) != tuple(profile[k] for k in ("views", "train_views", "test_views")):
            raise ValueError(f"Registered train/test counts differ for {dataset}/{scene}.")
        paths = [require(source / "images" / name) for name in images]
        assets = {}
        if dataset == "tnt":
            bounds = require(source / "transforms.json")
            if read(bounds)["aabb_range"] != settings(profile)[0]["bounds"]:
                raise ValueError(f"TnT scene bounds differ for {scene}.")
            assets[bounds.name] = digest(bounds)
            if evaluation:
                pairs = ((scene + suffix, require(source / (scene + suffix)))
                         for suffix in (".ply", ".json", "_trans.txt", "_COLMAP_SfM.log"))
                assets.update({name: digest(path) for name, path in pairs})
        identity = {"colmap": native, "split": split}
        if fingerprint:
            identity["rgb"] = {p.name: digest(p) for p in paths}
        # Evaluation files are pinned independently, so --until mesh can be
        # followed by a full run over the same model.
        packs[dataset, scene] = dict(source=source, split=split, identity=identity,
                                      sparse=sparse, assets=assets)
    return packs


def runtime(args, profile):
    resolved = copy(args)
    backbone = profile["backbone"]
    branch = ROOT / "branches" / backbone
    selected = {"train": branch / ".venv/bin/python"}
    if profile["dataset"] == "tnt":
        selected["da3"] = ROOT / "branches/ambisur/.da3_venv/bin/python"
    if profile["dataset"] == "mip360" and backbone == "ambisur" and args.until != "prepare":
        selected["mono"] = ROOT / "branches/ambisur/.mono_venv/bin/python"
    for role, default in selected.items():
        python = getattr(args, f"{role}_python", None) or str(default)
        if "/" in python:
            require(Path(python))
        setattr(resolved, f"{role}_python", python)
    resolved.geometry_python = args.geometry_python or resolved.train_python
    return resolved


def check_runtime(args, profile):
    if args.until == "prepare" and profile["dataset"] == "mip360":
        return
    role_list = ("train", "da3") if profile["dataset"] == "tnt" else ("train",)
    for role in role_list:
        env = indoor_env(args, role)
        cmd = [getattr(args, f"{role}_python"), BACKEND / "runtime.py", "check",
               "--role", role, "--backbone", profile["backbone"]]
        result = subprocess.run(list(map(str, cmd)), cwd=BACKEND, env=env, text=True, capture_output=True)
        if result.returncode:
            raise ValueError(result.stderr.strip().splitlines()[-1] if result.stderr.strip()
                             else f"{role} runtime check failed.")
    if profile["dataset"] == "mip360" and profile["backbone"] == "ambisur":
        check = subprocess.run([args.mono_python, "-c", "import transformers, imageio, torch"],
                               capture_output=True, text=True)
        if check.returncode:
            raise ValueError("DA2 environment check failed. Run branches/ambisur/setup_mono.sh.")


def da2_weights(args):
    spec = read(DA2)
    destination = args.da2_model or args.data_dir / "models/Depth-Anything-V2-Large-hf"
    with lock(args.data_dir / ".da2.lock"):
        for filename, record in spec["files"].items():
            path = destination / filename
            if args.da2_model is not None:
                if digest(require(path)) != record["sha256"]:
                    raise ValueError(f"Modified pinned DA2 weights at {path}.")
            else:
                remote = f'{spec["model"]}/resolve/{spec["revision"]}/{filename}'
                download(path, record, hf_urls(args.hf_endpoint, remote), "da2-model")
    return destination


def work_paths(output, profile):
    dataset, backbone, scene = (profile[k] for k in ("dataset", "backbone", "scene"))
    return (output / ".work" / dataset / "shared" / scene,
            output / ".work" / dataset / backbone / scene,
            output / dataset / METHOD / backbone / scene)


def pin(path, state):
    if path.exists():
        if read(path) != state:
            raise ValueError(f"Run inputs, recipe, or source changed at {path}; choose another --output.")
    else:
        write(path, state)


def prepare(args, profile, pack, shared, revision, weights):
    prepared = shared / "prepared"
    log = shared / "logs"
    record = prepared / ".initialization/complete.json"
    dataset = profile["dataset"]
    state = dict(inputs=pack["identity"], source=str(pack["source"]), revision=revision)
    if dataset == "tnt":
        state.update(weights=weights, initialization=profile["initialization"],
                     bounds_sha256=pack["assets"]["transforms.json"])
    pin(shared / "state.json", state)

    def create():
        if dataset == "mip360":
            run_stage("prepare_colmap", [args.train_python, BACKEND / "outdoor_runtime.py", "colmap",
                      pack["source"], prepared], log, indoor_env(args, "train"), 1, quiet=True)
            return
        options = profile["initialization"]
        chunk = read(shared / "chunk.json")["chunk"] if (shared / "chunk.json").exists() else options["chunk_size"]
        while True:
            result = prepared / ".initialization/adapter_result.json"
            result.unlink(missing_ok=True)
            cmd = [args.da3_python, BACKEND / "suite/initialize.py", "--source", pack["source"],
                   "--output", prepared, "--model-path", args.da3_model, "--split", "all", "--seed-mode", "merged",
                   "--max-points", options["da3_max_points"], "--seed", options["random_seed"],
                   "--confidence-percentile", options["confidence_percentile"], "--chunk-size", chunk,
                   "--colmap-point-filter", options["colmap_point_filter"]]
            if (prepared / ".initialization/identity.json").is_file():
                cmd.append("--resume")
            env = indoor_env(args, "da3")
            env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
            try:
                run_stage("prepare_da3", cmd, log, env, 8, quiet=True)
                break
            except (RuntimeError, subprocess.CalledProcessError):
                if not result.exists() or read(result).get("state") != "memory_limit" or record.exists():
                    raise
                reduced = next((v for v in (96, 80, 64, 48, 32, 16, 8, 4, 2, 1) if v < chunk), None)
                if reduced is None:
                    raise
                failed = shared / f"partial_chunk_{chunk}"
                prepared.rename(failed)
                from shutil import rmtree
                rmtree(failed)
                chunk = reduced
                write(shared / "chunk.json", {"chunk": chunk})
        # This metadata belongs only to the staged copy used by inference.
        require(pack["source"] / "transforms.json")
        (prepared / "transforms.json").write_bytes((pack["source"] / "transforms.json").read_bytes())

    checked_receipt(shared / "prepare.done.json", {"receipt": record, "seed": prepared / "seed.ply",
                    "split": prepared / "split.json"}, create)
    for relative, expected in read(record)["files_sha256"].items():
        if Path(relative).is_absolute() or ".." in Path(relative).parts or digest(prepared / relative) != expected:
            raise ValueError("Changed prepared scene file " + relative)
    if read(prepared / "split.json") != pack["split"]:
        raise ValueError("Prepared input changed the view split")
    if dataset == "tnt":
        if digest(prepared / "transforms.json") != pack["assets"]["transforms.json"]:
            raise ValueError("Prepared TnT bounds changed")
    return prepared


def prepare_mono(args, profile, prepared, shared, weights):
    cache = shared / "mono"
    args.mono_path = None
    env = indoor_env(args, "mono")
    env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    cmd = [args.mono_python, BACKEND / "suite/mip360_mono_priors.py", "--source", prepared, "--output",
           cache, "--resolution", profile["resolution"], "--weights", weights]
    checked_receipt(shared / "mono.done.json", {"mono": cache / "complete.json"},
                    lambda: run_stage("prepare_mono", cmd, shared / "logs", env, 4, quiet=True))
    report = read(cache / "complete.json")
    for filename, sha in report["files_sha256"].items():
        if Path(filename).name != filename or digest(cache / filename) != sha:
            raise ValueError("Changed Mono prior " + filename)
    return cache


def train(args, profile, recipe, recipe_path, prepared, model, base, mono):
    dataset, branch = profile["dataset"], profile["backbone"]
    env = indoor_env(args, "train")
    env.update(recipe["runtime_environment"])
    if dataset == "tnt":
        cmd = [args.train_python, BACKEND / "train_initialized.py", "--scene", prepared, "--output",
               model, "--method-config", recipe_path, "--resolution", profile["resolution"],
               "--ncc-scale", profile["ncc_scale"], "--data-device", profile["data_device"]]
        recovery_arg = "--checkpoint"
    else:
        tests = ["15000", "30000"] if branch == "ambisur" else ["30000"]
        cmd = [args.train_python, BACKEND / "train.py", "-s", prepared, "-m", model,
               "--method_config", recipe_path, "--resolution", profile["resolution"], "--ncc_scale",
               profile["ncc_scale"], "--data_device", profile["data_device"], "--eval", "--test_iterations",
               *tests, "--save_iterations", "30000", "--checkpoint_iterations", "30000"]
        if mono:
            cmd.extend(("--ambisur_mono_cache", mono))
        recovery_arg = "--start_checkpoint"
    recovery = base / "recovery.json"
    checkpoint = [args.train_python, BACKEND / "runtime.py", "checkpoint", model, recovery, "--backbone", branch]
    log = base / "logs"
    final_files = {name: model / name for name in ("chkpnt30000.pth", PLY, "cfg_args", "pnfsurf_stats.json",
                   "backbone_execution.json", "method_config.json", "pnf_schedule_execution.json")}

    def action():
        if model.is_dir() and any(model.iterdir()):
            if not args.resume:
                raise ValueError("An unfinished model exists; use --resume with the same inputs.")
            run_stage("recover", checkpoint, log, env, 1, quiet=True)
            selected = read(recovery)
            if selected["iteration"] == 30000 and all(p.is_file() for p in final_files.values()):
                return
            cmd.extend((recovery_arg, model / selected["checkpoint"]))
        run_stage("train", cmd, log, env, 8, quiet=True)
        run_stage("verify_checkpoint", checkpoint + ["--require-final"], log, env, 1, quiet=True)

    checked_receipt(base / "train.done.json", final_files, action)
    actual = read(model / "method_config.json")
    rules = read(ROOT / "configs/outdoor_training.json")
    if any(actual.get(k) != v for k, v in rules.items()):
        raise ValueError("Executed settings differ from the outdoor defaults.")
    schedule = read(model / "pnf_schedule_execution.json")
    updates = list(range(max(rules["pnfsurf_start_iter"], schedule["first_iteration"]), 30001))
    if schedule["field_update_iterations"] != updates or schedule["pnf_loss_iterations"] != updates:
        raise ValueError("PNF field and losses failed to execute on the same steps.")
    execution = read(model / "backbone_execution.json")
    expected_mono = dataset == "mip360" and branch == "ambisur"
    expected_metric = dataset == "tnt" and branch == "ambisur"
    if (bool(execution["mono_depth_steps"]) != expected_mono or
            bool(execution["metric_depth_steps"]) != expected_metric):
        raise ValueError("The training used a different depth supervision branch.")


def run_one(args, profile, recipe, path, pack, verified, weights):
    dataset = profile["dataset"]
    shared, base, output = work_paths(args.output, profile)
    model, work = base / "model", base / "mesh"
    with lock(shared / ".lock"):
        prepared = prepare(args, profile, pack, shared, verified["code"], verified.get("da3"))
        if args.until == "prepare":
            print(prepared / "seed.ply", flush=True)
            return
        mono = prepare_mono(args, profile, prepared, shared, weights) if weights and (
            dataset == "mip360" and profile["backbone"] == "ambisur") else None
    with lock(base / ".lock"):
        state = {"preparation": digest(shared / "prepare.done.json"), "recipe": digest(path),
                 "profile": profile, "source": verified["code"], "model": str(model),
                 "mono": digest(shared / "mono.done.json") if mono else None,
                 "mesh_settings": digest(MESH_CONFIG)}
        pin(base / "state.json", state)
        train(args, profile, recipe, path, prepared, model, base, mono)
        job = base / "mesh_job.json"
        write(job, {"profile": profile, "model": str(model), "mesh_work": str(work),
                    "split": pack["split"], "source": str(pack["source"])})
        log = base / "logs"

        def mesh_stage(phase, artifacts, gpu=False):
            role = "train" if gpu else "geometry"
            executable = getattr(args, f"{role}_python")
            cmd = [executable, "-m", "mesh_pipeline.outdoor", "--phase", phase, "--job", job]
            checked_receipt(base / f"mesh_{phase}.done.json", artifacts,
                            lambda: run_stage(f"mesh_{phase}", cmd, log, indoor_env(args, role), 4, quiet=True))

        extraction, quality = settings(profile)
        mesh = work / quality["final_filename"]
        final_phase = "fuse" if dataset == "tnt" else "repair"
        # Drop regenerable depth payloads only once the final PLY has a receipt.
        if not (base / f"mesh_{final_phase}.done.json").is_file():
            mesh_stage("depth", {"depth": work / "depth/complete.json"}, gpu=True)
            if dataset == "tnt":
                consistency = extraction.get("depth_consistency")
                if consistency:
                    mesh_stage("consistency", {"depth": work / "consistency" / consistency / "complete.json"}, gpu=True)
            else:
                mesh_stage("fuse", {"tile_" + str(i): work / f"tiles/{i:02d}.json" for i in range(8)})
                mesh_stage("merge", {"fine": work / "mesh_fine_all_components.ply"})
        mesh_stage(final_phase, {"mesh": mesh})
        for folder in ("depth", "consistency", "tiles", "sort"):
            path = work / folder
            if path.is_dir():
                shutil.rmtree(path)
        for intermediate in ("patched.ply", "connected.ply", "mesh_fine_all_components.ply",
                             "cleaned_before_gaps.ply"):
            (work / intermediate).unlink(missing_ok=True)
        if args.until == "mesh":
            publish(mesh, output / "mesh.ply")
            print(output / "mesh.ply", flush=True)
            return
        if dataset == "tnt":
            pin(base / "evaluation.json", pack["assets"])
            metric_path = work / "metrics.json"
            mesh_stage("metrics", {"metrics": metric_path})
        else:
            metric_path = model / "final_rgb_metrics.json"
            metrics_cmd = [args.train_python, BACKEND / "outdoor_runtime.py", "mip_metrics", model, prepared / "split.json"]
            checked_receipt(base / "metrics.done.json", {"metrics": metric_path},
                            lambda: run_stage("rgb_metrics", metrics_cmd, log, indoor_env(args, "train"), 4, quiet=True))
        result = read(metric_path)
        if not result or any(not math.isfinite(value) for value in result.values()):
            raise ValueError("Invalid final metrics")
        publish(mesh, output / "mesh.ply")
        write(output / "metrics.json", result)
        print(json.dumps({"dataset": dataset, "backbone": profile["backbone"], "scene": profile["scene"],
                          "metrics": result, "mesh": str(output / "mesh.ply")}), flush=True)


def revision():
    parts = {str(p.relative_to(ROOT)): digest(p) for p in (ROOT / "mesh_pipeline").rglob("*")
             if p.is_file() and p.suffix in (".py", ".cpp")}
    for relative in ("scripts/outdoor_run.py", "configs/outdoor_training.json", "configs/da2_model.json"):
        parts[relative] = digest(ROOT / relative)
    parts["backend"] = source_revision()
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def summarize(output, entries):
    groups = {}
    for profile, _, _ in entries:
        dataset, branch = profile["dataset"], profile["backbone"]
        group = profile.get("group", "overall")
        group_name = f"{dataset}/{branch}/{group}"
        table = groups.setdefault(group_name, {"expected": 0, "rows": []})
        table["expected"] += 1
        _, _, final = work_paths(output, profile)
        if (final / "metrics.json").is_file():
            table["rows"].append(read(final / "metrics.json"))
    summary = {}
    for name, table in groups.items():
        rows = table["rows"]
        summary[name] = {"completed": len(rows), "expected": table["expected"]}
        if len(rows) == table["expected"]:
            summary[name]["metrics"] = {key: sum(row[key] for row in rows) / len(rows) for key in rows[0]}
    write(output / ".work/outdoor_summary.json", summary)
