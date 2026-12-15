"""End-to-end indoor reproduction using the original two-backbone protocol."""

import math
import os
import shutil
import subprocess
from pathlib import Path
from indoor_backend.suite.repaired_metrics import METRIC_KEYS, evaluate_repaired
from indoor_backend.pnfsurf_host_resources import memory_snapshot, terminate_owned_stage
from scripts.common import METHOD, ROOT, digest, environment, lock, read, require, signature, write
from scripts.indoor_data import BACKEND, DATASETS, PROTOCOL, REGISTRY
from scripts.prepare_inputs import link

TEST_FILES = {"renders": ".png", "gt": ".png", "renders_depth": ".jpg", "renders_normal": ".jpg"}
PLY = Path("point_cloud/iteration_30000/point_cloud.ply")


def work_paths(output, profile):
    dataset, scene, backbone = (profile[key] for key in ("dataset", "scene", "backbone"))
    shared = output / ".work/indoor_inputs" / dataset / scene
    job = output / ".work" / dataset / backbone / scene
    public = output / dataset / METHOD / backbone / scene
    return shared, job, public


def source_revision():
    # The indoor backend uses the release's existing rasterizers and vendored DA3.
    branch = ROOT / "branches/ambisur"
    paths = [BACKEND, branch / "submodules", branch / "third_party/depth_anything_3/src"]
    files = [PROTOCOL, REGISTRY, Path(__file__), ROOT / "run.py"]
    files += [ROOT / "scripts" / name for name in ("indoor_data.py", "common.py", "prepare_inputs.py")]
    files += [p for directory in paths for p in directory.rglob("*")
              if p.is_file() and p.suffix in (".py", ".cu", ".cpp", ".cuh", ".h", ".hpp", ".inl", ".yaml")
              and not {"__pycache__", "build", ".git"}.intersection(p.parts)]
    return signature({p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(set(files))})


def pin_state(path, state):
    if path.is_file():
        if read(path) != state:
            raise ValueError(f"Indoor recipe or input changed for {path.parent.name}; use another --output.")
    else:
        write(path, state)


def run_stage(name, argv, base, env, min_free_gib, quiet=False):
    base.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(base).free < min_free_gib * 2**30:
        raise RuntimeError(f"Insufficient disk headroom before {name}; free space and use --resume.")
    if memory_snapshot().get("exceeded", False):
        raise RuntimeError(f"Host memory guard before {name}; restore headroom and use --resume.")
    cmd = list(map(str, argv))
    log = base / f"{name}.log"
    if not quiet:
        print(f"{name}  {log}", flush=True)
    with log.open("a", encoding="utf-8") as stream:
        child = subprocess.Popen(cmd, cwd=BACKEND, env=env, stdout=stream,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while child.poll() is None:
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    if shutil.disk_usage(base).free < 2**30 or memory_snapshot().get("exceeded", False):
                        raise RuntimeError(f"Resource guard stopped {name}; see {log} and use --resume.")
        except BaseException:
            terminate_owned_stage(child)
            raise
    if child.returncode:
        if quiet:
            raise RuntimeError(f"{name} failed; see {log}.")
        raise subprocess.CalledProcessError(child.returncode, cmd)


def checked_receipt(marker, files, action):
    if marker.is_file():
        expected = read(marker)
        if set(expected) != set(files):
            raise ValueError(f"Unexpected files in receipt: {marker}")
        for label, path in files.items():
            if digest(require(path)) != expected[label]:
                raise ValueError(f"Completed indoor artifact changed: {path}")
        return
    action()
    write(marker, {label: digest(require(path)) for label, path in files.items()})


def indoor_env(args, stage):
    env = environment(args, BACKEND, stage)
    env["OPENBLAS_NUM_THREADS"] = str(args.threads)
    env.setdefault("MAX_JOBS", "1")
    return env


def preflight(runtimes):
    checked = set()
    for args, backbone in runtimes:
        stages = ("train", "da3", "geometry") if args.until == "all" else ("train", "da3")
        for role in stages:
            executable = getattr(args, f"{role}_python")
            key = role, executable, backbone if role == "train" else None
            if key in checked:
                continue
            cmd = [executable, BACKEND / "runtime.py", "check", "--role", role, "--backbone", backbone]
            result = subprocess.run(list(map(str, cmd)), cwd=BACKEND, env=indoor_env(args, role))
            if result.returncode:
                raise ValueError(f"Indoor {role} environment check failed for {backbone}. See Setup in README.md.")
            checked.add(key)


def initialize(args, profile, recipe, pack, shared, revision, weights):
    options = read(REGISTRY)["initialization"]
    state = {"input_sha256": pack["input_sha256"], "split": pack["split"], "options": options,
             "code_sha256": revision, "weights_sha256": weights, "point_filter": profile["colmap_point_filter"]}
    source, prepared = shared / "source", shared / "prepared"
    checkpoint = shared / "initialization_selection.json"
    exposure = shared / "exposure.json"
    with lock(shared / ".lock"):
        pin_state(shared / "identity.json", state)
        for name, target in pack["files"].items():
            link(target, source / name)
        pin_state(source / "split.json", pack["split"])
        if not exposure.is_file():
            run_stage("exposure", [args.train_python, BACKEND / "runtime.py", "exposure", source, exposure],
                      shared, indoor_env(args, "train"), 1)
        exposure_report = read(exposure)
        if (exposure_report["identity"]["training_views"] != pack["split"]["train"]
                or exposure_report["test_images_read"] or exposure_report["GT_used"]):
            raise ValueError("Exposure report disagrees with the indoor training split.")
        chunk = read(checkpoint)["chunk_size"] if checkpoint.is_file() else options["chunk_size"]

        def prepare():
            nonlocal chunk
            env = indoor_env(args, "da3")
            env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
            while True:
                argv = [args.da3_python, BACKEND / "suite/initialize.py", "--source", source,
                        "--output", prepared, "--model-path", args.da3_model, "--split", "input",
                        "--max-points", options["max_points"], "--chunk-size", chunk, "--seed", options["seed"],
                        "--confidence-percentile", options["confidence_percentile"],
                        "--colmap-point-filter", profile["colmap_point_filter"], "--seed-mode", options["seed_mode"]]
                if (prepared / ".initialization/identity.json").is_file():
                    argv.append("--resume")
                adapter = prepared / ".initialization/adapter_result.json"
                adapter.unlink(missing_ok=True)
                try:
                    run_stage(f"initialize_chunk{chunk}", argv, shared, env, 8)
                except subprocess.CalledProcessError:
                    if not adapter.is_file() or read(adapter).get("state") != "memory_limit":
                        raise
                    smaller = next((size for size in options["backoff"] if size < chunk), None)
                    if smaller is None:
                        raise RuntimeError("DA3 initialization cannot fit even one training view per block.")
                    failed = shared / "failed_initializations" / f"chunk{chunk}"
                    failed.parent.mkdir(exist_ok=True)
                    prepared.rename(failed)
                    chunk = smaller
                    write(checkpoint, {"chunk_size": chunk})
                    continue
                write(checkpoint, {"chunk_size": chunk, "state": "complete"})
                break

        files = {name: prepared / name for name in ("initialization.json", "seed.ply", "split.json",
                                                   ".initialization/complete.json")}
        checked_receipt(shared / "prepared.done.json", files, prepare)
        record = read(prepared / "initialization.json")
        if (read(prepared / "split.json") != pack["split"] or record.get("seed_mode") != options["seed_mode"]
                or record["seed_sha256"] != digest(prepared / "seed.ply")
                or sorted(Path(name).stem for name in record["train_images"]) != pack["split"]["train"]):
            raise ValueError("Prepared seed or training views do not match the indoor protocol.")
        effective = dict(recipe, training=dict(recipe["training"], exposure_compensation=exposure_report["enabled"],
                                               exposure_policy="on" if exposure_report["enabled"] else "off"))
        return source, prepared, effective


def train(args, profile, prepared, effective_path, base, env):
    logs = base / "logs"
    model = base / "model"
    final_files = {name: model / name for name in ("chkpnt30000.pth", str(PLY), "cfg_args")}

    def training():
        selection = base / "checkpoint.json"
        checkpoint = [args.train_python, BACKEND / "runtime.py", "checkpoint", model, selection,
                      "--backbone", profile["backbone"]]
        argv = [args.train_python, BACKEND / "train_initialized.py", "--scene", prepared, "--output", model,
                "--method-config", effective_path, "--resolution", profile["resolution"],
                "--ncc-scale", profile["ncc_scale"], "--data-device", profile["data_device"]]
        if model.exists() and any(model.iterdir()):
            if not args.resume:
                raise ValueError("An incomplete indoor model exists; use --resume with identical inputs.")
            run_stage("resume_checkpoint", checkpoint, logs, env, 1)
            row = read(selection)
            if row["iteration"] == 30000:
                return
            argv.extend(("--checkpoint", model / row["checkpoint"]))
        run_stage("train", argv, logs, env, 8)
        run_stage("validate_checkpoint", checkpoint + ["--require-final"], logs, env, 1)

    checked_receipt(base / "train.done.json", final_files, training)
    return model


def test_files(model, split):
    output = model / "test/ours_30000"
    files = {}
    for kind, suffix in TEST_FILES.items():
        names = {p.name for p in (output / kind).glob(f"*{suffix}")}
        expected = {name + suffix for name in split["test"]}
        if names != expected:
            raise ValueError(f"{kind} does not match the held-out split ({len(names)} vs {len(expected)}).")
        files.update({f"{kind}/{name}": output / kind / name for name in sorted(expected)})
    return files


def publish(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink():
        raise ValueError(f"Refusing to publish over a symlink: {destination}")
    if destination.is_file():
        if digest(destination) != digest(source):
            raise ValueError(f"Published output differs: {destination}")
        return
    # Both paths are under the same run root. Publication must not duplicate large meshes.
    os.link(source, destination)


def run_one(args, profile, recipe, recipe_path, pack, revision, weights):
    shared, base, output = work_paths(args.output, profile)
    print(f"{METHOD} {profile['dataset']}/{profile['backbone']}/{profile['scene']} [indoor]", flush=True)
    source, prepared, effective = initialize(args, profile, recipe, pack, shared, revision, weights)
    if args.until == "prepare":
        print(prepared / "seed.ply", flush=True)
        return
    protocol = read(PROTOCOL)
    with lock(base / ".run.lock"):
        effective_path = base / "method.json"
        pin_state(effective_path, effective)
        pin_state(base / "identity.json", {"profile": profile, "recipe_sha256": digest(recipe_path),
                                           "initialization": digest(shared / "prepared.done.json"),
                                           "code_sha256": revision})
        env = indoor_env(args, "train")
        model = train(args, profile, prepared, effective_path, base, env)
        logs, evaluation = base / "logs", base / "evaluation"
        eval_model = evaluation / "model"
        setup = [args.train_python, BACKEND / "runtime.py", "evaluation-setup", model, prepared, source, evaluation]
        checked_receipt(base / "evaluation_setup.done.json", {"cfg_args": eval_model / "cfg_args"},
                        lambda: run_stage("evaluation_setup", setup, logs, env, 1))
        tsdf = protocol["TSDF"]
        render_cmd = [args.train_python, BACKEND / "runtime.py", "render", "-m", eval_model, "--iteration", 30000,
                      "--eval", "--max_depth", tsdf["max_depth_reconstruction_units"],
                      "--voxel_size", tsdf["voxel_size_reconstruction_units"],
                      "--num_cluster", protocol["mesh_postprocess"]["keep_clusters"]]
        # Keep the original separate render/mesh processes and original RGB serialization.
        if not (base / "test.done.json").is_file():
            run_stage("test_render", render_cmd + ["--skip_train"], logs, env, 4)
            write(base / "test.done.json", {key: digest(path) for key, path in test_files(eval_model, pack["split"]).items()})
        tests = test_files(eval_model, pack["split"])
        checked_receipt(base / "test.done.json", tests, lambda: None)
        mesh_dir = eval_model / "mesh"
        native = mesh_dir / protocol["mesh_postprocess"]["final_mesh"]
        checked_receipt(base / "mesh.done.json", {"mesh": native},
                        lambda: run_stage("mesh", render_cmd + ["--skip_test"], logs, env, 8))
        published_mesh = output / "mesh.ply"
        if args.until == "all":
            metrics_path = output / "metrics.json"
            pin_state(base / "reference.json", {"gt_sha256": pack["gt_sha256"], "protocol_sha256": digest(PROTOCOL)})

            def finalize():
                report = base / "quality_metrics_repaired.json"
                result = evaluate_repaired(
                    model=eval_model, source=evaluation / "scene", gt=pack["gt"]["mesh.ply"],
                    alignment=pack["gt"]["align_params.npz"], mesh=native, test_views=pack["split"]["test"],
                    surface=protocol["surface"], python=args.geometry_python, env=indoor_env(args, "geometry"),
                    run=lambda cmd, env: run_stage("metrics_repaired", cmd, logs, env, 5), report=report)
                publish(native, published_mesh)
                write(metrics_path, result)

            checked_receipt(base / "metrics_repaired.done.json", {"report": metrics_path, "mesh": published_mesh}, finalize)
        else:
            publish(native, published_mesh)
        print(published_mesh, flush=True)


def summarize(output, backbones):
    protocol = digest(PROTOCOL)
    catalog = read(REGISTRY)["datasets"]

    def mean(rows):
        return {key: math.fsum(row[key] for row in rows) / len(rows) for key in METRIC_KEYS}

    results = {}
    for backbone in backbones:
        scenes, datasets = {}, {}
        for dataset in DATASETS:
            group = []
            for row in catalog[dataset]:
                scene = row["name"]
                scene_dir = output / dataset / METHOD / backbone / scene
                metrics = scene_dir / "metrics.json"
                base = output / ".work" / dataset / backbone / scene
                receipt, reference = base / "metrics_repaired.done.json", base / "reference.json"
                if not all(p.is_file() for p in (metrics, scene_dir / "mesh.ply", receipt, reference)):
                    continue
                if read(reference).get("protocol_sha256") != protocol:
                    continue
                record = read(receipt)
                if (set(record) != {"report", "mesh"} or digest(metrics) != record["report"]
                        or digest(scene_dir / "mesh.ply") != record["mesh"]):
                    continue
                value = read(metrics)
                key = f"{dataset}/{scene}"
                if set(value) != set(METRIC_KEYS):
                    continue
                group.append(value)
                scenes[key] = metrics.relative_to(output).as_posix()
            datasets[dataset] = {"completed": len(group), "expected": len(catalog[dataset]),
                                 "complete": len(group) == len(catalog[dataset]),
                                 "metrics": mean(group) if group else None}
        result = {"completed": len(scenes), "expected": sum(map(len, catalog.values())),
                  "scenes": scenes, "dataset_means": datasets}
        for label, scope in (("indoor12", DATASETS[:2]), ("indoor17", DATASETS)):
            if all(datasets[dataset]["complete"] for dataset in scope):
                result[label] = mean([read(output / path) for key, path in scenes.items() if key.split("/")[0] in scope])
        results[backbone] = result
    write(output / ".work/indoor_summary.json", {"protocol_sha256": protocol, "backbones": results})
