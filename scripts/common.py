"""Profile loading, input fingerprints and process logs."""

import hashlib
import json
import os
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
import fcntl

ROOT = Path(__file__).resolve().parents[1]
METHOD = "PNFSurf"
BACKBONES = ("pgsr", "ambisur")
DATASETS = ("dtu", "nerf_synthetic")
STEPS = (29000, 30000)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def digest(path):
    with Path(path).open("rb") as stream:
        result = hashlib.sha256()
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def signature(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True, allow_nan=False).encode()).hexdigest()


def require(path, kind="file"):
    path = Path(path)
    if not (path.is_file() if kind == "file" else path.is_dir()):
        raise ValueError(f"Missing {kind}: {path}")
    return path


def profile_set(dataset, backbones, scenes):
    index = read(ROOT / "configs/scene_defaults.json")
    selected = []
    for relative in index["profiles"].values():
        profile = read(ROOT / relative)
        if profile["dataset"] != dataset or profile["backbone"] not in backbones:
            continue
        if scenes and profile["scene"] not in scenes:
            continue
        recipe_path = ROOT / profile["default_method_config"]
        if digest(recipe_path) != profile["default_method_config_sha256"]:
            raise ValueError(f"Modified confirmed configuration: {recipe_path}")
        recipe = read(recipe_path)
        if recipe["training"]["iterations"] != 30000:
            raise ValueError(f"Expected 30k training: {recipe_path}")
        if recipe["training"]["max_abs_split_points"] != 50_000:
            raise ValueError(f"Expected the PNFSurf split limit: {recipe_path}")
        if recipe["extraction"] != dict(checkpoint=profile["checkpoint"], **profile["reconstruction"]):
            raise ValueError(f"Extraction and training registries disagree: {recipe_path}")
        selected.append((profile, recipe, recipe_path))
    expected = set(scenes or (p["scene"] for p, _, _ in selected))
    if not expected or {(p["backbone"], p["scene"]) for p, _, _ in selected} != {
        (backbone, scene) for backbone in backbones for scene in expected
    }:
        raise ValueError("Use a scene in the confirmed two-branch registry.")
    return sorted(selected, key=lambda item: (backbones.index(item[0]["backbone"]), item[0]["scene"]))


@contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def invoke(argv, log, env, identity, cwd=ROOT):
    """Record the command before running and retain wall time for completed attempts."""
    log.parent.mkdir(parents=True, exist_ok=True)
    argv = list(map(str, argv))
    command = log.with_suffix(".command.json")
    if command.exists() and read(command)["identity"] != identity:
        raise ValueError(f"Inputs changed for {log.stem}. Choose a fresh output directory.")
    write(command, {"argv": argv, "identity": identity})
    print(f"{log.stem}  {log}", flush=True)
    started = time.monotonic()
    with log.open("a", encoding="utf-8") as output:
        output.write("\n" + json.dumps(argv, ensure_ascii=False) + "\n")
        output.flush()
        subprocess.run(argv, cwd=cwd, env=env, stdout=output, stderr=subprocess.STDOUT, check=True)
    return time.monotonic() - started


def environment(args, source, stage, recipe=None):
    env = {key: value for key, value in os.environ.items() if not key.startswith(("PNFSURF_RUN_", "EXPERIMENT_STUDY_"))}
    if recipe:
        env.update(recipe["runtime_environment"])
    extra = getattr(args, f"{stage}_path", None)
    prefixes = [str(ROOT), str(source)]
    if extra:
        prefixes.append(extra)
    env.update(PYTHONPATH=os.pathsep.join(prefixes),
               PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
               QT_QPA_PLATFORM="offscreen", MPLBACKEND="Agg",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS=str(args.threads),
               MKL_NUM_THREADS=str(args.threads))
    if args.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = args.gpu
    executable = getattr(args, f"{stage}_python")
    if "/" in executable:
        env["PATH"] = os.pathsep.join((str(Path(executable).parent), env.get("PATH", "")))
    if args.cuda_home:
        root = Path(args.cuda_home)
        env["CUDA_HOME"] = str(root)
        env["PATH"] = os.pathsep.join((str(root / "bin"), env.get("PATH", "")))
        env["LD_LIBRARY_PATH"] = os.pathsep.join((str(root / "lib64"), env.get("LD_LIBRARY_PATH", "")))
    if args.runtime_libs:
        env["LD_LIBRARY_PATH"] = os.pathsep.join((args.runtime_libs, env.get("LD_LIBRARY_PATH", "")))
    return env
