"""Score the native repaired indoor mesh under the release evaluation protocol."""

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

BACKEND = Path(__file__).resolve().parents[1]
PROTOCOL = BACKEND.parent / "configs/indoor_protocol.json"
RENDER_FIELDS = {key: key for key in ("PSNR", "SSIM", "LPIPS")}
SURFACE_FIELDS = {"CD_cm": "chamfer_distance", "Fscore_percent": "fscore", "NC_percent": "normal_average"}
METRIC_KEYS = (*RENDER_FIELDS, *SURFACE_FIELDS)


def indoor_component_limit():
    return json.loads(PROTOCOL.read_text())["mesh_postprocess"]["keep_clusters"]


def scene_metrics(report, test_views):
    if report.get("errors"):
        raise ValueError("Indoor evaluation is incomplete.")
    values = {}
    for section, fields in (("render", RENDER_FIELDS), ("surface", SURFACE_FIELDS)):
        for key, name in fields.items():
            value = report.get(section, {}).get(name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"Missing or nonfinite {section}/{name}.")
            values[key] = value
    rendered = report["render"]
    if (rendered["num_views"] != len(test_views)
            or {Path(name).stem for name in rendered["per_view"]} != set(test_views)):
        raise ValueError("Indoor metrics cover a different test split.")
    return values


def evaluate_repaired(*, model, source, gt, alignment, mesh, test_views, surface,
                      python, env, run, report):
    # The evaluator atomically replaces its input with aligned geometry. Give
    # it a private directory entry so the published mesh keeps its native frame.
    with TemporaryDirectory(prefix="metrics_repaired_", dir=report.parent) as folder:
        scratch = Path(folder)
        evaluated_mesh = scratch / "mesh.ply"
        candidate = scratch / "report.json"
        os.link(mesh, evaluated_mesh)
        env = dict(env, PNFSURF_RUN_INDOOR_CULL_VIEWS=surface["frustum_views"],
                   PNFSURF_RUN_INDOOR_SPLIT=str(source / "split.json"), TMPDIR=folder)
        command = [python, BACKEND / "suite/evaluate_metrics.py", "-s", source, "-m", model,
                   "--gt_mesh", gt, "--align_params", alignment, "--planargs_root", BACKEND / "evaluation_backend",
                   "--render_split", "test", "--render_method", "ours_30000", "--surface_mesh", evaluated_mesh,
                   "--output", candidate, "--mesh_sample", surface["sample_points_per_surface"],
                   "--fscore_thresh", surface["fscore_threshold_m"], "--maskmesh_thresh", surface["maskmesh_thresh"],
                   "--eval_seed", surface["sampling_seed"]]
        run(command, env)
        values = scene_metrics(json.loads(candidate.read_text()), test_views)
        candidate.replace(report)
        return values


def evaluate_branch_model(model):
    from mesh_pipeline.repair import sha

    state = model.parent / ".internal"
    identity = json.loads((state / "identity.json").read_text())
    receipt = json.loads((state / "render.done.json").read_text())
    if identity.get("indoor_protocol_sha256") != sha(PROTOCOL) or "repaired_sha256" not in receipt:
        raise ValueError("This run requires extraction under the current indoor protocol.")
    scene = identity["scene"]
    source = state / "input"
    split = json.loads((source / "split.json").read_text())
    protocol = json.loads(PROTOCOL.read_text())
    mesh = model / "mesh" / protocol["mesh_postprocess"]["final_mesh"]
    if not mesh.is_file():
        mesh = model.parent / "mesh.ply"
    if sha(mesh) != receipt["repaired_sha256"]:
        raise ValueError("The repaired mesh differs from its extraction record.")
    evaluate_repaired(model=model, source=source, gt=scene["gt_mesh"], alignment=scene["alignment"],
                      mesh=mesh, test_views=split["test"], surface=protocol["surface"], python=sys.executable,
                      env=os.environ, run=lambda cmd, env: subprocess.run(list(map(str, cmd)), env=env, check=True),
                      report=model / "quality_metrics_repaired.json")
