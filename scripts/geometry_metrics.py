"""Evaluate the exported PLY with the corresponding geometry protocol."""

import argparse
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory

from scripts.common import ROOT, read, write


def dtu_metrics(mesh, raw, gt, scan, output):
    import multiprocessing as mp
    from functools import partial
    import numpy as np
    import trimesh

    transformed = output / "mesh_dtu_mm.ply"
    # AmbiSuR's cull_scan in the confirmed mask_cull=False mode applies only
    # this scale and translation. It does not project into any image masks.
    with np.load(raw / "cameras.npz") as cameras:
        scale = cameras["scale_mat_0"].astype(np.float32)
    surface = trimesh.load(mesh)
    surface.vertices = surface.vertices * scale[0, 0] + scale[:3, 3][None]
    surface.export(transformed)
    raw_script = ROOT / "vendor/dtu/eval.py"
    sys.argv = [str(raw_script), "--data", str(transformed), "--scan", str(scan), "--mode", "mesh",
                "--dataset_dir", str(gt), "--vis_out_dir", str(output)]
    # Keep the official metric and sampling logic, with a bounded CPU pool.
    mp.Pool = partial(mp.Pool, min(int(os.environ.get("OMP_NUM_THREADS", "8")), 8))
    runpy.run_path(str(raw_script), run_name="__main__")
    results = read(output / "results.json")
    return {"CD_mm": results["overall"]}


def synthetic_metrics(mesh, gt):
    sys.path.insert(0, str(ROOT / "vendor/synthetic"))
    from evaluate_occupancy import evaluate

    result = evaluate(mesh, gt, 100000, 0)
    return {"CD_L1_x100": result["cd_l1_times_100"], "NC_pct": 100 * result["metrics"]["normals"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Path for the final metrics JSON.")
    args = parser.parse_args()
    job = read(args.job)
    profile = job["profile"]
    if profile["dataset"] == "dtu":
        with TemporaryDirectory(prefix="dtu-eval-", dir=args.job.parent) as scratch:
            metrics = dtu_metrics(args.mesh, Path(job["dtu_reference"]), Path(job["geometry_gt"]),
                                  int(profile["scene"][4:]), Path(scratch))
    else:
        metrics = synthetic_metrics(args.mesh, job["geometry_gt"])
    write(args.output, metrics)


if __name__ == "__main__":
    main()
