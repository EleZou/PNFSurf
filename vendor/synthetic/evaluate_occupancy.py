#!/usr/bin/env python3
"""Whole-mesh evaluation using the original Occupancy Networks CD functions."""
import argparse
import ast
import logging
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from prepare_dataset import ROOT, sha256, write_json
from evaluate_geometry import load_mesh, sample_surface, triangle_quality

UPSTREAM_COMMIT = "406f79468fb8b57b3e76816aaa73b1915c53ad22"
SOURCE = ROOT / "references" / "occupancy_networks_eval.py"
SOURCE_SHA256 = "b080c9c56dd0414fd6102b8ba1e6704f3dbdde474c26af9f222e64aa87fb117a"


def official_evaluator():
    if sha256(SOURCE) != SOURCE_SHA256:
        raise ValueError("Occupancy Networks source changed")
    module = ast.parse(SOURCE.read_text())
    selected = []
    for node in module.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id.startswith("EMPTY_PCL_DICT") for t in node.targets):
            selected.append(node)
        elif isinstance(node, ast.ClassDef) and node.name == "MeshEvaluator":
            node.body = [f for f in node.body if isinstance(f, ast.FunctionDef) and f.name in {"__init__", "eval_pointcloud"}]
            selected.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name == "distance_p2p":
            selected.append(node)
    namespace = {"np": np, "KDTree": cKDTree, "logger": logging.getLogger(__name__)}
    exec(compile(ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[])), str(SOURCE), "exec"), namespace)
    return namespace["MeshEvaluator"]()


def evaluate(prediction, reference, samples=100_000, seed=0):
    mesh, mesh_info = load_mesh(prediction)
    gt, gt_info = load_mesh(reference)
    p, pn = sample_surface(mesh, samples, seed)
    g, gn = sample_surface(gt, samples, seed + 1)
    # The upstream mesh evaluator converts predicted samples to float32.
    metrics = official_evaluator().eval_pointcloud(p.astype(np.float32), g.astype(np.float32),
                                                  pn.astype(np.float32), gn.astype(np.float32))
    return {
        "protocol": "occupancy_networks_whole_mesh_v1",
        "source": {"repository": "https://github.com/autonomousvision/occupancy_networks",
                   "commit": UPSTREAM_COMMIT, "file": "im2mesh/eval.py", "sha256": SOURCE_SHA256,
                   "unchanged_function_bodies": ["MeshEvaluator.eval_pointcloud", "distance_p2p"],
                   "adapter_changes": ["exact KDTree backend replaced by scipy.spatial.cKDTree",
                                       "uniform area mesh sampling uses deterministic numpy.PCG64",
                                       "reference samples use the full mesh and are also converted to float32",
                                       "IoU omitted: requires reference occupancy labels; unrelated to CD"]},
        "sampling": {"count_per_mesh": samples, "pred_seed": seed, "reference_seed": seed + 1,
                     "distribution": "uniform triangle surface area, complete mesh"},
        "coordinates": "original dataset coordinates; no ICP, independent scaling or visibility crop",
        "prediction": {"path": str(Path(prediction).resolve()), "sha256": sha256(prediction), **mesh_info},
        "reference": {"path": str(Path(reference).resolve()), "sha256": sha256(reference), **gt_info},
        "metrics": {k: float(v) for k, v in metrics.items()},
        "cd_l1_times_100": float(metrics["chamfer-L1"]) * 100,
        "mesh_quality": triangle_quality(mesh),
        "sculpting_exact_numerical_protocol_match": False,
        "reason": "Sculpting sampling count, aggregation and GT asset revision were not published in the paper",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    result = evaluate(args.prediction, args.reference, args.samples, args.seed)
    write_json(args.output, result)
    print(result["metrics"])


if __name__ == "__main__":
    main()
