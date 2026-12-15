#!/usr/bin/env python3
"""Whole-mesh local diagnostic; its formula is NOT an official Sculpting metric."""
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import trimesh

from prepare_dataset import sha256, write_json


def load_mesh(path):
    mesh = trimesh.load(path, force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
        raise ValueError(f"Expected a nonempty triangle mesh: {path}")
    if not np.isfinite(mesh.vertices).all():
        raise ValueError(f"Nonfinite mesh coordinates: {path}")
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("Invalid face index")
    triangles = vertices[faces]
    area2 = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                    triangles[:, 2] - triangles[:, 0]), axis=1)
    good = np.isfinite(area2) & (area2 > 0)
    clean = trimesh.Trimesh(vertices=vertices, faces=faces[good], process=False)
    if not len(clean.faces):
        raise ValueError("No positive-area triangles")
    return clean, {"input_vertices": len(vertices), "input_faces": len(faces),
                   "removed_zero_area_faces": int((~good).sum()),
                   "valid_faces": int(good.sum()), "bounds": clean.bounds.tolist(),
                   "surface_area": float(clean.area)}


def sample_surface(mesh, count, seed):
    rng = np.random.default_rng(seed)
    area = np.asarray(mesh.area_faces, dtype=np.float64)
    indices = rng.choice(len(area), size=count, p=area / area.sum())
    r = rng.random((count, 2))
    s = np.sqrt(r[:, 0])
    bary = np.column_stack((1 - s, s * (1 - r[:, 1]), s * r[:, 1]))
    points = np.einsum("ni,nij->nj", bary, mesh.triangles[indices])
    return points, np.asarray(mesh.face_normals)[indices]


def stats(array):
    return {"mean": float(np.mean(array)), "min": float(np.min(array)),
            "max": float(np.max(array)),
            **{f"p{q}": float(np.percentile(array, q)) for q in [1, 5, 50, 95, 99]}}


def triangle_quality(mesh):
    tri = np.asarray(mesh.triangles, dtype=np.float64)
    # Opposite edge lengths for vertices 0, 1, 2.
    edges = np.stack((np.linalg.norm(tri[:, 1] - tri[:, 2], axis=1),
                      np.linalg.norm(tri[:, 2] - tri[:, 0], axis=1),
                      np.linalg.norm(tri[:, 0] - tri[:, 1], axis=1)), axis=1)
    angles = []
    for i in range(3):
        u = tri[:, (i + 1) % 3] - tri[:, i]
        v = tri[:, (i + 2) % 3] - tri[:, i]
        angles.append(np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v), axis=1),
                                           np.einsum("ij,ij->i", u, v))))
    angles = np.stack(angles, axis=1)
    area = np.asarray(mesh.area_faces)
    semiperimeter = edges.sum(axis=1) / 2
    inradius = area / semiperimeter
    circumradius = np.prod(edges, axis=1) / (4 * area)
    longest = edges.max(axis=1)
    shortest_altitude = 2 * area / longest
    return {
        "weighting": "uniform per valid triangle, not by surface area",
        "minimum_angle_degrees": stats(angles.min(axis=1)),
        "maximum_angle_degrees": stats(angles.max(axis=1)),
        "radius_ratio_2r_over_R": stats(2 * inradius / circumradius),
        "aspect_longest_edge_over_shortest_altitude": stats(longest / shortest_altitude),
        "sliver_fraction_min_angle_lt_5_degrees": float(np.mean(angles.min(axis=1) < 5)),
        "sliver_definition_status": "local diagnostic threshold, Sculpting threshold unverified",
    }


def evaluate(prediction, reference, samples, seed, workers):
    predicted, pred_info = load_mesh(prediction)
    gt, gt_info = load_mesh(reference)
    p, pn = sample_surface(predicted, samples, seed)
    g, gn = sample_surface(gt, samples, seed + 1)
    d2s, gi = cKDTree(g).query(p, workers=workers)
    s2d, pi = cKDTree(p).query(g, workers=workers)
    cd_l1 = float(.5 * (d2s.mean() + s2d.mean()))
    scores = {}
    for threshold in [.01, .02]:
        precision = float(np.mean(d2s < threshold))
        recall = float(np.mean(s2d < threshold))
        scores[str(threshold)] = {"precision": precision, "recall": recall,
                                 "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.}
    return {
        "protocol": "local_whole_mesh_v1_not_official_sculpting",
        "computed_at": datetime.now().astimezone().isoformat(),
        "prediction": {"path": str(Path(prediction).resolve()), "sha256": sha256(prediction), **pred_info},
        "reference": {"path": str(Path(reference).resolve()), "sha256": sha256(reference), **gt_info},
        "sampling": {"count_per_mesh": samples, "distribution": "triangle area uniform",
                     "pred_seed": seed, "gt_seed": seed + 1, "rng": "numpy.PCG64"},
        "alignment": "identity, no ICP, no independent scale normalization, no visibility culling",
        "cd_l1_bidirectional_mean": cd_l1, "cd_l1_times_100": cd_l1 * 100,
        "cd_l1_bidirectional_sum": float(d2s.mean() + s2d.mean()),
        "cd_squared_bidirectional_mean": float(.5 * (np.mean(d2s ** 2) + np.mean(s2d ** 2))),
        "d2s": stats(d2s), "s2d": stats(s2d), "fscore_original_coordinate_units": scores,
        "absolute_normal_consistency": float(.5 * (np.abs(np.einsum("ij,ij->i", pn, gn[gi])).mean() +
                                                      np.abs(np.einsum("ij,ij->i", gn, pn[pi])).mean())),
        "prediction_triangle_quality": triangle_quality(predicted),
        "reference_triangle_quality": triangle_quality(gt),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    result = evaluate(args.prediction, args.reference, args.samples, args.seed, args.workers)
    write_json(args.output, result)
    print(result["cd_l1_bidirectional_mean"])


if __name__ == "__main__":
    main()
