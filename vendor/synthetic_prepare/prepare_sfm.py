#!/usr/bin/env python3
"""CPU-only triangulation at the public, fixed training cameras."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess

import numpy as np
from scipy.spatial.transform import Rotation

from prepare_dataset import ROOT, SCENES, sha256, write_json
import json

COLMAP = os.environ.get("PNFSURF_COLMAP", "colmap")


def run_stage(scene, stage, command):
    receipt = ROOT / "state" / "sfm" / scene / (stage + ".done.json")
    if receipt.exists():
        old = json.loads(receipt.read_text())
        if old["command"] != command:
            raise ValueError(f"Changed command for completed {scene}/{stage}")
        return
    log = ROOT / "logs" / f"sfm_{scene}_{stage}.log"
    write_json(receipt.with_name(stage + ".command.json"), {"command": command})
    started = datetime.now().astimezone().isoformat()
    environment = dict(os.environ, OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", QT_QPA_PLATFORM="offscreen")
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as f:
        subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, env=environment, check=True)
    write_json(receipt, {"command": command, "started_at": started,
                         "completed_at": datetime.now().astimezone().isoformat(), "log": str(log)})


def process(scene):
    base = ROOT / "prepared" / scene
    records = json.loads((base / "train_only" / "cameras_train.json").read_text())
    assert len(records) == 100
    database = base / "sfm" / "database.db"
    database.parent.mkdir(parents=True, exist_ok=True)
    images = base / "train_only" / "images"
    actual_names = {p.name for p in images.glob("*.png")}
    assert actual_names == {r["unique_name"] for r in records}
    focal = records[0]["fx"]
    run_stage(scene, "features", [COLMAP, "feature_extractor", "--database_path", str(database),
        "--image_path", str(images), "--ImageReader.single_camera", "1",
        "--ImageReader.camera_model", "PINHOLE", "--ImageReader.camera_params", f"{focal:.17g},{focal:.17g},400,400",
        "--SiftExtraction.use_gpu", "0", "--SiftExtraction.num_threads", "4",
        "--SiftExtraction.max_image_size", "800", "--random_seed", "0"])
    # Known camera distance chooses overlapping views, without inspecting GT.
    centers = np.array([r["opengl_c2w"] for r in records])[:, :3, 3]
    distances = np.linalg.norm(centers[:, None] - centers[None], axis=-1)
    pairs = set()
    for i in range(100):
        for j in np.argsort(distances[i])[1:21]:
            pairs.add(tuple(sorted((records[i]["unique_name"], records[int(j)]["unique_name"]))))
    pair_list = base / "sfm" / "pairs.txt"
    pair_list.write_text("".join(f"{a} {b}\n" for a, b in sorted(pairs)))
    run_stage(scene, "matches", [COLMAP, "matches_importer", "--database_path", str(database),
        "--match_list_path", str(pair_list), "--match_type", "pairs",
        "--SiftMatching.use_gpu", "0", "--SiftMatching.num_threads", "4", "--random_seed", "0"])
    with sqlite3.connect(database) as connection:
        mapping = dict(connection.execute("SELECT name,image_id FROM images"))
        camera_rows = list(connection.execute("SELECT camera_id,model,width,height,params FROM cameras"))
    assert set(mapping) == actual_names
    assert len(camera_rows) == 1 and camera_rows[0][:4] == (1, 1, 800, 800)
    assert np.allclose(np.frombuffer(camera_rows[0][4], dtype=np.float64), [focal, focal, 400, 400], atol=1e-12)
    model = base / "sfm" / "fixed_model"
    model.mkdir(exist_ok=True)
    shutil.copy2(base / "train_only/sparse/0/cameras.txt", model / "cameras.txt")
    lines = []
    for r in records:
        values = r["colmap_qw_qx_qy_qz"] + r["colmap_t"]
        lines.append(f"{mapping[r['unique_name']]} " + " ".join(f"{x:.17g}" for x in values) + f" 1 {r['unique_name']}\n\n")
    (model / "images.txt").write_text("".join(lines))
    (model / "points3D.txt").write_text("# No input points\n")
    triangulated = base / "sfm" / "triangulated"
    triangulated.mkdir(exist_ok=True)
    run_stage(scene, "triangulate", [COLMAP, "point_triangulator", "--database_path", str(database),
        "--image_path", str(images), "--input_path", str(model), "--output_path", str(triangulated),
        "--refine_intrinsics", "0", "--Mapper.fix_existing_images", "1",
        "--Mapper.ba_refine_focal_length", "0", "--Mapper.ba_refine_principal_point", "0",
        "--Mapper.ba_refine_extra_params", "0", "--Mapper.num_threads", "4", "--random_seed", "0"])
    text_model = base / "sfm" / "verified_text"
    text_model.mkdir(exist_ok=True)
    run_stage(scene, "export_text", [COLMAP, "model_converter", "--input_path", str(triangulated),
        "--output_path", str(text_model), "--output_type", "TXT"])
    lines = [l for l in (text_model / "images.txt").read_text().splitlines() if not l.startswith("#")]
    observed = {}
    for k in range(0, len(lines), 2):
        fields = lines[k].split()
        observed[fields[9]] = np.array([float(v) for v in fields[1:8]])
    assert set(observed) == actual_names
    max_delta = 0.
    for r in records:
        v = observed[r["unique_name"]]
        q = np.array(r["colmap_qw_qx_qy_qz"])
        max_delta = max(max_delta, float(np.max(np.abs(v[4:] - r["colmap_t"]))),
                        float(min(np.max(np.abs(v[:4] - q)), np.max(np.abs(v[:4] + q)))))
    assert max_delta < 1e-8, ("Fixed cameras changed", max_delta)
    point_lines = [l.split() for l in (text_model / "points3D.txt").read_text().splitlines() if l and not l.startswith("#")]
    eligible = [p for p in point_lines if float(p[7]) <= 2 and (len(p) - 8) // 2 >= 3]
    observation_count = sum((len(p) - 8) // 2 for p in eligible)
    assert observation_count >= 50, (scene, "Insufficient depth-scale observations", observation_count)
    # Public test cameras are attached only after train-only triangulation.
    # There are no test feature observations or test 3D point associations.
    ready = base / "model_input"
    (ready / "images").mkdir(parents=True, exist_ok=True)
    (ready / "sparse/0").mkdir(parents=True, exist_ok=True)
    all_records = json.loads((base / "cameras_all_splits.json").read_text())
    for r in all_records:
        if r["split"] in {"train", "test"}:
            link = ready / "images" / r["unique_name"]
            if not link.exists():
                link.symlink_to(r["rgb_white"])
    shutil.copy2(text_model / "cameras.txt", ready / "sparse/0/cameras.txt")
    shutil.copy2(text_model / "points3D.txt", ready / "sparse/0/points3D.txt")
    combined = (text_model / "images.txt").read_text()
    next_id = max(mapping.values()) + 1
    for r in all_records:
        if r["split"] == "test":
            values = r["colmap_qw_qx_qy_qz"] + r["colmap_t"]
            combined += f"{next_id} " + " ".join(f"{x:.17g}" for x in values) + f" 1 {r['unique_name']}\n\n"
            next_id += 1
    (ready / "sparse/0/images.txt").write_text(combined)
    write_json(ready / "split.json", {
        "train": [Path(r["unique_name"]).stem for r in all_records if r["split"] == "train"],
        "test": [Path(r["unique_name"]).stem for r in all_records if r["split"] == "test"],
    })
    write_json(ROOT / "state/sfm" / scene / "ready.json", {
        "scene": scene, "training_images": 100, "test_images_in_database": 0,
        "validation_images_in_database": 0, "matching_pairs": len(pairs),
        "all_points": len(point_lines), "quality_points_error_le2_track_ge3": len(eligible),
        "quality_point_observations": observation_count, "max_fixed_camera_delta": max_delta,
        "source": "fixed public poses, train RGB features and triangulation only",
        "sfm_ready": True, "da3_ready": False, "gpu_used": False,
        "model_input": str(ready),
        "model_hashes": {p.name: sha256(p) for p in (ready / "sparse/0").glob("*.txt")},
        "seed_policy": "COLMAP supports depth calibration; PNFSurf-AmbiSuR seeds must be DA3-only",
    })
    print(f"{scene}: fixed-camera SfM ready, {len(eligible)} quality points, {observation_count} observations", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", nargs="+", choices=SCENES, default=["lego", "chair", "hotdog", "drums", "mic"])
    args = parser.parse_args()
    for scene in args.scenes:
        process(scene)


if __name__ == "__main__":
    main()
