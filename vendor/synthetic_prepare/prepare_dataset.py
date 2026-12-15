#!/usr/bin/env python3
"""Prepare the five Gaussian Sculpting scenes without using evaluation geometry."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import os

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

ROOT = Path(os.environ["PNFSURF_PREP_WORK"])
SCENES = ["chair", "drums", "ficus", "hotdog", "lego", "materials", "mic", "ship"]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def camera(c2w, focal):
    c2w = np.asarray(c2w, dtype=np.float64)
    assert c2w.shape == (4, 4) and np.isfinite(c2w).all()
    assert np.allclose(c2w[3], [0, 0, 0, 1], atol=1e-6)
    assert np.allclose(c2w[:3, :3].T @ c2w[:3, :3], np.eye(3), atol=3e-6)
    assert np.linalg.det(c2w[:3, :3]) > 0.99999
    opencv_c2w = c2w.copy()
    opencv_c2w[:3, 1:3] *= -1
    w2c = np.linalg.inv(opencv_c2w)
    # NeRF transforms contain small float32 rotation errors. Normalize the
    # rotation for COLMAP serialization and measure the resulting discrepancy.
    xyzw = Rotation.from_matrix(w2c[:3, :3]).as_quat()
    qvec = xyzw[[3, 0, 1, 2]]
    serialized_rotation = Rotation.from_quat(xyzw).as_matrix()
    test_cv = np.array([[.1, .2, 1.], [-.3, .4, 2.], [.5, -.7, 3.], [0, 0, 1.]])
    world = test_cv @ opencv_c2w[:3, :3].T + opencv_c2w[:3, 3]
    restored = world @ serialized_rotation.T + w2c[:3, 3]
    uv_expected = focal * test_cv[:, :2] / test_cv[:, 2:] + 400
    uv_serialized = focal * restored[:, :2] / restored[:, 2:] + 400
    error = float(np.max(np.abs(uv_expected - uv_serialized)))
    assert error < .01, error
    return {
        "opengl_c2w": c2w.tolist(), "opencv_w2c": w2c.tolist(),
        "colmap_qw_qx_qy_qz": qvec.tolist(), "colmap_t": w2c[:3, 3].tolist(),
        "roundtrip_max_pixel_error": error,
    }


def prepare_scene(scene, raw_root):
    source = raw_root / scene
    output = ROOT / "prepared" / scene
    train_only = output / "train_only"
    evaluation = output / "evaluation"
    records, source_files, derived_files, split_counts = [], [], [], {}
    max_error = 0.
    focal_values = []
    for split, count in [("train", 100), ("val", 100), ("test", 200)]:
        transform_file = source / f"transforms_{split}.json"
        transforms = json.loads(transform_file.read_text())
        source_files.append({"path": str(transform_file.relative_to(raw_root)), "sha256": sha256(transform_file)})
        assert len(transforms["frames"]) == count, (scene, split, len(transforms["frames"]))
        split_counts[split] = count
        focal = 400 / math.tan(float(transforms["camera_angle_x"]) / 2)
        focal_values.append(focal)
        names = set()
        for index, frame in enumerate(transforms["frames"]):
            relative = Path(frame["file_path"])
            if not relative.suffix:
                relative = relative.with_suffix(".png")
            assert not relative.is_absolute() and ".." not in relative.parts
            assert relative.parts[0] == split, relative
            assert str(relative) not in names
            names.add(str(relative))
            image_path = source / relative
            with Image.open(image_path) as im:
                im.load()
                assert im.size == (800, 800) and im.mode == "RGBA", (image_path, im.size, im.mode)
                rgba = np.array(im, dtype=np.uint8)
            source_files.append({"path": str(image_path.relative_to(raw_root)), "sha256": sha256(image_path)})
            cam = camera(frame["transform_matrix"], focal)
            max_error = max(max_error, cam["roundtrip_max_pixel_error"])
            record = {"split": split, "index": index, "source_image": str(image_path),
                      "unique_name": f"{split}_{relative.stem}.png", "width": 800, "height": 800,
                      "fx": focal, "fy": focal, "cx": 400., "cy": 400., **cam}
            # Validation views remain only in the immutable original data.
            # The initializer directory contains training views only.
            if split in {"train", "test"}:
                destination = train_only if split == "train" else evaluation
                rgb_path = destination / "images" / record["unique_name"]
                mask_path = destination / "masks" / record["unique_name"]
                rgb_path.parent.mkdir(parents=True, exist_ok=True)
                mask_path.parent.mkdir(parents=True, exist_ok=True)
                normalized = rgba.astype(np.float64) / 255.
                rgb = (normalized[:, :, :3] * normalized[:, :, 3:4] +
                       1. - normalized[:, :, 3:4])
                Image.fromarray((rgb * 255).astype(np.uint8), "RGB").save(rgb_path)
                Image.fromarray(rgba[:, :, 3], "L").save(mask_path)
                for path in [rgb_path, mask_path]:
                    derived_files.append({"path": str(path.relative_to(ROOT)), "sha256": sha256(path)})
                record.update(rgb_white=str(rgb_path), alpha_mask=str(mask_path))
            records.append(record)
        print(f"{scene}: {split} {count} images validated", flush=True)
    assert max(focal_values) - min(focal_values) < 1e-9
    model = train_only / "sparse" / "0"
    model.mkdir(parents=True, exist_ok=True)
    focal = focal_values[0]
    (model / "cameras.txt").write_text(f"# Fixed public cameras; TRAINING ONLY\n1 PINHOLE 800 800 {focal:.17g} {focal:.17g} 400 400\n")
    lines = ["# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME; empty POINTS2D\n"]
    for r in records:
        if r["split"] == "train":
            values = r["colmap_qw_qx_qy_qz"] + r["colmap_t"]
            lines.append(f"{r['index'] + 1} " + " ".join(f"{x:.17g}" for x in values) +
                         f" 1 {r['unique_name']}\n\n")
    (model / "images.txt").write_text("".join(lines))
    (model / "points3D.txt").write_text("# Camera-only model. No triangulated or DA3 points have been generated.\n")
    write_json(output / "cameras_all_splits.json", records)
    write_json(train_only / "cameras_train.json", [r for r in records if r["split"] == "train"])
    write_json(evaluation / "cameras_test.json", [r for r in records if r["split"] == "test"])
    write_json(output / "split_policy.json", {
        "train_count": 100, "test_count": 200, "val_count": 100,
        "initializer_input": str(train_only), "initializer_uses_test_or_val": False,
        "evaluation_input": str(evaluation), "raw_blender_input": str(source),
        "native_blender_loader_requires_eval_flag": True,
        "colmap_model": "fixed public training cameras only, empty points3D",
        "initialization_ready": False, "da3_prior_ready": False,
        "world_scale": 1., "gt_used": False,
    })
    write_json(ROOT / "manifests" / f"{scene}.json", {
        "scene": scene, "counts": split_counts, "source_files": source_files,
        "derived_files": derived_files, "max_camera_pixel_error": max_error,
    })
    return {"scene": scene, "counts": split_counts, "max_camera_pixel_error": max_error,
            "raw": str(source), "prepared": str(output), "data_ready": True,
            "da3_prior_ready": False, "full_gt_mesh_ready": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--scene", choices=SCENES, required=True)
    args = parser.parse_args()
    prepare_scene(args.scene, args.raw_root)


if __name__ == "__main__":
    main()
