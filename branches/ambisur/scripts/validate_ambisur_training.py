"""Bounded real training across bootstrap, AMR and PNF schedule boundaries.

This fixture uses synthetic observations and an injected deterministic depth
predictor solely for execution testing. Counter jumps are explicitly diagnostic;
no accuracy or full-training result is produced.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import numpy as np
    import torch
    from PIL import Image
    from scripts.initialization import prepare
    from scripts.initialization_io import colmap, write_model

    target = ROOT / "validation/training"
    target.mkdir(parents=True, exist_ok=True)
    source, prepared = target / "input", target / "prepared"
    if not prepared.exists():
        (source / "images").mkdir(parents=True)
        xy = np.array([(x, y) for y in np.linspace(-.5, .5, 8)
                       for x in np.linspace(-.5, .5, 8)], dtype=np.float64)
        xyz = np.column_stack((xy, np.full(64, 2.)))
        camera = colmap.Camera(1, "PINHOLE", 64, 64, np.array([24., 24., 32., 32.]))
        images = {}
        for i, center in enumerate([-1.5, -.5, .5, 1.5]):
            name = f"{i:03d}.png"
            pixels = xy.copy()
            pixels[:, 0] -= center
            pixels = pixels * 12 + 32
            yy, xx = np.mgrid[:64, :64]
            rgb = np.stack((100 + xx, 100 + yy, np.full_like(xx, 130)), -1).astype(np.uint8)
            Image.fromarray(rgb).save(source / "images" / name)
            images[i + 1] = colmap.Image(i + 1, np.array([1., 0., 0., 0.]),
                np.array([-center, 0., 0.]), 1, name, pixels, np.arange(1, 65, dtype=np.int64))
        points = [dict(id=i + 1, xyz=p, rgb=[130, 130, 130], error=.1,
                      track=np.array([[j, i] for j in images], dtype=np.int32))
                  for i, p in enumerate(xyz)]
        write_model(source / "sparse", {1: camera}, images, points)
        def predict(paths, extrinsics, intrinsics):
            return SimpleNamespace(depth=np.full((len(paths), 64, 64), 2., dtype=np.float32),
                conf=np.ones((len(paths), 64, 64), dtype=np.float32), intrinsics=intrinsics,
                processed_images=np.full((len(paths), 64, 64, 3), 130, dtype=np.uint8))
        options = SimpleNamespace(source=source, output=prepared, split="all", max_points=73,
            chunk_size=4, seed=42, confidence_percentile=20., model_path=None,
            model_repo="diagnostic/depth_fixture", model_revision="diagnostic",
            device="cpu", run_colmap=False, colmap_command="colmap", resume=False,
            plan=False, check=False)
        prepare(options, predictor=predict)
    metadata = json.loads((prepared / "initialization.json").read_text())
    method = json.loads((ROOT / "configs/method.json").read_text())
    env = dict(os.environ, **method["runtime_environment"])
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = str(ROOT)
    common = [sys.executable, str(ROOT / "train.py"), "--method_config", str(ROOT / "configs/method.json"),
        "-s", str(prepared), "--ambi_prior", "--ambi_prior_seed", "--ambi_prior_full_seed",
        "--ambi_prior_ply", str(prepared / "seed.ply"), "--ambi_prior_scale", str(metadata["prior_depth_scale"]),
        "--resolution", "1", "--data_device", "cpu", "--ncc_scale", ".5"]
    records = []
    for name, first in [("bootstrap100", 0), ("ambisur100", 6999), ("pnf100", 14999)]:
        output = target / name
        end = first + 100
        command = common + ["-m", str(output), "--test_iterations", str(end), "--save_iterations", str(end),
                            "--checkpoint_iterations", str(end)]
        if first:
            checkpoint = target / f"diagnostic_counter{first}.pth"
            payload = torch.load(target / "bootstrap100/chkpnt100.pth", map_location="cpu")
            payload["iteration"] = first
            torch.save(payload, checkpoint)
            command.extend(["--start_checkpoint", str(checkpoint)])
        log = target / (name + ".log")
        if not (output / "runtime_probe.done.json").exists():
            with log.open("w") as stream:
                subprocess.run(command, cwd=ROOT, env=dict(env, PNFSURF_RUN_RUNTIME_PROBE_STOP=str(end)),
                               stdout=stream, stderr=subprocess.STDOUT, check=True)
        identity = json.loads((output / "method_identity.json").read_text())
        assert identity["backbone"] == "ambisur"
        report = json.loads((output / "runtime_probe.done.json").read_text())
        assert report["last_iteration"] == end
        if first:
            text = log.read_text().replace("\r", "\n")
            assert "AmbiDepth=" in text and "AmbiAMR=" in text
            execution = json.loads((output / 'backbone_execution.json').read_text())
            assert execution['metric_depth_steps'] == 100
            assert execution['amorphous_regularizer_steps'] >= 99
            assert execution['native_ray_color_steps'] == (100 if name == 'ambisur100' else 1)
            report['ambisur_execution'] = execution
        if name == "pnf100":
            stats = json.loads((output / "pnfsurf_stats.json").read_text())
            assert len(stats["refresh_records"]) >= 100
            assert all(row["solver"]["converged"] for row in stats["refresh_records"])
            report["pnf_updates"] = len(stats["refresh_records"])
        records.append(dict(name=name, counter_jump=first or None, report=report))
        print("PASSED", name, flush=True)
    result = dict(passed=True, benchmark_result=False, initialization_points=metadata["seed_points"],
                  real_training_steps=300, configured_training_steps=30000, stages=records)
    (ROOT / "validation/training_validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
