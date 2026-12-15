import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import indoor_data, indoor_run
from scripts.common import ROOT, digest, read, write


def cli(*args):
    return subprocess.run([sys.executable, "-B", str(ROOT / "run.py"), *args],
                          cwd=ROOT, text=True, capture_output=True, check=True).stdout.splitlines()


class IndoorProtocolTest(unittest.TestCase):
    def test_all_queue_and_unchanged_existing_registries(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = str(Path(tmp) / "untouched")
            args = ("--backbone", "both", "--plan", "--output", output)
            paths = [Path(value).relative_to(output) for value in cli("--dataset", "indoor", *args)]
            self.assertEqual(len(paths), 34)
            self.assertEqual(len(set(paths)), 34)
            self.assertEqual([p.parts[2] for p in paths], ["pgsr"] * 17 + ["ambisur"] * 17)
            self.assertEqual([sum(p.parts[0] == ds for p in paths) for ds in indoor_data.DATASETS], [16, 8, 10])
            self.assertEqual(len(cli("--dataset", "indoor", "--until", "prepare", *args)), 17)
            self.assertEqual(len(cli("--dataset", "dtu", *args)), 30)
            self.assertEqual(len(cli("--dataset", "nerf_synthetic", *args)), 16)
            self.assertFalse(Path(output).exists())

    def test_registered_split_uses_colmap_names(self):
        names = [f"{i:03}.jpg" for i in range(9)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "images.bin"
            data = struct.pack("<Q", len(names))
            # Deliberately store COLMAP registrations out of lexicographic order.
            for name in reversed(names):
                data += b"\0" * 64 + name.encode() + b"\0" + struct.pack("<Q", 1) + b"\0" * 24
            path.write_bytes(data)
            files = {f"images/{name}": Path(tmp) / name for name in names + ["unused.jpg"]}
            files["sparse/images.bin"] = path
            profile = {"scene": "test", "views": 9, "train_views": 7, "test_views": 2}
            split = indoor_data.split_scene(profile, files)
            self.assertEqual(split, {"train": [f"{i:03}" for i in range(1, 8)], "test": ["000", "008"]})
            path.write_bytes(data[:-1])
            with self.assertRaises(ValueError):
                indoor_data.split_scene(profile, files)

    def test_indoor_component_limit_with_boundary_ties(self):
        try:
            import open3d as o3d
        except ImportError:
            self.skipTest("Install the geometry environment to exercise mesh filtering")
        from indoor_backend.mesh_postprocess import post_process_mesh

        # Every sphere has the same number of faces. The component limit must still apply.
        unit = o3d.geometry.TriangleMesh.create_sphere(radius=1, resolution=5)
        mesh = o3d.geometry.TriangleMesh()
        for index in range(105):
            unit.translate((3, 0, 0))
            mesh += unit
        # A smaller tetrahedron exercises the independent fragment threshold.
        mesh += o3d.geometry.TriangleMesh.create_tetrahedron().translate((-3, 0, 0))
        retained = post_process_mesh(mesh)
        _, sizes, _ = retained.cluster_connected_triangles()
        self.assertEqual(len(sizes), 100)
        self.assertEqual(set(sizes), {len(unit.triangles)})

    def test_both_backbones_score_and_publish_the_same_repaired_mesh(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)
            pack = dict(files={}, input_sha256={}, gt={}, gt_sha256={}, split=dict(train=["1", "2", "3"], test=["0"]))
            args = SimpleNamespace(output=target / "results", until="all", resume=False, paper_metrics=True,
                                   threads=8, train_python=sys.executable, da3_python=sys.executable,
                                   geometry_python=sys.executable, da3_model=target / "weights", gpu=None,
                                   cuda_home=None, runtime_libs=None)
            sequence = []

            def mock_stage(name, argv, base, env, min_gib):
                sequence.append(name)
                argv = list(map(str, argv))
                if name == "exposure":
                    write(Path(argv[-1]), {"enabled": False, "GT_used": False, "test_images_read": False,
                                          "identity": {"training_views": pack["split"]["train"]}})
                elif name == "initialize_chunk110":
                    prepared = Path(argv[argv.index("--output") + 1])
                    write(prepared / "split.json", pack["split"])
                    (prepared / "seed.ply").write_text("seed")
                    write(prepared / "initialization.json", {"seed_mode": "merged", "seed_sha256": digest(prepared / "seed.ply"),
                                                            "train_images": ["1.jpg", "2.jpg", "3.jpg"]})
                    write(prepared / ".initialization/complete.json", {})
                elif name == "train":
                    model = Path(argv[argv.index("--output") + 1])
                    (model / indoor_run.PLY).parent.mkdir(parents=True, exist_ok=True)
                    for f in ("cfg_args", "chkpnt30000.pth", indoor_run.PLY):
                        (model / f).write_text("model")
                elif name == "evaluation_setup":
                    write(Path(argv[-1]) / "model/cfg_args", {})
                elif name == "test_render":
                    test = Path(argv[argv.index("-m") + 1]) / "test/ours_30000"
                    for kind, suffix in indoor_run.TEST_FILES.items():
                        (test / kind).mkdir(parents=True)
                        (test / kind / ("0" + suffix)).write_text("render")
                elif name == "mesh":
                    self.assertEqual(argv[argv.index("--num_cluster") + 1], "100")
                    mesh = Path(argv[argv.index("-m") + 1]) / "mesh"
                    mesh.mkdir(parents=True)
                    (mesh / "tsdf_fusion.ply").write_text("raw")
                    (mesh / "tsdf_fusion_repaired.ply").write_text("repaired")
                elif name == "metrics_repaired":
                    self.assertNotIn("--skip_render", argv)
                    self.assertEqual(argv[argv.index("--eval_seed") + 1], "0")
                    self.assertEqual(argv[argv.index("--mesh_sample") + 1], "200000")
                    self.assertEqual(argv[argv.index("--fscore_thresh") + 1], "0.05")
                    self.assertEqual(argv[argv.index("--maskmesh_thresh") + 1], "1.1")
                    self.assertEqual(env["PNFSURF_RUN_INDOOR_CULL_VIEWS"], "train")
                    mesh = Path(argv[argv.index("--surface_mesh") + 1])
                    self.assertEqual(mesh.read_text(), "repaired")
                    native = Path(argv[argv.index("-m") + 1]) / "mesh/tsdf_fusion_repaired.ply"
                    self.assertTrue(mesh.samefile(native))
                    corrected = mesh.with_name("corrected.ply")
                    corrected.write_text("aligned and culled")
                    corrected.replace(mesh)
                    if sequence.count(name) == 1:
                        raise subprocess.CalledProcessError(1, argv)
                    value = {"PSNR": 30.0, "SSIM": 0.95, "LPIPS": 0.1}
                    report = {"surface": dict(chamfer_distance=2.5, fscore=82, normal_average=91),
                              "render": dict(value, num_views=1, per_view={"0.png": value})}
                    write(Path(argv[argv.index("--output") + 1]), report)
                elif name != "validate_checkpoint":
                    self.fail(f"Unexpected stage {name}")

            pack["gt"] = {k: target / k for k in ("mesh.ply", "align_params.npz")}
            profiles = indoor_data.profile_set("replica", ("pgsr", "ambisur"), ("office0",))
            with patch.object(indoor_run, "run_stage", side_effect=mock_stage):
                with self.assertRaises(subprocess.CalledProcessError):
                    indoor_run.run_one(args, *profiles[0], pack, "test-code", {})
                _, first_job, first_output = indoor_run.work_paths(args.output, profiles[0][0])
                self.assertFalse(first_output.exists())
                self.assertFalse((first_job / "quality_metrics_repaired.json").exists())
                self.assertFalse((first_job / "metrics_repaired.done.json").exists())
                (first_job / "evaluation/model/mesh/tsdf_fusion.ply").unlink()
                args.resume = True
                for entry in profiles:
                    indoor_run.run_one(args, *entry, pack, "test-code", {})
                before_resume = list(sequence)
                for entry in profiles:
                    indoor_run.run_one(args, *entry, pack, "test-code", {})
                self.assertEqual(sequence, before_resume)
            self.assertEqual(sequence.count("initialize_chunk110"), 1)
            self.assertEqual(sequence.count("train"), 2)
            self.assertEqual(sequence.count("metrics_repaired"), 3)  # One failure, then one success per branch.
            expected = {"PSNR": 30.0, "SSIM": 0.95, "LPIPS": 0.1, "CD_cm": 2.5, "Fscore_percent": 82, "NC_percent": 91}
            for p, _, _ in profiles:
                _, job, output = indoor_run.work_paths(args.output, p)
                self.assertEqual({path.name for path in output.iterdir()}, {"metrics.json", "mesh.ply"})
                self.assertEqual(read(output / "metrics.json"), expected)
                self.assertEqual((output / "mesh.ply").read_text(), "repaired")
                evaluation = job / "evaluation"
                if p["backbone"] == "ambisur":
                    self.assertEqual((evaluation / "model/mesh/tsdf_fusion.ply").read_text(), "raw")
                self.assertTrue((evaluation / "model/test/ours_30000/renders_normal/0.jpg").is_file())
                self.assertEqual(list(job.glob("metrics_repaired_*")), [])
            indoor_run.summarize(args.output, ("pgsr", "ambisur"))
            self.assertFalse((args.output / "indoor_summary.json").exists())
            summary = read(args.output / ".work/indoor_summary.json")
            self.assertEqual(summary["backbones"]["pgsr"]["completed"], 1)
            self.assertFalse(summary["backbones"]["ambisur"]["dataset_means"]["replica"]["complete"])
            self.assertEqual(summary["backbones"]["pgsr"]["dataset_means"]["replica"]["metrics"], expected)

            # Reject historical reports and reports whose published mesh has been replaced.
            write(first_job / "reference.json", {"protocol_sha256": "earlier-protocol"})
            _, _, second_output = indoor_run.work_paths(args.output, profiles[1][0])
            (second_output / "mesh.ply").write_text("different mesh")
            indoor_run.summarize(args.output, ("pgsr", "ambisur"))
            groups = read(args.output / ".work/indoor_summary.json")["backbones"]
            self.assertEqual([groups[branch]["completed"] for branch in ("pgsr", "ambisur")], [0, 0])


if __name__ == "__main__":
    unittest.main()
