"""Check the released scene recipes without loading CUDA or training data."""

import argparse
import json
from pathlib import Path
import runpy
import unittest


ROOT = Path(__file__).resolve().parents[1]
BACKENDS = ("branches/pgsr", "branches/ambisur", "indoor_backend")
SCHEDULE = dict(
    iterations=30_000, densify_until_iter=15_000,
    lambda_dssim=0.2, scale_loss_weight=100, single_view_weight=0.015,
    multi_view_ncc_weight=0.15, multi_view_geo_weight=0.03,
    single_view_weight_from_iter=7_000, multi_view_weight_from_iter=7_000,
    pnfsurf_start_iter=15_000, pnfsurf_coupling_start_iter=15_000,
    pnfsurf_projective_start_iter=15_000, pnfsurf_field_update_interval=1,
    pnfsurf_graph_k=16, pnfsurf_topology_position_threshold=0.25,
    pnfsurf_topology_max_interval=100, pnfsurf_axis_ramp_iters=5_000,
    pnfsurf_lambda_axis=0.05, pnfsurf_lambda_tan=0.01,
    pnfsurf_lambda_sv_proj=0.1, pnfsurf_lambda_mv_proj=0.05,
    pnfsurf_solver_max_steps=200, pnfsurf_realtime_solver_steps=200,
    pnfsurf_solver_tol=1e-4,
)
AMBISUR = dict(
    ambisur_trunc_sigma=2.0, ambisur_depth_weight=0.1,
    ambisur_depth_from_iter=1_000, ambisur_unc_weight=0.1,
    ambisur_unc_decay=1.0, ambisur_unc_from_iter=7_000,
    ambisur_ray_color_lambda=1e-5, ambisur_ray_from_iter=5_000,
)


class TrainingSettings(unittest.TestCase):
    def check_values(self, actual, expected):
        for key, value in expected.items():
            self.assertEqual(actual[key], value, key)

    def test_backend_defaults(self):
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                args = runpy.run_path(str(ROOT / backend / "arguments/__init__.py"))
                parser = argparse.ArgumentParser()
                args["ModelParams"](parser)
                args["OptimizationParams"](parser)
                defaults = vars(parser.parse_args([]))
                self.check_values(defaults, SCHEDULE)
                if backend != "branches/pgsr":
                    self.check_values(defaults, AMBISUR)

    def test_recipes(self):
        paths = list((ROOT / "configs/scenes").rglob("*.method.json"))
        self.assertTrue(paths)
        paths.extend((ROOT / "branches").glob("*/configs/method*.json"))
        for path in paths:
            with self.subTest(recipe=path.relative_to(ROOT)):
                recipe = json.loads(path.read_text(encoding="utf-8"))
                training = recipe["training"]
                self.check_values(training, SCHEDULE)
                self.assertTrue(training["pnfsurf_refresh_every_iter"])
                self.assertEqual(training["pnfsurf_lambda_img"], 0.05)
                model = recipe.get("model", {})
                if model.get("backbone") == "ambisur":
                    self.check_values({**training, **model}, AMBISUR)


if __name__ == "__main__":
    unittest.main()
