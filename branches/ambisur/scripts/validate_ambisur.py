"""Real CUDA checks of the combined backbone, independent of benchmark scores."""
import json
from pathlib import Path
import sys
import tempfile
from argparse import ArgumentParser
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def check():
    import numpy as np
    import torch
    from PIL import Image
    from ambisur_integration import (configure_model, prior_losses,
        isolated_amr_gradients, accumulate_amr_gradients)
    from arguments import OptimizationParams, PipelineParams
    from gaussian_renderer import render
    from scene.gaussian_model import GaussianModel
    from scene.cameras import Camera
    from utils.graphics_utils import BasicPointCloud
    from pnf_rendering import (render_observation, pack_symmetric,
        unpack_symmetric, FrozenRenderingObjective)

    torch.manual_seed(121)
    parser = ArgumentParser()
    optimization = OptimizationParams(parser)
    pipeline = PipelineParams(parser)
    args = parser.parse_args([])
    opt, pipe = optimization.extract(args), pipeline.extract(args)
    coordinates = np.linspace(-.6, .6, 8, dtype=np.float32)
    x, y = np.meshgrid(coordinates, coordinates)
    xyz = np.stack((x.ravel(), y.ravel(), np.full(64, 2., dtype=np.float32)), axis=1)
    cloud = BasicPointCloud(points=xyz, colors=np.full_like(xyz, .5), normals=np.zeros_like(xyz))
    model = GaussianModel(3)
    configure_model(model, SimpleNamespace(backbone="ambisur"))
    model.create_from_pcd(cloud, 1.)
    model.training_setup(opt)
    with torch.no_grad():
        model._scaling[:, :2] = np.log(.2)
        model._scaling[:, 2] = np.log(.02)
        model._opacity.fill_(2.)
        model._features_rest.normal_(std=.2)
    report = dict(passed=False, benchmark_result=False)
    with tempfile.TemporaryDirectory(prefix="pnfsurf_ambisur_cuda_") as tmp:
        image = Path(tmp) / "view.png"
        Image.new("RGB", (32, 32), (128, 128, 128)).save(image)
        camera = Camera(0, np.eye(3), np.zeros(3), 1., 1., 32, 32, str(image), "view", 0)
        camera.prior_depth = torch.full((32, 32), 2., device="cuda")
        camera.prior_conf = torch.ones((32, 32), device="cuda")
        bg = torch.zeros(3, device="cuda")
        # The 13-channel extension with truncation disabled reproduces PGSR's
        # existing RGB/depth and preserves the six independent PNF channels.
        model.disable_trunc = True
        expanded = render(camera, model, pipe, bg, return_projective=True, opt=opt)
        model.ambisur_enabled = False
        legacy = render(camera, model, pipe, bg, return_projective=True)
        model.ambisur_enabled = True
        parity = {}
        for key in ("render", "plane_depth", "rendered_alpha", "projective_tensor"):
            torch.testing.assert_close(expanded[key], legacy[key], atol=3e-6, rtol=3e-5)
            parity[key] = float((expanded[key] - legacy[key]).abs().max())
        model.disable_trunc = False
        truncated = render(camera, model, pipe, bg, return_projective=True, opt=opt)
        report["truncation_rgb_difference"] = float((truncated["render"] - legacy["render"]).abs().max())
        assert report["truncation_rgb_difference"] > 1e-5
        report["disabled_truncation_PGSR_parity"] = parity
        # On a constant geometry fixture, isolate native ray-color injection:
        # colors receive a nonzero update even with a zero output gradient.
        gradients = []
        from diff_plane_rasterization_pnfsurf_ambisur import GaussianRasterizer, GaussianRasterizationSettings
        settings = dict(image_height=32, image_width=32,
            tanfovx=np.tan(.5), tanfovy=np.tan(.5), bg=bg, scale_modifier=1.,
            viewmatrix=camera.world_view_transform, projmatrix=camera.full_proj_transform,
            sh_degree=0, campos=camera.camera_center, prefiltered=False,
            render_geo=False, trunc_sigma=2., disable_trunc=False, debug=False)
        for weight in (-1., 1e-3):
            colors = torch.linspace(.1, .9, len(xyz) * 3, device="cuda").reshape(-1, 3).requires_grad_()
            rasterizer = GaussianRasterizer(GaussianRasterizationSettings(ray_reg=weight, **settings))
            out = rasterizer(means3D=model.get_xyz.detach(), means2D=torch.zeros_like(model.get_xyz),
                means2D_abs=torch.zeros_like(model.get_xyz), colors_precomp=colors,
                opacities=model.get_opacity.detach(), scales=model.get_scaling.detach(),
                rotations=model.get_rotation.detach())
            (out[0].sum() * 0).backward()
            gradients.append(colors.grad.clone())
        assert float(gradients[0].abs().max()) == 0
        assert float(gradients[1].abs().max()) > 0
        report["native_ray_color_gradient_max"] = float(gradients[1].abs().max())
        # Exercise simultaneous 13-channel geometry, SH mask and optimizer.
        for _ in range(3):
            package = render(camera, model, pipe, bg, return_projective=True, opt=opt, ray_reg=-1.)
            for key in ("render", "plane_depth", "depth_normal", "projective_tensor", "rendered_unc"):
                assert bool(torch.isfinite(package[key]).all()), key
            metric, amr = prior_losses(camera, package, 1., 15001, opt)
            amr_grad = isolated_amr_gradients(amr, model, package["ambisur_selected"], package)
            ((package["render"] - .4).square().mean() + metric).backward()
            accumulate_amr_gradients(amr_grad)
            assert model._xyz.grad is not None and bool(torch.isfinite(model._xyz.grad).all())
            assert model._rotation.grad is not None and bool(torch.isfinite(model._rotation.grad).all())
            model.optimizer.step()
            model.optimizer.zero_grad(set_to_none=True)
        report["combined_optimizer_steps"] = 3
        probe = unpack_symmetric(torch.randn(64, 6, device="cuda"))
        sparse, sparse_diag = render_observation(camera, model, pipe, probe_field=probe, backend="sparse")
        replay, replay_diag = render_observation(camera, model, pipe, probe_field=probe, backend="replay")
        assert sparse_diag["alpha_error"] < 3e-5
        assert sparse_diag["field_error"] < 3e-5
        assert replay_diag["field_error"] < 3e-5
        field = torch.eye(3, device="cuda")[None].repeat(64, 1, 1) / 3
        reference = FrozenRenderingObjective([sparse], 64, field.device, normalization=1.)
        objective = FrozenRenderingObjective([replay], 64, field.device, normalization=1.)
        expected_gradient, expected_energy = reference.gradient_energy(field)
        comparisons = {}
        for backend in ("replay", "fused_cuda", "fused_cuda_warp", "cached_cuda_warp"):
            objective.evaluation_backend = backend
            if backend == "cached_cuda_warp":
                from pnf_render_cached import build_caches
                build_caches(objective, budget_mb=64, reserve_mb=16)
                assert objective.metadata["cached_views"] == 1
            gradient, energy = objective.gradient_energy(field)
            torch.testing.assert_close(gradient, expected_gradient, atol=3e-4, rtol=3e-4)
            torch.testing.assert_close(energy, expected_energy, atol=3e-4, rtol=3e-5)
            comparisons[backend] = dict(gradient_max_error=float((gradient - expected_gradient).abs().max()),
                                      energy_error=float((energy - expected_energy).abs()))
        from pnf_render_batch import quadratic
        gradient, energy = quadratic(objective, field, batch_size=1)
        torch.testing.assert_close(gradient, expected_gradient, atol=3e-4, rtol=3e-4)
        torch.testing.assert_close(energy, expected_energy, atol=3e-4, rtol=3e-5)
        comparisons["batched_cuda_warp"] = dict(
            gradient_max_error=float((gradient - expected_gradient).abs().max()),
            energy_error=float((energy - expected_energy).abs()))
        report.update(passed=True, renderer_sparse_parity=sparse_diag,
                      renderer_replay_parity=replay_diag, physical_weight_backends=comparisons)
    return report


if __name__ == "__main__":
    result = check()
    (ROOT / "validation").mkdir(exist_ok=True)
    (ROOT / "validation/ambisur_cuda.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
