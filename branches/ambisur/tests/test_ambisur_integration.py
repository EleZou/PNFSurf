"""Behavioral checks for SH selection, prior losses and parameter isolation."""
from types import SimpleNamespace
import unittest

import torch

from ambisur_integration import (
    accumulate_amr_gradients, dual_end_mask, isolated_amr_gradients,
    prior_losses, ray_color_weight,
)


class AmbiSuRTests(unittest.TestCase):
    def test_dual_end_selection_and_cap(self):
        features = torch.zeros(10, 15, 3, dtype=torch.float64)
        features[:, 0, 0] = torch.arange(10, dtype=torch.float64)
        mask = dual_end_mask(features, upper=.8, lower=.3, lower_max=1.5)
        self.assertEqual(mask.nonzero().flatten().tolist(), [0, 1, 8, 9])

    def test_ray_color_schedule_preserves_stop(self):
        opt = SimpleNamespace(ambisur_ray_color_lambda=1e-5,
                              ambisur_ray_from_iter=5000, densify_until_iter=15000)
        self.assertEqual([ray_color_weight(i, opt) for i in [5000, 5001, 15000, 15001]],
                         [-1., 1e-5, 1e-5, -1.])

    def test_amr_only_updates_selected_position_and_rotation(self):
        xyz = torch.ones(4, 3, requires_grad=True)
        rotation = torch.ones(4, 4, requires_grad=True)
        opacity = torch.ones(4, 1, requires_grad=True)
        scale = torch.ones(4, 3, requires_grad=True)
        color = torch.ones(4, 15, 3, requires_grad=True)
        model = SimpleNamespace(_xyz=xyz, _rotation=rotation)
        # Every parameter contributes to this loss; isolation must still hold.
        amr = xyz.square().sum() + 3 * rotation.square().sum() + (
            opacity.sum() + scale.sum() + color.sum())
        selected = torch.tensor([True, False, True, False])
        gradients = isolated_amr_gradients(amr, model, selected)
        (xyz.sum() + rotation.sum() + opacity.sum() + scale.sum() + color.sum()).backward()
        accumulate_amr_gradients(gradients)
        torch.testing.assert_close(xyz.grad, 1 + selected[:, None].float().expand(4, 3) * 2)
        torch.testing.assert_close(rotation.grad, 1 + selected[:, None].float().expand(4, 4) * 6)
        for parameter in (opacity, scale, color):
            torch.testing.assert_close(parameter.grad, torch.ones_like(parameter))

    def test_metric_depth_full_image_mean_and_extent(self):
        pred = torch.full((1, 2, 2), 4., requires_grad=True)
        camera = SimpleNamespace(image_name="fixture", get_prior=lambda h, w: (
            torch.full((2, 2), 2.), torch.tensor([[1., 2.], [3., 4.]])))
        opt = SimpleNamespace(ambisur_depth_from_iter=1000,
            ambisur_conf_quantile=.5, ambisur_depth_weight=.1,
            ambisur_unc_from_iter=7000, ambisur_unc_weight=.1)
        loss, amr = prior_losses(camera, {"plane_depth": pred}, 2., 1001, opt)
        torch.testing.assert_close(loss, torch.tensor(.05))
        loss.backward()
        torch.testing.assert_close(pred.grad, torch.tensor([[[0., 0.], [.0125, .0125]]]))
        self.assertEqual(float(amr), 0.)


if __name__ == "__main__":
    unittest.main()
