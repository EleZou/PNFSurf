"""AmbiSuR training components; initialization remains owned by PNFSurf.

Equations and schedules follow AmbiSuR (ICML 2026), upstream 88d6405.
The AMR update implements the paper's parameter separation explicitly: only
selected positions/rotations receive its gradients; opacity/scale/color and
unselected primitives retain their ordinary PNFSurf gradients.
"""
import math
from pathlib import Path

import torch
import torch.nn.functional as F

_FOOTPRINT = None
_COMPILED_FOOTPRINT = None


def configure_footprint(sigma=2.0, disabled=False):
    global _FOOTPRINT
    sigma = float(sigma)
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("AmbiSuR truncation sigma must be finite and positive")
    contract = (sigma, bool(disabled))
    if _COMPILED_FOOTPRINT is not None and contract != _COMPILED_FOOTPRINT:
        raise RuntimeError("PNF footprint is fixed per process; use separate processes for backbone ablations")
    _FOOTPRINT = contract
    return contract


def pnf_extension_config():
    """Pin every PNF replay/cache kernel to the same physical footprint."""
    global _COMPILED_FOOTPRINT
    contract = _FOOTPRINT or (2.0, False)
    if _COMPILED_FOOTPRINT is not None and contract != _COMPILED_FOOTPRINT:
        raise RuntimeError("Mixed PNF rasterization contracts")
    _COMPILED_FOOTPRINT = contract
    sigma, disabled = contract
    tag = ("off" if disabled else format(sigma, ".9g").replace(".", "p"))
    return "_ambisur_" + tag, [
        "-DPNFSURF_RUN_AMBISUR_TRUNC_POWER=" + format(-0.5 * sigma * sigma, ".17g"),
        "-DPNFSURF_RUN_AMBISUR_DISABLE_TRUNC=" + str(int(disabled)),
    ]


def configure_model(model, dataset):
    backbone = getattr(dataset, "backbone", "ambisur")
    if backbone not in ("pgsr", "ambisur"):
        raise ValueError("backbone must be pgsr or ambisur")
    model.backbone = backbone
    model.ambisur_enabled = backbone == "ambisur"
    model.trunc_sigma = float(getattr(dataset, "ambisur_trunc_sigma", 2.0))
    model.disable_trunc = (not model.ambisur_enabled or
                          bool(getattr(dataset, "ambisur_disable_trunc", False)))
    configure_footprint(model.trunc_sigma, model.disable_trunc)


def sh_indicator(features_rest):
    if features_rest.ndim != 3 or features_rest.shape[-1] != 3:
        raise ValueError("SH coefficients must have shape N x coefficients x RGB")
    return features_rest.square().sum(dim=(1, 2)).clamp_min(1e-8).sqrt()


@torch.no_grad()
def dual_end_mask(features_rest, upper=0.95, lower=0.1, lower_max=1.0):
    if not (0 <= lower < upper <= 1) or not math.isfinite(float(lower_max)) or lower_max < 0:
        raise ValueError("Invalid SH dual-end thresholds")
    indicator = sh_indicator(features_rest.detach())
    if not len(indicator) or not bool(torch.isfinite(indicator).all()):
        raise ValueError("SH indicator must be nonempty and finite")
    high = torch.quantile(indicator, float(upper))
    low = torch.quantile(indicator, float(lower)).clamp_max(float(lower_max))
    return (indicator > high) | (indicator < low)


def ray_color_weight(iteration, opt):
    return (float(opt.ambisur_ray_color_lambda)
            if int(opt.ambisur_ray_from_iter) < iteration <= int(opt.densify_until_iter)
            else -1.0)


def prior_losses(camera, package, scene_extent, iteration, opt):
    """Metric-depth and amorphous depth-normal terms, using existing priors."""
    zero = package["plane_depth"].new_zeros(())
    if iteration <= int(opt.ambisur_depth_from_iter):
        return zero, zero
    height, width = package["plane_depth"].shape[-2:]
    prior, confidence = camera.get_prior(height, width)
    if prior is None or confidence is None:
        raise RuntimeError("AmbiSuR backbone requires existing PNFSurf depth/confidence priors for every training camera")
    prior = prior.detach()
    confidence = confidence.detach()
    valid = torch.isfinite(prior) & (prior > 0) & torch.isfinite(confidence)
    if not bool(valid.any()):
        raise ValueError("No finite positive depth prior for " + str(camera.image_name))
    threshold = torch.quantile(confidence[valid], float(opt.ambisur_conf_quantile))
    valid = valid & (confidence >= threshold)
    clean_prior = torch.where(torch.isfinite(prior), prior, torch.zeros_like(prior))
    extent = float(scene_extent)
    if not math.isfinite(extent) or extent <= 0:
        raise ValueError("Invalid scene extent for AmbiSuR metric depth")
    # Mean over the full image, as in the official metric-depth loss.
    depth_loss = float(opt.ambisur_depth_weight) * (
        (package["plane_depth"].squeeze(0) - clean_prior).abs() * valid
    ).mean() / extent
    normal_loss = zero
    if iteration > int(opt.ambisur_unc_from_iter) and float(opt.ambisur_unc_weight) > 0:
        from gaussian_renderer import render_normal
        prior_normal = render_normal(camera, clean_prior).detach()
        difference = 1 - (prior_normal * package["depth_normal"]).sum(0)
        start = int(opt.multi_view_weight_from_iter)
        ratio = (iteration - start) / max(1, int(opt.iterations) - start)
        multiplier = float(opt.ambisur_unc_decay) ** ratio
        normal_loss = float(opt.ambisur_unc_weight) * multiplier * (
            difference * package["rendered_unc"].detach().squeeze(0) * valid
        ).mean()
    return depth_loss, normal_loss


def isolated_amr_gradients(loss, model, selected, package=None):
    """Return AMR gradients without contaminating other losses or split stats."""
    if selected.shape != model._xyz.shape[:1] or selected.dtype != torch.bool:
        raise ValueError("AMR selection must match the current Gaussian topology")
    parameters = (model._xyz, model._rotation)
    gradients = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
    result = []
    for parameter, gradient in zip(parameters, gradients):
        if gradient is not None:
            mask = selected.reshape((-1,) + (1,) * (gradient.ndim - 1))
            gradient = gradient.detach() * mask
            if not bool(torch.isfinite(gradient).all()):
                raise FloatingPointError("Nonfinite AMR gradient")
        result.append((parameter, gradient))
    if package is not None:
        for key in ("viewspace_points", "viewspace_points_abs"):
            tensor = package[key]
            if tensor.grad is not None:
                tensor.grad.zero_()
    return result


@torch.no_grad()
def accumulate_amr_gradients(gradients):
    for parameter, gradient in gradients:
        if gradient is not None:
            if parameter.grad is None:
                parameter.grad = gradient
            else:
                parameter.grad.add_(gradient)


def validate_prior_inputs(scene, opt):
    if float(opt.ambisur_depth_weight) < 0 or float(opt.ambisur_unc_weight) < 0:
        raise ValueError("AmbiSuR loss weights must be nonnegative")
    if not 0 <= float(opt.ambisur_conf_quantile) <= 1:
        raise ValueError("AmbiSuR confidence quantile must be in [0,1]")
    if float(opt.ambisur_unc_decay) <= 0:
        raise ValueError("AmbiSuR decay must be positive")
    if float(opt.ambisur_depth_weight) == 0 and float(opt.ambisur_unc_weight) == 0:
        return
    missing = [camera.image_name for camera in scene.getTrainCameras()
               if getattr(camera, "prior_depth", None) is None or
               getattr(camera, "prior_conf", None) is None]
    if missing:
        raise RuntimeError("Existing PNFSurf priors are required; missing cameras: " + ", ".join(missing[:8]))
