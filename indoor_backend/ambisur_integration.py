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


def sh_indicator(features_rest, reference_compat=False):
    if features_rest.ndim != 3 or features_rest.shape[-1] != 3:
        raise ValueError("SH coefficients must have shape N x coefficients x RGB")
    # Preserve each primitive's original reduction, bounding only the squared
    # coefficient temporary used by the detached AMR routing mask.
    width = max(1, 64 * 1024**2 // max(1, features_rest.shape[1] * 3 * features_rest.element_size()))
    if reference_compat:
        def reduce(block):
            energy = block.square()
            bands = energy[:, :3].sum(1) + energy[:, 3:8].sum(1) + energy[:, 8:15].sum(1)
            return bands.sum(-1).clamp_min(1e-8).sqrt()
        return torch.cat([reduce(block) for block in features_rest.split(width)]) if len(features_rest) else features_rest.new_empty(0)
    if features_rest.shape[0] <= width:
        return features_rest.square().sum(dim=(1, 2)).clamp_min(1e-8).sqrt()
    return torch.cat([
        block.square().sum(dim=(1, 2)).clamp_min(1e-8).sqrt()
        for block in features_rest.split(width, dim=0)
    ])


@torch.no_grad()
def dual_end_mask(features_rest, upper=0.95, lower=0.1, lower_max=1.0, reference_compat=False):
    if not (0 <= lower < upper <= 1) or not math.isfinite(float(lower_max)) or lower_max < 0:
        raise ValueError("Invalid SH dual-end thresholds")
    indicator = sh_indicator(features_rest.detach(), reference_compat)
    if not len(indicator) or not bool(torch.isfinite(indicator).all()):
        raise ValueError("SH indicator must be nonempty and finite")
    high = torch.quantile(indicator, float(upper))
    low = torch.quantile(indicator, float(lower)).clamp_max(float(lower_max))
    return (indicator > high) | (indicator < low)


def ray_color_weight(iteration, opt):
    return (float(opt.ambisur_ray_color_lambda)
            if int(opt.ambisur_ray_from_iter) < iteration <= int(opt.densify_until_iter)
            else -1.0)


def single_view_normal_loss(normal, depth_normal, pixel_weight, weight, reference_compat=False):
    residual = pixel_weight * (depth_normal - normal).abs().sum(0)
    if reference_compat:
        return float(weight) * residual.mean()
    return float(weight) * residual.sum() / pixel_weight.sum().clamp_min(1e-6)


def reference_amr_backward(loss, package):
    """Match the upstream executable update, including its full parameter gradients.

    Upstream assigns to `requires_grad_` attributes instead of invoking a
    freezing operation. Reproduce the resulting backward without those no-op
    attribute assignments; only screen-space split statistics are cleared.
    """
    loss.backward(retain_graph=True)
    for key in ('viewspace_points', 'viewspace_points_abs'):
        tensor = package[key]
        if tensor.grad is not None:
            tensor.grad.zero_()


def prior_losses(camera, package, scene_extent, iteration, opt, include_depth_loss=True):
    """Official metric or Mono depth evidence, separate from point initialization."""
    zero = package["plane_depth"].new_zeros(())
    if iteration <= int(opt.ambisur_depth_from_iter):
        return zero, zero
    height, width = package["plane_depth"].shape[-2:]
    if bool(getattr(opt, 'ambisur_use_mono', False)):
        return _mono_prior_losses(camera, package, iteration, opt, include_depth_loss)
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
    ).mean() / extent if include_depth_loss else zero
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


def _mono_prior_losses(camera, package, iteration, opt, include_depth_loss=True):
    """Use the unchanged upstream DA2 loss and its AMR pseudo-metric depth."""
    if not hasattr(camera, 'depthanythingv2') or not hasattr(opt, '_pnfsurf_mono_loss'):
        raise RuntimeError('Official DA2 Mono priors have not been prepared')
    zero = package['plane_depth'].new_zeros(())
    depth_loss = (float(opt.ambisur_depth_weight) * opt._pnfsurf_mono_loss(camera, package, iteration)
                  if include_depth_loss else zero)
    normal_loss = zero
    if iteration > int(opt.ambisur_unc_from_iter) and float(opt.ambisur_unc_weight) > 0:
        from gaussian_renderer import render_normal
        mono = camera.depthanythingv2.to(package['plane_depth'].device).squeeze()
        pseudo = F.interpolate(mono[None, None], size=package['plane_depth'].shape[-2:],
                               mode='bilinear', align_corners=True).squeeze()
        prior = 1.0 / pseudo.clamp(min=1e-3)
        prior = prior / prior.max() * package['plane_depth'].max().detach()
        prior_normal = render_normal(camera, prior).detach()
        difference = 1 - (prior_normal * package['depth_normal']).sum(0)
        ratio = (iteration - int(opt.multi_view_weight_from_iter)) / max(
            1, int(opt.iterations) - int(opt.multi_view_weight_from_iter))
        normal_loss = float(opt.ambisur_unc_weight) * float(opt.ambisur_unc_decay) ** ratio * (
            difference * package['rendered_unc'].detach()).mean()
    return depth_loss, normal_loss


def _official_mono_module(relative):
    import hashlib
    import importlib.util
    import json
    root = Path(__file__).resolve().parent
    path = root / 'suite/reference_mip360' / relative
    expected = json.loads((root / 'suite/reference_mip360_hashes.json').read_text())[relative]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError('Official Mono implementation changed: ' + relative)
    spec = importlib.util.spec_from_file_location('pnfsurf_official_' + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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
    if bool(getattr(opt, 'ambisur_use_mono', False)):
        # Only training RGB is sent to DA2. This creates no 3D points and does
        # not change the COLMAP initialization or camera poses.
        cache = getattr(opt, 'ambisur_mono_cache', '')
        if not cache:
            raise ValueError('Prepare the pinned training-view Mono cache before training Mip360 AmbiSuR')
        from suite.mip360_mono_priors import load_training_priors
        load_training_priors(cache, scene.getTrainCameras())
        opt._pnfsurf_mono_loss = _official_mono_module('utils/loss_utils.py').DepthAnythingv2Loss(
            iter_from=3000, iter_end=int(opt.iterations), end_mult=0.1,
            overall=bool(getattr(opt, 'ambisur_mono_overall', False)))
        return
    if float(opt.ambisur_depth_weight) == 0 and float(opt.ambisur_unc_weight) == 0:
        return
    missing = [camera.image_name for camera in scene.getTrainCameras()
               if getattr(camera, "prior_depth", None) is None or
               getattr(camera, "prior_conf", None) is None]
    if missing:
        raise RuntimeError("Existing PNFSurf priors are required; missing cameras: " + ", ".join(missing[:8]))
