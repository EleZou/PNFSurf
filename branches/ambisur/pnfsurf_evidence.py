"""Physical-contribution visibility with immutable same-update buffer reuse."""
import time
import torch


def observation_key(gaussians, cameras, min_alpha):
    names = ('_xyz', '_scaling', '_rotation', '_opacity')
    return (tuple((getattr(gaussians, name).data_ptr(), getattr(gaussians, name)._version)
                  for name in names),
            tuple((id(c), c.world_view_transform.data_ptr(), c.image_width, c.image_height)
                  for c in cameras), float(min_alpha))


@torch.no_grad()
def contribution_visibility(gaussians, cameras, pipe, min_alpha, gpu_budget_mb, threshold):
    from pnf_rendering import render_observation
    started = time.perf_counter(); used = 0; views = []; diagnostics = []
    xyz = gaussians.get_xyz.detach()
    from pnf_runtime_acceleration import enabled, gpu_budget_mb as runtime_budget, observation_geometry
    fast = enabled() and xyz.is_cuda
    gpu_budget_mb = runtime_budget(gpu_budget_mb, xyz.device,
        nodes=len(xyz),views=len(cameras)) if fast else gpu_budget_mb
    image_mass = xyz.new_zeros((len(xyz), 1)) if fast else None
    geometry = observation_geometry(gaussians, pipe) if fast else None
    from pnf_observation_acceleration import enabled as observation_fast, finalize_diagnostics
    mask = torch.empty((len(cameras), len(xyz)), device=xyz.device, dtype=torch.bool)
    projected_depth = torch.empty((len(cameras), len(xyz)), device=xyz.device, dtype=xyz.dtype)
    for camera_index, camera in enumerate(cameras):
        view, diag = render_observation(camera, gaussians, pipe, min_alpha, backend='replay',
            geometry=geometry,defer_diagnostics=fast and observation_fast())
        saved_valid = view.valid
        # Visibility uses ALL accepted rasterizer contributions, not the stricter
        # depth-normal stencil used by image energy (which excludes boundaries).
        view.valid = (torch.isfinite(view.alpha) & (view.alpha > 1e-8)).contiguous()
        mass = view.apply(view.alpha[:, None].contiguous(), transpose=True)[:, 0]
        view.valid = saved_valid
        if image_mass is not None:
            image_mass.add_(view.apply(view.omega[:, None].contiguous(), transpose=True))
        rotation = camera.world_view_transform[:3, :3]
        z = (xyz @ rotation + camera.world_view_transform[3, :3])[:, 2]
        # Normalize pixel mass by image area. This is a physical contribution
        # gate, NOT a fraction of the unoccluded Gaussian footprint.
        mask[camera_index].copy_((mass / (view.w * view.h) > threshold) & (z > 1e-3))
        projected_depth[camera_index].copy_(z)
        if used + view.bytes() <= gpu_budget_mb * 2**20:
            used += view.bytes()
        else:
            view.to_cpu()
        views.append(view); diagnostics.append(diag)
    finalize_diagnostics(diagnostics)
    key = observation_key(gaussians, cameras, min_alpha)
    gaussians._study_pending_observations = ((key, views, diagnostics, used, image_mass)
        if image_mass is not None else (key, views, diagnostics, used))
    gaussians._study_visibility_summary = dict(mode='physical_contribution',
        normalized_mass_threshold=threshold, visible_pairs=int(mask.sum()),
        mean_views=float(mask.sum(0).float().mean()), seconds=time.perf_counter()-started,
        support='all_accepted_rasterizer_pixels_not_image_validity_mask')
    return mask, projected_depth
