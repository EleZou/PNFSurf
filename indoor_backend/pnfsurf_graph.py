"""Detached, common-view SH radiance affinity for visibility-guided PNF.

All shared training views are used. Node and edge chunks only bound workspace;
they do not subsample cameras, neighbors, or spherical-harmonic coefficients.
"""
import math
import torch
import torch.nn.functional as F

from utils.sh_utils import eval_sh

ALGORITHM_VERSION = 'pnfsurf_common_view_sh_v1'
PAPER_ALGORITHM_VERSION = 'pnfsurf_common_view_sh_paper_eq3_v2'


def algorithm_version(mode):
    if mode == 'legacy':
        return ALGORITHM_VERSION
    if mode == 'paper':
        return PAPER_ALGORITHM_VERSION
    raise ValueError('PNFSurf radiance mode must be legacy or paper')


@torch.no_grad()
def radiance_affinity(xyz, features, active_degree, cameras, visibility,
                      src, dst, sigma=0.10, chunk_size=250000, mode='legacy'):
    """Paper Eq.3 averages RGB squared L2 distances before exponentiation.

    sigma is exactly tau_rad in paper mode: there is no RGB-channel division.
    Legacy mode keeps mean per-view affinities and its original factor of six.
    """
    algorithm_version(mode)
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError('PNFSurf radiance sigma must be finite and positive')
    cameras = tuple(cameras)
    n = xyz.shape[0]
    if visibility is None or visibility.shape != (len(cameras), n) or not cameras:
        raise ValueError('PNFSurf requires visibility for the same ordered training cameras')
    if features.ndim != 3 or features.shape[0] != n or features.shape[2] != 3:
        raise ValueError('Expected Gaussian SH features [N, K, 3]')
    if not 0 <= active_degree <= 4 or features.shape[1] < (active_degree + 1) ** 2:
        raise ValueError('Invalid active SH degree/features')
    if src.shape != dst.shape or src.ndim != 1:
        raise ValueError('Expected paired one-dimensional edge indices')
    if not torch.isfinite(xyz).all() or not torch.isfinite(features).all():
        raise ValueError('Nonfinite Gaussian inputs to PNFSurf radiance graph')
    xyz, features = xyz.detach(), features.detach()
    visibility = visibility.detach().bool()
    from pnfsurf_radiance_acceleration import enabled, fused_affinity
    if (enabled() and xyz.is_cuda and xyz.dtype == torch.float32
            and features.dtype == torch.float32 and src.dtype == torch.int64
            and dst.dtype == torch.int64 and all(t.device == xyz.device
                for t in (features, visibility, src, dst))):
        return fused_affinity(xyz, features, active_degree, cameras, visibility,
                              src, dst, sigma, mode)
    total = xyz.new_zeros(src.shape)
    counts = torch.zeros_like(src)
    colors = xyz.new_zeros((n, 3))
    chunk_size = max(1, int(chunk_size))
    for v, camera in enumerate(cameras):
        visible = visibility[v]
        ids = visible.nonzero(as_tuple=False).flatten()
        center = camera.camera_center.detach().to(device=xyz.device, dtype=xyz.dtype)
        if center.shape != (3,) or not torch.isfinite(center).all():
            raise ValueError('Invalid training camera center')
        for start in range(0, ids.numel(), chunk_size):
            nodes = ids[start:start + chunk_size]
            direction = F.normalize(xyz[nodes] - center, dim=-1, eps=1e-8)
            # Same direction, active degree, +0.5 and lower clamp as render().
            colors[nodes] = (eval_sh(active_degree, features[nodes].transpose(1, 2),
                                    direction) + 0.5).clamp_min(0.)
        for start in range(0, src.numel(), chunk_size):
            stop = min(start + chunk_size, src.numel())
            si, di = src[start:stop], dst[start:stop]
            shared = visible[si] & visible[di]
            difference = (colors[si] - colors[di]).square().sum(dim=-1)
            if mode == 'paper':
                total[start:stop] += torch.where(shared, difference, torch.zeros_like(difference))
            else:
                total[start:stop] += torch.exp(-difference / (6.0 * sigma * sigma)) * shared
            counts[start:stop] += shared
    if counts.numel() and bool((counts == 0).any()):
        raise RuntimeError('PNFSurf graph contains an edge without a shared training view')
    average = total / counts.clamp_min(1).to(total.dtype)
    affinity = (torch.exp(-average / (2.0 * sigma * sigma))
                if mode == 'paper' else average).clamp(0., 1.)
    if not torch.isfinite(affinity).all():
        raise RuntimeError('Nonfinite PNFSurf radiance affinity')
    return affinity.detach()
