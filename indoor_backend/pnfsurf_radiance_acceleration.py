"""Bounded all-view SH compatibility; same formulas, FP32 and camera sum order."""
import os
from pathlib import Path
import torch

_EXT = None


def enabled():
    return os.environ.get('PNFSURF_RUN_RADIANCE_FAST', '1') != '0'


def extension():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load
        _EXT = load(name='pnfsurf_radiance_r9_v1',
                    sources=[str(Path(__file__).with_suffix('.cu'))],
                    extra_cuda_cflags=['-O3', '--fmad=false'], verbose=False)
    return _EXT


@torch.no_grad()
def fused_affinity(xyz, features, degree, cameras, visibility, src, dst, sigma, mode,
                   workspace_mib=192):
    # Called after the reference API's input validation. Workspace is bounded
    # independently of cameras/edges. No persistent cross-update colors/cache.
    if src.numel() and (bool(((src < 0) | (src >= len(xyz))).any()) or
                        bool(((dst < 0) | (dst >= len(xyz))).any())):
        raise ValueError('Gaussian index out of bounds')
    centers = torch.stack([c.camera_center.detach().to(device=xyz.device, dtype=xyz.dtype)
                           for c in cameras]).contiguous()
    if centers.shape != (len(cameras), 3) or not bool(torch.isfinite(centers).all()):
        raise ValueError('Invalid training camera center')
    batch = max(1, min(16, len(cameras), int(workspace_mib * 2**20) // max(1, len(xyz)*12)))
    colors = xyz.new_empty((batch, len(xyz), 3))
    total = xyz.new_zeros(src.shape)
    counts = torch.zeros_like(src)
    xyz, features = xyz.contiguous(), features.contiguous()
    visibility, src, dst = visibility.contiguous(), src.contiguous(), dst.contiguous()
    for first in range(0, len(cameras), batch):
        extension().accumulate(xyz, features, centers, visibility, src, dst, colors,
                               total, counts, int(degree), first, min(batch, len(cameras)-first),
                               mode == 'paper', 6.*sigma*sigma)
    if counts.numel() and bool((counts == 0).any()):
        raise RuntimeError('PNFSurf graph contains an edge without a shared training view')
    average = total / counts.clamp_min(1).to(total.dtype)
    affinity = (torch.exp(-average / (2.*sigma*sigma)) if mode == 'paper' else average).clamp(0., 1.)
    if not bool(torch.isfinite(affinity).all()):
        raise RuntimeError('Nonfinite PNFSurf radiance affinity')
    return affinity.detach()
