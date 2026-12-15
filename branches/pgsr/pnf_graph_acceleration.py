"""R7 fused all-view graph evidence; no edge/view sampling or changed gates."""
import os
from pathlib import Path

import torch

_EXT = None


def enabled():
    from pnf_runtime_acceleration import enabled as runtime_enabled
    return runtime_enabled() and os.environ.get('PNFSURF_RUN_GRAPH_FUSED', '1') != '0'


def extension():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load
        _EXT = load(name='pnfsurf_graph_evidence_r7_v1',
                    sources=[str(Path(__file__).with_suffix('.cu'))],
                    extra_cuda_cflags=['-O3', '--fmad=false'], verbose=False)
    return _EXT


def supported(xyz, visibility, depth):
    return (enabled() and xyz.is_cuda and xyz.dtype == torch.float32
            and visibility is not None and visibility.is_cuda
            and visibility.device == xyz.device and visibility.dtype == torch.bool
            and visibility.is_contiguous() and visibility.ndim == 2
            and (depth is None or (depth.is_cuda and depth.device == xyz.device
                 and depth.dtype == torch.float32 and depth.is_contiguous()
                 and depth.shape == visibility.shape)))


@torch.no_grad()
def edge_view_evidence(src, dst, visibility, depth, relative_threshold,
                       jump_threshold, abs_threshold, min_views, jump_fraction):
    """Return original shared counts, soft depth factor and depth rejection.

    All discrete counts and per-view comparisons are exact. The FP32 sum over
    views uses a bounded eight-way reduction rather than materializing V x E.
    The division/minimum/comparison operations retain IEEE round-to-nearest;
    soft-weight rounding and full field parity are checked before deployment.
    """
    shared_i, relative_sum, jumps = extension().evidence(
        src, dst, visibility, depth if depth is not None else src.new_empty(0),
        float(jump_threshold), float(abs_threshold))
    shared = shared_i.float()
    if depth is None:
        return shared, torch.ones_like(shared), torch.zeros_like(shared, dtype=torch.bool)
    denominator = shared.clamp_min(1.)
    mean_relative = relative_sum / denominator
    soft = torch.exp(-mean_relative / max(relative_threshold, 1.e-6))
    rejected = ((jumps >= min_views)
                & (jumps.float() / denominator >= jump_fraction))
    return shared, soft, rejected


@torch.no_grad()
def preflight():
    """Tiny deterministic real-kernel check; does not consume any RNG."""
    src = torch.tensor([0, 0, 1], device='cuda', dtype=torch.long)
    dst = torch.tensor([1, 2, 2], device='cuda', dtype=torch.long)
    vis = torch.tensor([[True, True, False], [True, True, True],
                        [False, True, True]], device='cuda')
    depth = torch.tensor([[1., 1.5, 1.], [2., 2., 3.], [1., 4., 4.]], device='cuda')
    shared, soft, rejected = edge_view_evidence(src, dst, vis, depth, .2, .35, .05, 1, .5)
    torch.testing.assert_close(shared, torch.tensor([2., 1., 2.], device='cuda'), rtol=0, atol=0)
    expected = torch.exp(-torch.tensor([.25, .5, .25], device='cuda') / .2)
    torch.testing.assert_close(soft, expected, rtol=0, atol=0)
    if not torch.equal(rejected, torch.ones(3, device='cuda', dtype=torch.bool)):
        raise RuntimeError('Fused graph evidence gate failed preflight')
    return dict(passed=True, all_views=True, sampling=False, unchanged_discrete_gates=True)
