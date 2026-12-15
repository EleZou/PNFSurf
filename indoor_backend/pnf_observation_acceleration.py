"""R8 exact-work-preserving observation execution; R7 remains selectable."""
import os
from pathlib import Path

import torch

_TARGET_EXT = None
_MASS_EXT = None


def enabled():
    from pnf_runtime_acceleration import enabled as runtime_enabled
    return runtime_enabled() and os.environ.get('PNFSURF_RUN_OBSERVATION_FAST', '1') != '0'


def target_extension():
    global _TARGET_EXT
    if _TARGET_EXT is None:
        from torch.utils.cpp_extension import load
        _TARGET_EXT = load(name='pnfsurf_observation_r8_v1',
            sources=[str(Path(__file__).with_name('pnf_observation_ops.cu'))],
            extra_cuda_cflags=['-O3', '--fmad=false'], verbose=False)
    return _TARGET_EXT


def mass_extension():
    global _MASS_EXT
    if _MASS_EXT is None:
        from torch.utils.cpp_extension import load
        from ambisur_integration import pnf_extension_config
        footprint_tag, footprint_flags = pnf_extension_config()
        _MASS_EXT = load(name='pnfsurf_refresh_mass_r8_v2' + footprint_tag,
            sources=[str(Path(__file__).with_name('pnf_refresh_fused.cu'))],
            extra_cuda_cflags=['-O3'] + footprint_flags, verbose=False)
    return _MASS_EXT


@torch.no_grad()
def targets(normal, depth, alpha, min_alpha):
    """Same world normals; fuse stencil validity/normalization/symmetric pack."""
    return target_extension().targets(normal.contiguous(), depth.contiguous(),
                                      alpha.contiguous(), float(min_alpha))


def finalize_diagnostics(diagnostics):
    """A single small GPU->CPU transfer for all per-view exact int64 counts."""
    pending = [d for d in diagnostics if torch.is_tensor(d['valid_pixels'])]
    if pending:
        values = torch.stack([d['valid_pixels'] for d in pending]).cpu().tolist()
        for d, value in zip(pending, values): d['valid_pixels'] = int(value)
    return sum(d['valid_pixels'] for d in diagnostics)


@torch.no_grad()
def preflight():
    """No random values and no alteration of the experiment RNG stream."""
    normal = torch.tensor([0., 0., 1.], device='cuda').expand(25, 3).contiguous()
    depth = torch.ones(5, 5, device='cuda'); alpha = torch.ones(25, device='cuda')
    valid, target, omega = targets(normal, depth, alpha, .5)
    expected = torch.zeros(5,5, device='cuda', dtype=torch.bool); expected[1:-1,1:-1] = True
    if not torch.equal(valid, expected.flatten()): raise RuntimeError('R8 validity preflight failed')
    torch.testing.assert_close(omega, expected.flatten().float(), rtol=0, atol=0)
    reference = torch.zeros_like(target); reference[:,2] = omega
    torch.testing.assert_close(target, reference, rtol=0, atol=0)
    # The mass extension is also compiled before training; full operator tests
    # are a release gate, separate from this tiny deterministic target probe.
    mass_extension()
    return dict(passed=True, masks_exact=True, deferred_integer_counts=True,
                no_observation_sampling=True, precision='original_fp32')
