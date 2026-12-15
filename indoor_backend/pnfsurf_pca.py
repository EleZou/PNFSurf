"""PCA-inspired statistics inside the fixed-weight convex PNF subproblem.

No standalone PCA losses or eigenvector-backpropagation are introduced.
"""
import torch


def projective_reliability(confidence, strength):
    return (1 - strength + strength * confidence.detach().clamp(0, 1)).detach()


def normalize_supported_projective(tensor_map, alpha):
    support = tensor_map.diagonal(dim1=0, dim2=1).sum(-1).unsqueeze(0)
    tensor_map = tensor_map / support.clamp_min(1e-6)
    return tensor_map, alpha * support.detach().clamp(0, 1)


def neighborhood_mean(xyz, src, dst, scale, degree, chunk_size):
    first = xyz.new_zeros(xyz.shape)
    for begin in range(0, src.numel(), chunk_size):
        si, di = src[begin:begin + chunk_size], dst[begin:begin + chunk_size]
        delta = (xyz[di] - xyz[si]) / scale
        first.index_add_(0, si, delta)
        first.index_add_(0, di, -delta)
    return first / degree.clamp_min(1)[:, None]


@torch.no_grad()
def pnf_statistics(xyz, src, dst, scale, scatter, degree, chunk_size,
                   isotropy=.001, backend='torch', moments=None,
                   spectral_backend='torch', diagnostics=None,need_covariance=True):
    if moments is not None:
        mean, second, effective = moments
    elif backend == 'triton':
        from pnfsurf_pca_ops import fused_neighborhood_mean
        mean = fused_neighborhood_mean(xyz, src, dst, scale, degree)
    else:
        mean = neighborhood_mean(xyz, src, dst, scale, degree, chunk_size)
    if moments is None:
        second, effective = scatter, degree
    covariance = second - mean[:, :, None] * mean[:, None, :]
    covariance = .5 * (covariance + covariance.transpose(-1, -2))
    # Centering can produce small negative eigenvalues through FP32 cancellation.
    # Repair only numerical negativity before defining fixed PNF statistics.
    from projective_field import _chunked_eigh,_chunked_eigvalsh
    if not need_covariance and spectral_backend=='torch':
        values=_chunked_eigvalsh(covariance,chunk_size).clamp_min(0.)
    else:
        values, vectors = _chunked_eigh(covariance, chunk_size, spectral_backend, diagnostics)
        values = values.clamp_min(0.)
        covariance = (vectors * values[:, None, :]) @ vectors.transpose(-1, -2)
    trace = values.sum(-1).clamp_min(1e-8)
    thickness = values[:, 0] / trace
    normal_gap = (values[:, 1] - values[:, 0]) / values[:, 1].clamp_min(1e-8)
    tangent_balance = 2 * values[:, 1] / (values[:, 1] + values[:, 2]).clamp_min(1e-8)
    # Isotropy informs reliability; it does not add a nonconvex disk loss in M.
    support = (1 - 3 * thickness).clamp(0, 1) * normal_gap.clamp(0, 1)
    support = support * (1 - isotropy + isotropy * tangent_balance.clamp(0, 1))
    support = support * (effective >= 4)
    summary = dict(mean_support=float(support.mean()),
                   mean_thickness=float(thickness.mean()),
                   mean_tangent_balance=float(tangent_balance.mean()),
                   mean_effective_support=float(effective.mean()),
                   unsupported_fraction=float((support <= 0).float().mean()))
    return covariance.detach(), support.detach(), summary
