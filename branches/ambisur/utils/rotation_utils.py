"""Scalar-first quaternion rotation, without an optional PyTorch3D dependency."""
import torch


def quaternion_to_matrix(q):
    if q.shape[-1] != 4:
        raise ValueError('Expected (..., 4) scalar-first quaternions')
    r, i, j, k = torch.unbind(q, dim=-1)
    scale = 2.0 / (q * q).sum(dim=-1)
    return torch.stack((
        1 - scale * (j*j + k*k), scale * (i*j - k*r), scale * (i*k + j*r),
        scale * (i*j + k*r), 1 - scale * (i*i + k*k), scale * (j*k - i*r),
        scale * (i*k - j*r), scale * (j*k + i*r), 1 - scale * (i*i + j*j)
    ), dim=-1).reshape(q.shape[:-1] + (3, 3))
