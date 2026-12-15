"""Fused first moments on the unchanged undirected PNFSurf graph."""
import torch
import triton
import triton.language as tl


@triton.jit
def _first_moment(xyz, src, dst, output, edges: tl.constexpr,
                  scale, BLOCK: tl.constexpr):
    edge = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = edge < edges
    si = tl.load(src + edge, valid, 0)
    di = tl.load(dst + edge, valid, 0)
    for k in range(3):
        a = tl.load(xyz + si * 3 + k, valid, 0.)
        b = tl.load(xyz + di * 3 + k, valid, 0.)
        delta = (b - a) / scale
        tl.atomic_add(output + si * 3 + k, delta, valid)
        tl.atomic_add(output + di * 3 + k, -delta, valid)


@triton.jit
def _normalize(first, degree, output, nodes: tl.constexpr, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offset < nodes * 3
    d = tl.maximum(tl.load(degree + offset // 3, valid, 1.), 1.)
    value = tl.load(first + offset, valid, 0.) / d
    tl.store(output + offset, value, valid)


@torch.no_grad()
def fused_neighborhood_mean(xyz, src, dst, scale, degree):
    if not xyz.is_cuda or xyz.dtype != torch.float32 or not xyz.is_contiguous():
        raise ValueError('Fused neighborhood mean requires contiguous CUDA FP32 xyz')
    if src.shape != dst.shape or degree.shape != (xyz.shape[0],):
        raise ValueError('Invalid graph shapes')
    first = torch.zeros_like(xyz)
    if src.numel():
        _first_moment[(triton.cdiv(src.numel(), 256),)](
            xyz, src, dst, first, src.numel(), float(scale), BLOCK=256)
    output = torch.empty_like(xyz)
    _normalize[(triton.cdiv(xyz.numel(), 256),)](
        first, degree, output, xyz.shape[0], BLOCK=256)
    return output
