"""Experimental exact-eigensolver PSD reconstruction fusion.

This does not replace torch.linalg.eigh. Callers must validate solver parity
before selecting this optional float32-only reconstruction implementation.
"""
import torch
import triton
import triton.language as tl
import triton.language.libdevice as libdevice


@triton.jit
def _reconstruct(values, vectors, output, n, VS: tl.constexpr,
                 QS: tl.constexpr, QR: tl.constexpr, QC: tl.constexpr,
                 BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    a = tl.load(values + i*VS, mask, 0.)
    b = tl.load(values + i*VS+1, mask, 0.)
    c = tl.load(values + i*VS+2, mask, 0.)
    # eigh returns ascending eigenvalues: no general-purpose sort required.
    s1 = c - 1.
    s2 = libdevice.add_rn(c, b) - 1.
    s3 = (c.to(tl.float64) + b.to(tl.float64) + a.to(tl.float64)).to(tl.float32) - 1.
    k = 1 + (b - s2/2. > 0.).to(tl.int32) + (a - s3/3. > 0.).to(tl.int32)
    threshold = tl.where(k == 3, s3/3., tl.where(k == 2, s2/2., s1))
    p0, p1, p2 = tl.maximum(a-threshold, 0.), tl.maximum(b-threshold, 0.), tl.maximum(c-threshold, 0.)
    for r in range(3):
        q0 = tl.load(vectors+i*QS+r*QR, mask, 0.)
        q1 = tl.load(vectors+i*QS+r*QR+QC, mask, 0.)
        q2 = tl.load(vectors+i*QS+r*QR+2*QC, mask, 0.)
        w0, w1, w2 = libdevice.mul_rn(q0,p0), libdevice.mul_rn(q1,p1), libdevice.mul_rn(q2,p2)
        for col in range(3):
            v0 = tl.load(vectors+i*QS+col*QR, mask, 0.)
            v1 = tl.load(vectors+i*QS+col*QR+QC, mask, 0.)
            v2 = tl.load(vectors+i*QS+col*QR+2*QC, mask, 0.)
            z = libdevice.mul_rn(w0,v0)
            z = libdevice.fma_rn(w1,v1,z)
            z = libdevice.fma_rn(w2,v2,z)
            tl.store(output+i*9+r*3+col,z,mask)


def reconstruct_psd(values, vectors):
    if not (values.is_cuda and vectors.is_cuda and values.dtype == vectors.dtype == torch.float32):
        raise ValueError('experimental PSD kernel requires CUDA float32')
    if values.ndim != 2 or values.shape[1] != 3 or vectors.shape != (values.shape[0],3,3):
        raise ValueError('expected batched 3x3 eigh output')
    if values.stride(1) != 1:
        raise ValueError('eigenvalues must be contiguous within each row')
    out = torch.empty(vectors.shape,device=vectors.device,dtype=vectors.dtype)
    if values.shape[0]:
        _reconstruct[(triton.cdiv(values.shape[0],128),)](
            values,vectors,out,values.shape[0],values.stride(0),
            vectors.stride(0),vectors.stride(1),vectors.stride(2),BLOCK=128,
        )
    return out
