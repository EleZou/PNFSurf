"""Optional Triton kernels for the fixed-topology PNF operator.

The kernels are deliberately isolated from the reference PyTorch path.  They
use the same edge equations but accumulate endpoint messages with CUDA atomics,
so callers must validate numerical/topology parity before enabling them for a
reported run.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl
    import triton.language.libdevice as libdevice
except Exception:  # pragma: no cover - optional runtime dependency
    triton = None
    tl = None


TRITON_AVAILABLE = triton is not None and tl is not None


if TRITON_AVAILABLE:

    @triton.jit
    def _base_gradient_kernel(field, anchor, rho, gamma_scatter, output,
                              count, BLOCK: tl.constexpr):
        offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offset < count
        f = tl.load(field + offset, mask=mask, other=0.)
        a = tl.load(anchor + offset, mask=mask, other=0.)
        r = tl.load(rho + offset // 9, mask=mask, other=0.)
        g = tl.load(gamma_scatter + offset, mask=mask, other=0.)
        value = libdevice.add_rn(g, libdevice.mul_rn(r, libdevice.sub_rn(f, a)))
        tl.store(output + offset, value, mask=mask)

    @triton.jit
    def _edge_gradient_kernel(
        field_ptr,
        src_ptr,
        dst_ptr,
        weight_ptr,
        smooth_ptr,
        direction_ptr,
        gradient_ptr,
        hessian_ptr,
        mid_gradient_ptr,
        mid_value_ptr,
        edge_count,
        beta_s,
        beta_t,
        beta_q,
        BLOCK: tl.constexpr,
        COLLECT_ENERGY: tl.constexpr,
    ):
        edge = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        edge_mask = edge < edge_count
        src = tl.load(src_ptr + edge, mask=edge_mask, other=0).to(tl.int64)
        dst = tl.load(dst_ptr + edge, mask=edge_mask, other=0).to(tl.int64)
        weight = tl.load(weight_ptr + edge, mask=edge_mask, other=0.0)
        smooth = tl.load(smooth_ptr + edge, mask=edge_mask, other=1.0)
        regularized = weight * smooth

        src_base = src * 9
        dst_base = dst * 9
        mi0 = tl.load(field_ptr + src_base + 0, mask=edge_mask, other=0.0)
        mi1 = tl.load(field_ptr + src_base + 1, mask=edge_mask, other=0.0)
        mi2 = tl.load(field_ptr + src_base + 2, mask=edge_mask, other=0.0)
        mi3 = tl.load(field_ptr + src_base + 3, mask=edge_mask, other=0.0)
        mi4 = tl.load(field_ptr + src_base + 4, mask=edge_mask, other=0.0)
        mi5 = tl.load(field_ptr + src_base + 5, mask=edge_mask, other=0.0)
        mi6 = tl.load(field_ptr + src_base + 6, mask=edge_mask, other=0.0)
        mi7 = tl.load(field_ptr + src_base + 7, mask=edge_mask, other=0.0)
        mi8 = tl.load(field_ptr + src_base + 8, mask=edge_mask, other=0.0)
        mj0 = tl.load(field_ptr + dst_base + 0, mask=edge_mask, other=0.0)
        mj1 = tl.load(field_ptr + dst_base + 1, mask=edge_mask, other=0.0)
        mj2 = tl.load(field_ptr + dst_base + 2, mask=edge_mask, other=0.0)
        mj3 = tl.load(field_ptr + dst_base + 3, mask=edge_mask, other=0.0)
        mj4 = tl.load(field_ptr + dst_base + 4, mask=edge_mask, other=0.0)
        mj5 = tl.load(field_ptr + dst_base + 5, mask=edge_mask, other=0.0)
        mj6 = tl.load(field_ptr + dst_base + 6, mask=edge_mask, other=0.0)
        mj7 = tl.load(field_ptr + dst_base + 7, mask=edge_mask, other=0.0)
        mj8 = tl.load(field_ptr + dst_base + 8, mask=edge_mask, other=0.0)
        direction_base = edge * 3
        d0 = tl.load(direction_ptr + direction_base + 0, mask=edge_mask, other=0.0)
        d1 = tl.load(direction_ptr + direction_base + 1, mask=edge_mask, other=0.0)
        d2 = tl.load(direction_ptr + direction_base + 2, mask=edge_mask, other=0.0)

        diff0, diff1, diff2 = mi0 - mj0, mi1 - mj1, mi2 - mj2
        diff3, diff4, diff5 = mi3 - mj3, mi4 - mj4, mi5 - mj5
        diff6, diff7, diff8 = mi6 - mj6, mi7 - mj7, mi8 - mj8
        midpoint0, midpoint1, midpoint2 = mi0 + mj0, mi1 + mj1, mi2 + mj2
        midpoint3, midpoint4, midpoint5 = mi3 + mj3, mi4 + mj4, mi5 + mj5
        midpoint6, midpoint7, midpoint8 = mi6 + mj6, mi7 + mj7, mi8 + mj8
        m0 = midpoint0 * d0 + midpoint1 * d1 + midpoint2 * d2
        m1 = midpoint3 * d0 + midpoint4 * d1 + midpoint5 * d2
        m2 = midpoint6 * d0 + midpoint7 * d1 + midpoint8 * d2
        tangent_scale = beta_t * regularized
        tangent0 = tangent_scale * m0 * d0
        tangent1 = tangent_scale * 0.5 * (m0 * d1 + m1 * d0)
        tangent2 = tangent_scale * 0.5 * (m0 * d2 + m2 * d0)
        tangent3 = tangent_scale * 0.5 * (m1 * d0 + m0 * d1)
        tangent4 = tangent_scale * m1 * d1
        tangent5 = tangent_scale * 0.5 * (m1 * d2 + m2 * d1)
        tangent6 = tangent_scale * 0.5 * (m2 * d0 + m0 * d2)
        tangent7 = tangent_scale * 0.5 * (m2 * d1 + m1 * d2)
        tangent8 = tangent_scale * m2 * d2
        grad0 = beta_s * regularized * diff0 + tangent0
        grad1 = beta_s * regularized * diff1 + tangent1
        grad2 = beta_s * regularized * diff2 + tangent2
        grad3 = beta_s * regularized * diff3 + tangent3
        grad4 = beta_s * regularized * diff4 + tangent4
        grad5 = beta_s * regularized * diff5 + tangent5
        grad6 = beta_s * regularized * diff6 + tangent6
        grad7 = beta_s * regularized * diff7 + tangent7
        grad8 = beta_s * regularized * diff8 + tangent8

        # d^T (mi-mj) d, using all matrix entries exactly once.
        midpoint_value = (
            diff0 * d0 * d0 + diff1 * d0 * d1 + diff2 * d0 * d2
            + diff3 * d1 * d0 + diff4 * d1 * d1 + diff5 * d1 * d2
            + diff6 * d2 * d0 + diff7 * d2 * d1 + diff8 * d2 * d2
        )
        value = beta_q * (regularized * midpoint_value)
        grad0 = grad0 + value * d0 * d0
        grad1 = grad1 + value * d0 * d1
        grad2 = grad2 + value * d0 * d2
        grad3 = grad3 + value * d1 * d0
        grad4 = grad4 + value * d1 * d1
        grad5 = grad5 + value * d1 * d2
        grad6 = grad6 + value * d2 * d0
        grad7 = grad7 + value * d2 * d1
        grad8 = grad8 + value * d2 * d2

        tl.atomic_add(gradient_ptr + src_base + 0, grad0, mask=edge_mask)
        tl.atomic_add(gradient_ptr + src_base + 1, grad1, mask=edge_mask)
        tl.atomic_add(gradient_ptr + src_base + 2, grad2, mask=edge_mask)
        tl.atomic_add(gradient_ptr + src_base + 3, grad3, mask=edge_mask)
        tl.atomic_add(gradient_ptr + src_base + 4, grad4, mask=edge_mask)
        tl.atomic_add(gradient_ptr + src_base + 5, grad5, mask=edge_mask)
        tl.atomic_add(gradient_ptr + src_base + 6, grad6, mask=edge_mask)
        tl.atomic_add(gradient_ptr + src_base + 7, grad7, mask=edge_mask)
        tl.atomic_add(gradient_ptr + src_base + 8, grad8, mask=edge_mask)
        # The tangent midpoint term has the same sign at both endpoints,
        # while smooth and midpoint-value terms have opposite signs.
        tl.atomic_add(gradient_ptr + dst_base + 0, -grad0 + 2.0 * tangent0, mask=edge_mask)
        tl.atomic_add(gradient_ptr + dst_base + 1, -grad1 + 2.0 * tangent1, mask=edge_mask)
        tl.atomic_add(gradient_ptr + dst_base + 2, -grad2 + 2.0 * tangent2, mask=edge_mask)
        tl.atomic_add(gradient_ptr + dst_base + 3, -grad3 + 2.0 * tangent3, mask=edge_mask)
        tl.atomic_add(gradient_ptr + dst_base + 4, -grad4 + 2.0 * tangent4, mask=edge_mask)
        tl.atomic_add(gradient_ptr + dst_base + 5, -grad5 + 2.0 * tangent5, mask=edge_mask)
        tl.atomic_add(gradient_ptr + dst_base + 6, -grad6 + 2.0 * tangent6, mask=edge_mask)
        tl.atomic_add(gradient_ptr + dst_base + 7, -grad7 + 2.0 * tangent7, mask=edge_mask)
        tl.atomic_add(gradient_ptr + dst_base + 8, -grad8 + 2.0 * tangent8, mask=edge_mask)

        if COLLECT_ENERGY:
            hessian = 0.5 * beta_s * regularized * (
                diff0 * diff0 + diff1 * diff1 + diff2 * diff2
                + diff3 * diff3 + diff4 * diff4 + diff5 * diff5
                + diff6 * diff6 + diff7 * diff7 + diff8 * diff8
            )
            mid_gradient = 0.5 * beta_t * regularized * (
                m0 * m0 + m1 * m1 + m2 * m2
            )
            mid_value_energy = 0.5 * beta_q * regularized * midpoint_value * midpoint_value
            tl.atomic_add(hessian_ptr, tl.sum(tl.where(edge_mask, hessian, 0.0), axis=0))
            tl.atomic_add(
                mid_gradient_ptr,
                tl.sum(tl.where(edge_mask, mid_gradient, 0.0), axis=0),
            )
            tl.atomic_add(
                mid_value_ptr,
                tl.sum(tl.where(edge_mask, mid_value_energy, 0.0), axis=0),
            )


def triton_base_gradient(field, anchor, rho, gamma_scatter, output):
    """Fuse only float32 pointwise arithmetic; disable FMA to retain rounding."""
    tensors = (field, anchor, rho, gamma_scatter, output)
    if not TRITON_AVAILABLE or not all(
        t.is_cuda and t.dtype == torch.float32 and t.is_contiguous() for t in tensors
    ):
        return False
    if field.shape[-2:] != (3, 3) or field.shape != anchor.shape or field.shape != gamma_scatter.shape:
        return False
    if output.shape != field.shape or rho.numel() * 9 != field.numel():
        return False
    _base_gradient_kernel[(triton.cdiv(field.numel(), 256),)](
        field, anchor, rho, gamma_scatter, output, field.numel(),
        BLOCK=256, num_warps=4,
    )
    return True


def triton_edge_gradient(
    field: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    weight: torch.Tensor,
    smooth_weight: Optional[torch.Tensor],
    direction: torch.Tensor,
    gradient: torch.Tensor,
    beta_s: float,
    beta_t: float,
    beta_q: float,
    collect_energy: bool,
) -> Optional[Tuple[torch.Tensor, ...]]:
    """Add edge gradients into ``gradient`` using the optional Triton kernel.

    Returns three scalar CUDA tensors for the edge energies when requested,
    otherwise an empty tuple. Unsupported dtypes/devices gracefully return
    ``None`` so the caller can use the PyTorch fallback.
    """
    if (
        not TRITON_AVAILABLE
        or not field.is_cuda
        or field.dtype not in (torch.float16, torch.float32, torch.float64)
        or src.numel() == 0
        or field.shape[-2:] != (3, 3)
    ):
        return None
    if smooth_weight is None or smooth_weight.shape != weight.shape:
        smooth_weight = torch.ones_like(weight)
    if not all(x.is_cuda for x in (src, dst, weight, smooth_weight, direction, gradient)):
        return None
    edge_count = int(src.numel())
    # One scalar per energy is cheaper than materializing per-edge energy
    # arrays.  They are returned as CUDA tensors and converted by the caller
    # only on the existing collection/synchronization path.
    # Energy stores are compiled out when COLLECT_ENERGY=False. Reuse a valid
    # unused pointer instead of allocating/zeroing three CUDA scalars per step.
    zeros = [gradient.new_zeros(()) for _ in range(3)] if collect_energy else (gradient,) * 3
    grid = lambda meta: (triton.cdiv(edge_count, meta["BLOCK"]),)
    _edge_gradient_kernel[grid](
        field,
        src,
        dst,
        weight,
        smooth_weight,
        direction,
        gradient.reshape(-1),
        zeros[0],
        zeros[1],
        zeros[2],
        edge_count,
        float(beta_s),
        float(beta_t),
        float(beta_q),
        BLOCK=128,
        COLLECT_ENERGY=collect_energy,
        num_warps=4,
    )
    # An empty tuple means the kernel ran successfully without energy
    # collection. ``None`` is reserved for unsupported inputs so the caller
    # can distinguish this case from a required fallback.
    return tuple(zeros) if collect_energy else ()
