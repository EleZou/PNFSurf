"""Tangent diagonal MM surrogate of the frozen normalized rendering energy.

For row-stochastic B and W>=0, B.T W B <= diag(B.T omega).
This changes the inner objective, not the observations or geometric energy.
Only stationarity of the surrogate is implied by its FISTA stopping test.
"""
import torch

try:
    import triton
    import triton.language as tl
    import triton.language.libdevice as libdevice
    TRITON_AVAILABLE = True
except ImportError:
    TRITON_AVAILABLE = False

OBJECTIVE_VERSION = 'pnfsurf_rendering_tangent_diagonal_mm_v1'


if TRITON_AVAILABLE:
    @triton.jit
    def _local_quadratic_kernel(X, Ref, G0, Mass, Out, Energy, Size,
                                Scale: tl.constexpr, ADD: tl.constexpr,
                                COLLECT: tl.constexpr, BLOCK: tl.constexpr):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = idx < Size
        delta = libdevice.sub_rn(tl.load(X + idx, mask, 0), tl.load(Ref + idx, mask, 0))
        g0 = tl.load(G0 + idx, mask, 0)
        mass = tl.load(Mass + idx // 9, mask, 0)
        grad = libdevice.mul_rn(Scale, libdevice.add_rn(g0, libdevice.mul_rn(mass, delta)))
        if ADD:
            grad += tl.load(Out + idx, mask, 0)
        tl.store(Out + idx, grad, mask)
        if COLLECT:
            local_energy = delta * g0 + 0.5 * mass * delta * delta
            tl.store(Energy + tl.program_id(0), tl.sum(tl.where(mask, local_energy, 0.), 0))


class DiagonalImageMajorizer:
    """Q(P|P0)=E0+<g0,P-P0>+0.5 sum_i c_i ||P_i-P0_i||^2."""
    is_diagonal_majorizer = True

    def __init__(self, exact, reference, tangent_evaluation=None):
        self.n = exact.n
        if reference.shape != (self.n, 3, 3) or not bool(torch.isfinite(reference).all()):
            raise ValueError('Majorizer requires a finite compatible reference field')
        self.reference = reference.detach().clone().contiguous()
        if tangent_evaluation is None and hasattr(exact, 'take_tangent_evaluation'):
            tangent_evaluation = exact.take_tangent_evaluation(reference)
        # Internal callers may reuse the exact evaluation already performed at
        # this reference, for this SAME frozen objective; never across updates.
        self.g0, self.e0 = (exact.gradient_energy(self.reference, True)
            if tangent_evaluation is None else tangent_evaluation)
        self.g0 = self.g0.detach().clone().contiguous()
        self.e0 = self.e0.detach().clone()
        self.column_mass = exact.column_mass.detach().clone().contiguous()
        self.lipschitz = self.column_mass.max()
        if not bool(torch.isfinite(self.g0).all()) or not bool(torch.isfinite(self.e0)):
            raise ValueError('Nonfinite exact tangent data')
        self.metadata = dict(exact.metadata)
        self.metadata.update(version=OBJECTIVE_VERSION, exact_objective_version=exact.metadata['version'],
            approximation='tangent_diagonal_majorizer', tangent_value_and_gradient=True,
            upper_bound=True, coupled_exact_minimizer=False,
            gradient_operator='triton_local_quadratic' if self._gpu(self.reference) else 'torch_local_quadratic')

    def _gpu(self, field):
        return TRITON_AVAILABLE and field.is_cuda and field.dtype == torch.float32 and field.is_contiguous()

    @torch.no_grad()
    def _apply(self, field, out, scale, add, collect):
        if self._gpu(field) and out.is_contiguous():
            blocks = triton.cdiv(field.numel(), 256)
            partial = field.new_empty(blocks) if collect else out
            _local_quadratic_kernel[(blocks,)](field, self.reference, self.g0, self.column_mass,
                out, partial, field.numel(), Scale=float(scale), ADD=add, COLLECT=collect,
                BLOCK=256, num_warps=4)
            return self.e0 + partial.sum() if collect else None
        delta = field - self.reference
        grad = self.g0 + self.column_mass[:, None, None] * delta
        if add:
            out.add_(grad, alpha=scale)
        else:
            out.copy_(grad * scale)
        return self.e0 + (self.g0 * delta + .5 * self.column_mass[:, None, None] * delta.square()).sum() if collect else None

    @torch.no_grad()
    def add_gradient(self, field, out, scale, collect=True):
        """Fused in-place image contribution, avoiding an Nx3x3 gradient buffer."""
        return self._apply(field, out, scale, True, collect)

    @torch.no_grad()
    def gradient_energy(self, field, collect=True):
        grad = torch.empty_like(field)
        return grad, self._apply(field, grad, 1., False, collect)

    @torch.no_grad()
    def energy(self, field):
        delta = field - self.reference
        return self.e0 + (self.g0 * delta + .5 * self.column_mass[:, None, None] * delta.square()).sum()


def verify_majorizer_step(exact_before, exact_after, surrogate_after):
    """Fail closed if finite precision or a truncated solve violates descent."""
    values = torch.stack((exact_before, exact_after, surrogate_after))
    if not bool(torch.isfinite(values).all()):
        raise RuntimeError('Nonfinite image-MM energy audit')
    before, after, surrogate = map(float, values)
    tolerance = 2e-6 * max(1., abs(before), abs(after), abs(surrogate))
    if after > before + tolerance or surrogate > before + tolerance or after > surrogate + tolerance:
        raise RuntimeError('Image-MM descent/upper-bound guard failed: ' + str((before, after, surrogate)))
    return dict(passed=True, exact_before=before, exact_after=after, surrogate_after=surrogate,
        exact_decrease=before-after, surrogate_gap=surrogate-after, numerical_tolerance=tolerance)
