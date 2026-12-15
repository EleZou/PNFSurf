"""Detached PNF-only statistics, confidence routing and safe warm starts."""
import torch


class TangentConfidenceView:
    """Expose another detached PNF confidence without changing a loss formula."""
    def __init__(self, gaussians, confidence):
        self.gaussians = gaussians
        self._pnfsurf_confidence = confidence.detach()

    def __getattr__(self, name):
        return getattr(self.gaussians, name)


@torch.no_grad()
def joint_moments(xyz, src, dst, scale, chunk_size, weights=None):
    """One edge traversal; unweighted S and optionally weighted C statistics.

    Return S, degree, mean, second moment, effective support. Six symmetric
    second-moment channels suffice. No edges or cameras are dropped.
    """
    n = xyz.shape[0]
    weighted = weights is not None
    width = 18 if weighted else 12
    accum = xyz.new_zeros((n, width))
    for begin in range(0, src.numel(), chunk_size):
        si, di = src[begin:begin+chunk_size], dst[begin:begin+chunk_size]
        d = (xyz[di]-xyz[si])/scale
        x,y,z = d.unbind(-1)
        second = torch.stack((x*x,x*y,x*z,y*y,y*z,z*z),-1)
        w = torch.ones_like(x) if weights is None else weights[begin:begin+chunk_size].detach()
        signed = torch.cat((d*w[:,None],second*w[:,None],w[:,None],w.square()[:,None],torch.ones_like(w[:,None])),1)
        if weighted:
            signed = torch.cat((signed,second),1)
        accum.index_add_(0,si,signed)
        signed[:, :3].neg_()
        accum.index_add_(0,di,signed)
    mass = accum[:,9].clamp_min(1e-12)
    degree = accum[:,11]
    mean = accum[:,:3]/mass[:,None]
    second = symmetric_six(accum[:,3:9]/mass[:,None])
    scatter = symmetric_six(accum[:,12:18]/degree.clamp_min(1)[:,None]) if weighted else second
    effective = accum[:,9].square()/accum[:,10].clamp_min(1e-12)
    return scatter,degree,mean,second,effective


def symmetric_six(six):
    a,b,c,d,e,f = six.unbind(-1)
    return torch.stack((a,b,c,b,d,e,c,e,f),-1).reshape(-1,3,3)


@torch.no_grad()
def robust_stat_weights(preliminary, radiance, xyz, src, dst, scale, previous=None, residual_strength=0., chunk_size=500000):
    """Fixed nonnegative existing graph gates, optional previous-PNF residual.

    Residual weights never change within the inner convex solve. No GT input.
    """
    result = preliminary.detach().clamp_min(0)
    if radiance is not None:
        result = result * radiance.detach().clamp(0,1)
    if previous is not None and previous.shape==(xyz.shape[0],3,3) and residual_strength>0:
        result = result.clone()
        for begin in range(0,src.numel(),chunk_size):
            si,di=src[begin:begin+chunk_size],dst[begin:begin+chunk_size]
            delta=(xyz[di]-xyz[si])/scale
            m=.5*(previous[si]+previous[di]).detach()
            r=torch.einsum('bi,bij,bj->b',delta,m,delta).clamp_min(0)
            normalized=r/delta.square().sum(-1).clamp_min(1e-8)
            result[begin:begin+chunk_size] *= 1-residual_strength+residual_strength/(1+normalized/.15)
    return result.detach()


@torch.no_grad()
def split_normal_support(pca_support, previous, degree, chunk_size=32768):
    """Preserve a reliable existing PNF axis at a mixed-covariance boundary."""
    if previous is None or previous.shape!=(degree.shape[0],3,3):
        return pca_support
    # Same cuSOLVER FP32 operation, bounded scratch even with millions of
    # Gaussians. Avoid the unchunked eigensolver's multi-GiB workspace.
    result = torch.empty_like(pca_support)
    chunk_size = max(1, int(chunk_size))
    for begin in range(0, len(previous), chunk_size):
        end = min(begin + chunk_size, len(previous))
        current = previous[begin:end]
        values = torch.linalg.eigvalsh(.5*(current+current.transpose(-1,-2)))
        prior = (values[:,2]-values[:,1]).clamp(0,1)*(degree[begin:end]>=4)
        result[begin:end] = torch.maximum(pca_support[begin:end], prior)
    return result.detach()


@torch.no_grad()
def boundary_smooth_support(support, axes, src, dst, strength):
    q=torch.sqrt(support[src].clamp(0,1)*support[dst].clamp(0,1))
    alignment=(axes[src]*axes[dst]).sum(-1).square().clamp(0,1)
    return (1-strength+strength*q*alignment).detach()


@torch.no_grad()
def safe_prediction(initial, previous, beta, project, objective):
    """Only accept finite feasible prediction if current objective improves."""
    record=dict(attempted=False,accepted=False,beta=beta)
    if previous is None or initial is None or previous.shape!=initial.shape:
        return initial,record
    if not torch.isfinite(previous).all() or not torch.isfinite(initial).all():
        return initial,record
    record['attempted']=True
    candidate=project(initial+beta*(initial-previous))
    original_value=objective(initial)
    predicted_value=objective(candidate)
    record.update(original_objective=float(original_value),predicted_objective=float(predicted_value))
    accepted=bool(torch.isfinite(predicted_value) & (predicted_value<original_value))
    record['accepted']=accepted
    return (candidate if accepted else initial),record
