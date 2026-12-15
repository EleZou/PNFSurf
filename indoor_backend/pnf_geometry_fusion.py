"""Full-graph FP32 CUDA fusion for PNF; no sampling or changed objective.

The reference paths remain selectable with PNFSURF_RUN_GEOMETRY_FUSION=0. Geometry
targets stay frozen during a solve, and tangent backward differentiates only
positions, exactly as the original detached-field PyTorch computation does.
"""
import os

import torch
import triton
import triton.language as tl


def enabled(part=None):
    return (os.environ.get('PNFSURF_RUN_GEOMETRY_FUSION','1')!='0'
            and (part is None or os.environ.get('PNFSURF_RUN_FUSED_'+part.upper(),
                                               '0' if part=='gradient' else '1')!='0'))


def supported(*tensors,contiguous=True):
    return all(t.is_cuda and (not contiguous or t.is_contiguous()) and t.dtype==torch.float32 for t in tensors)


@triton.jit
def _statistics(X,Src,Dst,Preliminary,Radiance,Previous,Axis,Accum,E,Scale,Strength,
                WEIGHTED:tl.constexpr,RADIANCE:tl.constexpr,PREVIOUS:tl.constexpr,
                DISPERSION:tl.constexpr,WIDTH:tl.constexpr,B:tl.constexpr):
    e=tl.program_id(0)*B+tl.arange(0,B);valid=e<E
    i=tl.load(Src+e,valid,0);j=tl.load(Dst+e,valid,0)
    x=(tl.load(X+j*3,valid,0.)-tl.load(X+i*3,valid,0.))/Scale
    y=(tl.load(X+j*3+1,valid,0.)-tl.load(X+i*3+1,valid,0.))/Scale
    z=(tl.load(X+j*3+2,valid,0.)-tl.load(X+i*3+2,valid,0.))/Scale
    w=tl.full((B,),1.,tl.float32)
    if WEIGHTED:
        w=tl.maximum(tl.load(Preliminary+e,valid,0.),0.)
        if RADIANCE:w=w*tl.minimum(tl.maximum(tl.load(Radiance+e,valid,0.),0.),1.)
        if PREVIOUS:
            m0=.5*(tl.load(Previous+i*9,valid,0.)+tl.load(Previous+j*9,valid,0.))
            m1=.5*(tl.load(Previous+i*9+1,valid,0.)+tl.load(Previous+j*9+1,valid,0.))
            m2=.5*(tl.load(Previous+i*9+2,valid,0.)+tl.load(Previous+j*9+2,valid,0.))
            m3=.5*(tl.load(Previous+i*9+3,valid,0.)+tl.load(Previous+j*9+3,valid,0.))
            m4=.5*(tl.load(Previous+i*9+4,valid,0.)+tl.load(Previous+j*9+4,valid,0.))
            m5=.5*(tl.load(Previous+i*9+5,valid,0.)+tl.load(Previous+j*9+5,valid,0.))
            m6=.5*(tl.load(Previous+i*9+6,valid,0.)+tl.load(Previous+j*9+6,valid,0.))
            m7=.5*(tl.load(Previous+i*9+7,valid,0.)+tl.load(Previous+j*9+7,valid,0.))
            m8=.5*(tl.load(Previous+i*9+8,valid,0.)+tl.load(Previous+j*9+8,valid,0.))
            r=tl.maximum((x*m0+y*m3+z*m6)*x+(x*m1+y*m4+z*m7)*y+(x*m2+y*m5+z*m8)*z,0.)
            normalized=r/tl.maximum((x*x+y*y)+z*z,1e-8)
            w=w*(1.-Strength+Strength/(1.+normalized/.15))
    for c in tl.static_range(12):
        if c==0:v=x*w
        elif c==1:v=y*w
        elif c==2:v=z*w
        elif c==3:v=(x*x)*w
        elif c==4:v=(x*y)*w
        elif c==5:v=(x*z)*w
        elif c==6:v=(y*y)*w
        elif c==7:v=(y*z)*w
        elif c==8:v=(z*z)*w
        elif c==9:v=w
        elif c==10:v=w*w
        else:v=tl.full((B,),1.,tl.float32)
        tl.atomic_add(Accum+i*WIDTH+c,v,valid)
        if c<3:tl.atomic_add(Accum+j*WIDTH+c,-v,valid)
        else:tl.atomic_add(Accum+j*WIDTH+c,v,valid)
    if WEIGHTED:
        for c in tl.static_range(6):
            if c==0:v=x*x
            elif c==1:v=x*y
            elif c==2:v=x*z
            elif c==3:v=y*y
            elif c==4:v=y*z
            else:v=z*z
            tl.atomic_add(Accum+i*WIDTH+12+c,v,valid)
            tl.atomic_add(Accum+j*WIDTH+12+c,v,valid)
    if DISPERSION:
        a=tl.load(Axis+i*3,valid,0.)*tl.load(Axis+j*3,valid,0.)
        b=tl.load(Axis+i*3+1,valid,0.)*tl.load(Axis+j*3+1,valid,0.)
        c=tl.load(Axis+i*3+2,valid,0.)*tl.load(Axis+j*3+2,valid,0.)
        dot=(a+c)+b
        gate=tl.minimum(tl.maximum(dot*dot,0.),1.)
        mass=tl.maximum(tl.load(Preliminary+e,valid,0.),0.)
        value=(1.-gate)*mass
        tl.atomic_add(Accum+i*WIDTH+WIDTH-2,value,valid)
        tl.atomic_add(Accum+j*WIDTH+WIDTH-2,value,valid)
        tl.atomic_add(Accum+i*WIDTH+WIDTH-1,mass,valid)
        tl.atomic_add(Accum+j*WIDTH+WIDTH-1,mass,valid)


@triton.jit
def _finalize_statistics(A,Scatter,Degree,Mean,Second,Effective,Dispersion,N,
                         WEIGHTED:tl.constexpr,DISPERSION:tl.constexpr,
                         WIDTH:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B);mask=i<N
    mass=tl.load(A+i*WIDTH+9,mask,0.);safe=tl.maximum(mass,1e-12)
    degree=tl.load(A+i*WIDTH+11,mask,0.)
    square=tl.load(A+i*WIDTH+10,mask,0.)
    tl.store(Degree+i,degree,mask);tl.store(Effective+i,mass*mass/tl.maximum(square,1e-12),mask)
    for c in tl.static_range(3):tl.store(Mean+i*3+c,tl.load(A+i*WIDTH+c,mask,0.)/safe,mask)
    for c in tl.static_range(9):
        if c==0:k=0
        elif c==1:k=1
        elif c==3:k=1
        elif c==2:k=2
        elif c==6:k=2
        elif c==4:k=3
        elif c==5:k=4
        elif c==7:k=4
        else:k=5
        tl.store(Second+i*9+c,tl.load(A+i*WIDTH+3+k,mask,0.)/safe,mask)
        if WEIGHTED:
            tl.store(Scatter+i*9+c,tl.load(A+i*WIDTH+12+k,mask,0.)/tl.maximum(degree,1.),mask)
    if DISPERSION:
        total=tl.load(A+i*WIDTH+WIDTH-2,mask,0.)
        denominator=tl.load(A+i*WIDTH+WIDTH-1,mask,0.)
        tl.store(Dispersion+i,total/tl.maximum(denominator,1e-6),mask)


@torch.no_grad()
def statistics(xyz,src,dst,scale,preliminary,radiance=None,previous=None,
               residual_strength=0.,weighted=True,axes=None,owner=None):
    # Sparse-only/bootstrap models may retain column-major PLY tensor strides.
    xyz=xyz.contiguous();src=src.contiguous();dst=dst.contiguous();preliminary=preliminary.contiguous()
    radiance=None if radiance is None else radiance.contiguous()
    previous=None if previous is None else previous.contiguous()
    axes=None if axes is None else axes.contiguous()
    if os.environ.get('PNFSURF_RUN_FUSED_STATISTICS_BACKEND','csr')=='csr':
        from pnf_geometry_statistics import statistics as csr_statistics
        return csr_statistics(xyz,src,dst,scale,preliminary,radiance,previous,
                              residual_strength,weighted,axes,owner)
    scale=float(scale)
    n=len(xyz);has_previous=(weighted and previous is not None
        and previous.shape==(n,3,3) and residual_strength>0)
    has_axes=axes is not None
    width=(18 if weighted else 12)+(2 if has_axes else 0)
    accum=xyz.new_zeros((n,width));scatter=xyz.new_empty((n,3,3))
    second=xyz.new_empty((n,3,3));degree=xyz.new_empty(n);mean=torch.empty_like(xyz)
    effective=xyz.new_empty(n);dispersion=xyz.new_empty(n) if has_axes else xyz.new_empty(0)
    if len(src):
        _statistics[(triton.cdiv(len(src),128),)](xyz,src,dst,preliminary,
            radiance if radiance is not None else xyz,previous if has_previous else xyz,
            axes if has_axes else xyz,accum,len(src),scale,float(residual_strength),
            WEIGHTED=weighted,RADIANCE=radiance is not None,PREVIOUS=has_previous,
            DISPERSION=has_axes,WIDTH=width,B=128,num_warps=4)
    if n:
        _finalize_statistics[(triton.cdiv(n,128),)](accum,scatter,degree,mean,second,effective,
            dispersion,n,WEIGHTED=weighted,DISPERSION=has_axes,WIDTH=width,B=128,
            num_warps=4)
    return (scatter if weighted else second,degree,mean,second,effective),dispersion


@triton.jit
def _adjacency_count(Src,Dst,Counts,E,B:tl.constexpr):
    e=tl.program_id(0)*B+tl.arange(0,B);mask=e<E
    i=tl.load(Src+e,mask,0);j=tl.load(Dst+e,mask,0)
    tl.atomic_add(Counts+i,1,mask);tl.atomic_add(Counts+j,1,mask)


@triton.jit
def _adjacency_fill(Src,Dst,Cursor,Edges,E,B:tl.constexpr):
    e=tl.program_id(0)*B+tl.arange(0,B);mask=e<E
    i=tl.load(Src+e,mask,0);j=tl.load(Dst+e,mask,0)
    a=tl.atomic_add(Cursor+i,1,mask);b=tl.atomic_add(Cursor+j,1,mask)
    tl.store(Edges+a,e.to(tl.int32)*2,mask);tl.store(Edges+b,e.to(tl.int32)*2+1,mask)


@torch.no_grad()
def adjacency(owner,src,dst,n):
    previous=getattr(owner,'_fused_geometry_adjacency',None)
    version=(src._version,dst._version,n)
    if previous is not None and previous[0] is src and previous[1] is dst and previous[2]==version:
        return previous[3:]
    counts=torch.zeros(n,device=src.device,dtype=torch.int32)
    if len(src):_adjacency_count[(triton.cdiv(len(src),256),)](src,dst,counts,len(src),B=256)
    offsets=torch.empty(n+1,device=src.device,dtype=torch.int32);offsets[0]=0
    torch.cumsum(counts,dim=0,dtype=torch.int32,out=offsets[1:])
    edges=torch.empty(2*len(src),device=src.device,dtype=torch.int32)
    if len(src):
        cursor=offsets[:-1].clone()
        _adjacency_fill[(triton.cdiv(len(src),256),)](src,dst,cursor,edges,len(src),B=256)
    owner._fused_geometry_adjacency=(src,dst,version,offsets,edges)
    return offsets,edges


@triton.jit
def _tangent_values(X,Field,Src,Dst,Weight,Smooth,Confidence,Curvature,Support,
                    e,mask,Scale,Deadzone,SMOOTH:tl.constexpr,CURVE:tl.constexpr,
                    PRIOR:tl.constexpr,GLOBAL:tl.constexpr,Threshold):
    i=tl.load(Src+e,mask,0);j=tl.load(Dst+e,mask,0)
    x=(tl.load(X+j*3,mask,0.)-tl.load(X+i*3,mask,0.))/Scale
    y=(tl.load(X+j*3+1,mask,0.)-tl.load(X+i*3+1,mask,0.))/Scale
    z=(tl.load(X+j*3+2,mask,0.)-tl.load(X+i*3+2,mask,0.))/Scale
    m0=.5*(tl.load(Field+i*9,mask,0.)+tl.load(Field+j*9,mask,0.))
    m1=.5*(tl.load(Field+i*9+1,mask,0.)+tl.load(Field+j*9+1,mask,0.))
    m2=.5*(tl.load(Field+i*9+2,mask,0.)+tl.load(Field+j*9+2,mask,0.))
    m3=.5*(tl.load(Field+i*9+3,mask,0.)+tl.load(Field+j*9+3,mask,0.))
    m4=.5*(tl.load(Field+i*9+4,mask,0.)+tl.load(Field+j*9+4,mask,0.))
    m5=.5*(tl.load(Field+i*9+5,mask,0.)+tl.load(Field+j*9+5,mask,0.))
    m6=.5*(tl.load(Field+i*9+6,mask,0.)+tl.load(Field+j*9+6,mask,0.))
    m7=.5*(tl.load(Field+i*9+7,mask,0.)+tl.load(Field+j*9+7,mask,0.))
    m8=.5*(tl.load(Field+i*9+8,mask,0.)+tl.load(Field+j*9+8,mask,0.))
    a=x*m0+y*m3+z*m6;b=x*m1+y*m4+z*m7;c=x*m2+y*m5+z*m8
    r=(a*x+b*y)+c*z
    curve=tl.full(r.shape,0.,tl.float32)
    if CURVE:curve=Deadzone*tl.load(Curvature+e,mask,0.)
    raw=r-curve*((x*x+y*y)+z*z)
    if Deadzone>0.:r=tl.maximum(raw,0.)
    ci=tl.minimum(tl.maximum(tl.load(Confidence+i,mask,0.),0.),1.)
    cj=tl.minimum(tl.maximum(tl.load(Confidence+j,mask,0.),0.),1.)
    w=tl.load(Weight+e,mask,0.)
    if SMOOTH:w=w*tl.load(Smooth+e,mask,1.)
    w=w*tl.sqrt(tl.maximum(ci,.05)*tl.maximum(cj,.05))
    if PRIOR:
        support=tl.minimum(tl.load(Support+i,mask,0.),tl.load(Support+j,mask,0.))
        support=tl.minimum(tl.maximum(support,0.),1.)
        if GLOBAL:w=w*(support>=Threshold).to(tl.float32)
        else:w=w*(.25+.75*support)
    gx=(2.*m0*x+(m1+m3)*y)+(m2+m6)*z-2.*curve*x
    gy=((m3+m1)*x+2.*m4*y)+(m5+m7)*z-2.*curve*y
    gz=((m6+m2)*x+(m7+m5)*y)+2.*m8*z-2.*curve*z
    if Deadzone>0.:
        gx=tl.where(raw>=0.,gx,0.);gy=tl.where(raw>=0.,gy,0.);gz=tl.where(raw>=0.,gz,0.)
    return i,j,r,w,gx,gy,gz


@triton.jit
def _tangent_forward(X,Field,Src,Dst,Weight,Smooth,Confidence,Curvature,Support,
                      Partial,E,Scale,Deadzone,Robust,Threshold,
                      SMOOTH:tl.constexpr,CURVE:tl.constexpr,PRIOR:tl.constexpr,
                      GLOBAL:tl.constexpr,B:tl.constexpr):
    e=tl.program_id(0)*B+tl.arange(0,B);mask=e<E
    i,j,r,w,gx,gy,gz=_tangent_values(X,Field,Src,Dst,Weight,Smooth,Confidence,Curvature,
        Support,e,mask,Scale,Deadzone,SMOOTH,CURVE,PRIOR,GLOBAL,Threshold)
    loss=w*(tl.sqrt(r*r+Robust*Robust)-Robust)
    tl.store(Partial+tl.program_id(0)*2,tl.sum(tl.where(mask,loss,0.),0))
    tl.store(Partial+tl.program_id(0)*2+1,tl.sum(tl.where(mask,w,0.),0))


@triton.jit
def _tangent_backward(X,Field,Src,Dst,Weight,Smooth,Confidence,Curvature,Support,
                       Mass,Upstream,Gradient,E,Scale,Deadzone,Robust,Threshold,
                       SMOOTH:tl.constexpr,CURVE:tl.constexpr,PRIOR:tl.constexpr,
                       GLOBAL:tl.constexpr,B:tl.constexpr):
    e=tl.program_id(0)*B+tl.arange(0,B);mask=e<E
    i,j,r,w,gx,gy,gz=_tangent_values(X,Field,Src,Dst,Weight,Smooth,Confidence,Curvature,
        Support,e,mask,Scale,Deadzone,SMOOTH,CURVE,PRIOR,GLOBAL,Threshold)
    factor=tl.load(Upstream)/tl.maximum(tl.load(Mass),1e-6)*w*r/tl.sqrt(r*r+Robust*Robust)/Scale
    gx=gx*factor;gy=gy*factor;gz=gz*factor
    tl.atomic_add(Gradient+i*3,-gx,mask);tl.atomic_add(Gradient+j*3,gx,mask)
    tl.atomic_add(Gradient+i*3+1,-gy,mask);tl.atomic_add(Gradient+j*3+1,gy,mask)
    tl.atomic_add(Gradient+i*3+2,-gz,mask);tl.atomic_add(Gradient+j*3+2,gz,mask)


class _Tangent(torch.autograd.Function):
    @staticmethod
    def forward(ctx,xyz,field,src,dst,weight,smooth,confidence,curvature,support,
                scale,deadzone,robust,threshold,global_gate):
        flags=dict(SMOOTH=smooth.numel()==src.numel(),CURVE=curvature.numel()==src.numel(),
                   PRIOR=support.numel()==len(xyz),GLOBAL=global_gate,B=128)
        partial=xyz.new_empty((triton.cdiv(len(src),128),2))
        if len(src):
            _tangent_forward[(len(partial),)](xyz,field,src,dst,weight,smooth,confidence,curvature,
                support,partial,len(src),scale,deadzone,robust,threshold,**flags,num_warps=4)
        totals=partial.sum(0);loss=totals[0]/totals[1].clamp_min(1e-6)
        ctx.save_for_backward(xyz,field,src,dst,weight,smooth,confidence,curvature,support,totals[1])
        ctx.parameters=(scale,deadzone,robust,threshold,flags)
        return loss

    @staticmethod
    def backward(ctx,upstream):
        xyz,field,src,dst,weight,smooth,confidence,curvature,support,mass=ctx.saved_tensors
        scale,deadzone,robust,threshold,flags=ctx.parameters
        gradient=torch.zeros_like(xyz)
        if len(src):
            _tangent_backward[(triton.cdiv(len(src),128),)](xyz,field,src,dst,weight,smooth,confidence,
                curvature,support,mass,upstream.contiguous(),gradient,len(src),scale,deadzone,
                robust,threshold,**flags,num_warps=4)
        return (gradient,)+(None,)*13


def tangent_loss(owner,gaussians):
    xyz=gaussians.get_xyz;field=gaussians._pnfsurf_field;src=owner.edge_src;dst=owner.edge_dst
    confidence=gaussians._pnfsurf_confidence;weight=owner.edge_weight
    if not enabled('tangent') or owner.robust_delta<=0 or not supported(xyz,field,confidence,weight,contiguous=False):
        return None
    if field.requires_grad or weight.requires_grad or confidence.requires_grad:
        return None
    smooth=owner.edge_geometry_smooth_weight;curve=owner.edge_geometry_curvature
    empty=xyz.new_empty(0)
    smooth=smooth if smooth is not None and smooth.shape==weight.shape else empty
    curve=curve if curve is not None and curve.shape==weight.shape else empty
    support=getattr(gaussians,'_ambi_prior_support',None)
    if not (owner.prior_support_gate and owner.prior_gate and support is not None
            and support.shape==confidence.shape):support=empty
    if not supported(smooth,curve,support,contiguous=False) or smooth.requires_grad or curve.requires_grad or support.requires_grad:
        return None
    return _Tangent.apply(xyz.contiguous(),field.contiguous(),src.contiguous(),dst.contiguous(),
        weight.contiguous(),smooth.contiguous(),confidence.contiguous(),curve.contiguous(),support.contiguous(),
        float(owner.scene_scale),float(owner.tangent_curvature_deadzone),float(owner.robust_delta),
        float(owner.tangent_prior_threshold),bool(owner.global_prior_gate))


def preflight():
    """Check the selected statistics/loss kernels without consuming RNG state."""
    if not enabled():return dict(enabled=False)
    from pnfsurf_optim import joint_moments,robust_stat_weights
    x=torch.tensor([[0.,0.,0.],[1.,.2,.1],[.1,1.,.3]],device='cuda')
    src=torch.tensor([0,0,1],device='cuda');dst=torch.tensor([1,2,2],device='cuda')
    field=torch.eye(3,device='cuda')[None].repeat(3,1,1)/3
    weight=torch.tensor([.7,.8,.9],device='cuda');ones=torch.ones(3,device='cuda')
    if enabled('stats'):
        actual,_=statistics(x,src,dst,1.7,weight,ones,field,.1,True)
        fixed=robust_stat_weights(weight,ones,x,src,dst,1.7,field,.1)
        reference=joint_moments(x,src,dst,1.7,100,fixed)
        for a,b in zip(actual,reference):torch.testing.assert_close(a,b,rtol=3e-5,atol=2e-6)
    if enabled('tangent'):
        with torch.enable_grad():
            x=x.detach().requires_grad_();empty=x.new_empty(0)
            actual=_Tangent.apply(x,field,src,dst,weight,ones,ones,empty,empty,1.7,0.,.01,.5,False)
            delta=(x[dst]-x[src])/1.7;midpoint=.5*(field[src]+field[dst])
            residual=torch.einsum('ei,eij,ej->e',delta,midpoint,delta)
            reference=(weight*(torch.sqrt(residual.square()+.01**2)-.01)).sum()/weight.sum()
            ag=torch.autograd.grad(actual,x)[0];rg=torch.autograd.grad(reference,x)[0]
            torch.testing.assert_close(actual,reference,rtol=3e-5,atol=2e-6)
            torch.testing.assert_close(ag,rg,rtol=3e-5,atol=2e-6)
    return dict(passed=True,enabled=True,statistics=enabled('stats'),tangent=enabled('tangent'),
                gradient_experiments=enabled('gradient'),rng_consumed=False,
                precision='original_fp32',views_subsampled=False,edges_subsampled=False)
