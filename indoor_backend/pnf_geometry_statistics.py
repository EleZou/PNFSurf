"""Node-owned full joint moments and dispersion, with no float atomics."""
from types import SimpleNamespace
import torch
import triton
import triton.language as tl
from pnf_geometry_fusion import adjacency


@triton.jit
def _weights(X,Src,Dst,Preliminary,Radiance,Previous,Out,E,Scale,Strength,
             WEIGHTED:tl.constexpr,RADIANCE:tl.constexpr,PREVIOUS:tl.constexpr,B:tl.constexpr):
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
    tl.store(Out+e,w,valid)


@triton.jit
def _moments(X,Axis,Src,Dst,Offsets,Edges,Weights,Preliminary,Scatter,Degree,Mean,
             Second,Effective,Dispersion,N,Scale,WEIGHTED:tl.constexpr,
             DISPERSION:tl.constexpr,ROWS:tl.constexpr,COLS:tl.constexpr):
    node=tl.program_id(0)*ROWS+tl.arange(0,ROWS);valid=node<N
    begin=tl.load(Offsets+node,valid,0);end=tl.load(Offsets+node+1,valid,0)
    length=0
    for r in tl.static_range(ROWS):
        row=tl.program_id(0)*ROWS+r
        row_start=tl.load(Offsets+row,row<N,0);row_stop=tl.load(Offsets+row+1,row<N,0)
        length=tl.maximum(length,row_stop-row_start)
    x=tl.load(X+node*3,valid,0.);y=tl.load(X+node*3+1,valid,0.);z=tl.load(X+node*3+2,valid,0.)
    ax=x;ay=y;az=z
    if DISPERSION:
        ax=tl.load(Axis+node*3,valid,0.);ay=tl.load(Axis+node*3+1,valid,0.);az=tl.load(Axis+node*3+2,valid,0.)
    s0=tl.full((ROWS,),0.,tl.float32)
    s1=tl.full((ROWS,),0.,tl.float32)
    s2=tl.full((ROWS,),0.,tl.float32)
    s3=tl.full((ROWS,),0.,tl.float32)
    s4=tl.full((ROWS,),0.,tl.float32)
    s5=tl.full((ROWS,),0.,tl.float32)
    s6=tl.full((ROWS,),0.,tl.float32)
    s7=tl.full((ROWS,),0.,tl.float32)
    s8=tl.full((ROWS,),0.,tl.float32)
    s9=tl.full((ROWS,),0.,tl.float32)
    s10=tl.full((ROWS,),0.,tl.float32)
    u0=tl.full((ROWS,),0.,tl.float32)
    u1=tl.full((ROWS,),0.,tl.float32)
    u2=tl.full((ROWS,),0.,tl.float32)
    u3=tl.full((ROWS,),0.,tl.float32)
    u4=tl.full((ROWS,),0.,tl.float32)
    u5=tl.full((ROWS,),0.,tl.float32)
    ds=tl.full((ROWS,),0.,tl.float32);dm=ds
    for block in range(tl.cdiv(length,COLS)):
        pos=begin[:,None]+block*COLS+tl.arange(0,COLS)[None,:]
        mask=valid[:,None] & (pos<end[:,None])
        packed=tl.load(Edges+pos,mask,0);edge=(packed>>1).to(tl.int64)
        si=tl.load(Src+edge,mask,0);di=tl.load(Dst+edge,mask,0)
        other=tl.where((packed&1)!=0,si,di)
        dx=(tl.load(X+other*3,mask,0.)-x[:,None])/Scale
        dy=(tl.load(X+other*3+1,mask,0.)-y[:,None])/Scale
        dz=(tl.load(X+other*3+2,mask,0.)-z[:,None])/Scale
        if WEIGHTED:w=tl.load(Weights+edge,mask,0.)
        else:w=mask.to(tl.float32)
        s0+=tl.sum(dx*w,1);s1+=tl.sum(dy*w,1);s2+=tl.sum(dz*w,1)
        s3+=tl.sum((dx*dx)*w,1)
        s4+=tl.sum((dx*dy)*w,1)
        s5+=tl.sum((dx*dz)*w,1)
        s6+=tl.sum((dy*dy)*w,1)
        s7+=tl.sum((dy*dz)*w,1)
        s8+=tl.sum((dz*dz)*w,1)
        s9+=tl.sum(w,1);s10+=tl.sum(w*w,1)
        if WEIGHTED:
            u0+=tl.sum(tl.where(mask,dx*dx,0.),1)
            u1+=tl.sum(tl.where(mask,dx*dy,0.),1)
            u2+=tl.sum(tl.where(mask,dx*dz,0.),1)
            u3+=tl.sum(tl.where(mask,dy*dy,0.),1)
            u4+=tl.sum(tl.where(mask,dy*dz,0.),1)
            u5+=tl.sum(tl.where(mask,dz*dz,0.),1)
        if DISPERSION:
            a=ax[:,None]*tl.load(Axis+other*3,mask,0.)
            b=ay[:,None]*tl.load(Axis+other*3+1,mask,0.)
            c=az[:,None]*tl.load(Axis+other*3+2,mask,0.)
            dot=(a+c)+b;compatibility=tl.minimum(tl.maximum(dot*dot,0.),1.)
            pre=tl.maximum(tl.load(Preliminary+edge,mask,0.),0.)
            ds+=tl.sum((1.-compatibility)*pre,1);dm+=tl.sum(pre,1)
    mass=tl.maximum(s9,1e-12);degree=end-begin
    tl.store(Mean+node*3,s0/mass,valid);tl.store(Mean+node*3+1,s1/mass,valid);tl.store(Mean+node*3+2,s2/mass,valid)
    tl.store(Degree+node,degree.to(tl.float32),valid)
    tl.store(Effective+node,s9*s9/tl.maximum(s10,1e-12),valid)
    if DISPERSION:tl.store(Dispersion+node,ds/tl.maximum(dm,1e-6),valid)
    tl.store(Second+node*9+0,s3/mass,valid)
    if WEIGHTED:tl.store(Scatter+node*9+0,u0/tl.maximum(degree,1),valid)
    tl.store(Second+node*9+1,s4/mass,valid)
    if WEIGHTED:tl.store(Scatter+node*9+1,u1/tl.maximum(degree,1),valid)
    tl.store(Second+node*9+2,s5/mass,valid)
    if WEIGHTED:tl.store(Scatter+node*9+2,u2/tl.maximum(degree,1),valid)
    tl.store(Second+node*9+3,s4/mass,valid)
    if WEIGHTED:tl.store(Scatter+node*9+3,u1/tl.maximum(degree,1),valid)
    tl.store(Second+node*9+4,s6/mass,valid)
    if WEIGHTED:tl.store(Scatter+node*9+4,u3/tl.maximum(degree,1),valid)
    tl.store(Second+node*9+5,s7/mass,valid)
    if WEIGHTED:tl.store(Scatter+node*9+5,u4/tl.maximum(degree,1),valid)
    tl.store(Second+node*9+6,s5/mass,valid)
    if WEIGHTED:tl.store(Scatter+node*9+6,u2/tl.maximum(degree,1),valid)
    tl.store(Second+node*9+7,s7/mass,valid)
    if WEIGHTED:tl.store(Scatter+node*9+7,u4/tl.maximum(degree,1),valid)
    tl.store(Second+node*9+8,s8/mass,valid)
    if WEIGHTED:tl.store(Scatter+node*9+8,u5/tl.maximum(degree,1),valid)


@torch.no_grad()
def statistics(xyz,src,dst,scale,preliminary,radiance=None,previous=None,
               residual_strength=0.,weighted=True,axes=None,owner=None):
    n=len(xyz);owner=SimpleNamespace() if owner is None else owner
    offsets,edges=adjacency(owner,src,dst,n)
    previous_valid=weighted and previous is not None and previous.shape==(n,3,3) and residual_strength>0
    weights=xyz.new_empty(len(src)) if weighted else xyz
    if weighted and len(src):
        _weights[(triton.cdiv(len(src),128),)](xyz,src,dst,preliminary,
            radiance if radiance is not None else xyz,previous if previous_valid else xyz,
            weights,len(src),float(scale),float(residual_strength),WEIGHTED=True,
            RADIANCE=radiance is not None,PREVIOUS=previous_valid,B=128,num_warps=4)
    scatter=xyz.new_empty((n,3,3));second=torch.empty_like(scatter);degree=xyz.new_empty(n)
    mean=torch.empty_like(xyz);effective=xyz.new_empty(n);dispersion=xyz.new_empty(n) if axes is not None else xyz.new_empty(0)
    if n:
        _moments[(triton.cdiv(n,8),)](xyz,axes if axes is not None else xyz,src,dst,offsets,edges,
            weights,preliminary,scatter,degree,mean,second,effective,dispersion,n,float(scale),
            WEIGHTED=weighted,DISPERSION=axes is not None,ROWS=8,COLS=16,num_warps=4)
    return (scatter if weighted else second,degree,mean,second,effective),dispersion
