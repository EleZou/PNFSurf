"""Optional CSR node-owned joint moments; no atomics or neighborhood clipping."""
import torch
import triton
import triton.language as tl
from pnfsurf_optim import symmetric_six


@torch.no_grad()
def build_adjacency(src,dst,n):
    nodes=torch.cat((src,dst))
    order=torch.argsort(nodes,stable=True)
    edge=torch.arange(src.numel(),device=src.device)
    neighbors=torch.cat((dst,src))[order].contiguous()
    edge_index=torch.cat((edge,edge))[order].contiguous()
    counts=torch.bincount(nodes,minlength=n)
    offsets=torch.cat((counts.new_zeros(1),counts.cumsum(0))).contiguous()
    return offsets,neighbors,edge_index


@triton.jit
def _moments(xyz,offsets,neighbors,edge_index,weights,out,n,scale,
             WEIGHTED:tl.constexpr,ROWS:tl.constexpr,COLS:tl.constexpr,WIDTH:tl.constexpr):
    node=tl.program_id(0)*ROWS+tl.arange(0,ROWS)
    valid=node<n
    start=tl.load(offsets+node,valid,0);end=tl.load(offsets+node+1,valid,0)
    x=tl.load(xyz+node*3,valid,0.);y=tl.load(xyz+node*3+1,valid,0.);z=tl.load(xyz+node*3+2,valid,0.)
    s0=tl.full((ROWS,),0.,tl.float32);s1=s0;s2=s0;s3=s0;s4=s0;s5=s0;s6=s0;s7=s0;s8=s0;s9=s0;s10=s0
    u0=s0;u1=s0;u2=s0;u3=s0;u4=s0;u5=s0
    length=tl.max(end-start,0)
    for block in range(tl.cdiv(length,COLS)):
        pos=start[:,None]+block*COLS+tl.arange(0,COLS)[None,:]
        mask=valid[:,None] & (pos<end[:,None])
        other=tl.load(neighbors+pos,mask,0)
        dx=(tl.load(xyz+other*3,mask,0.)-x[:,None])/scale
        dy=(tl.load(xyz+other*3+1,mask,0.)-y[:,None])/scale
        dz=(tl.load(xyz+other*3+2,mask,0.)-z[:,None])/scale
        if WEIGHTED:
            edge=tl.load(edge_index+pos,mask,0)
            w=tl.load(weights+edge,mask,0.)
        else:
            w=mask.to(tl.float32)
        s0+=tl.sum(w*dx,1);s1+=tl.sum(w*dy,1);s2+=tl.sum(w*dz,1)
        s3+=tl.sum(w*dx*dx,1);s4+=tl.sum(w*dx*dy,1);s5+=tl.sum(w*dx*dz,1)
        s6+=tl.sum(w*dy*dy,1);s7+=tl.sum(w*dy*dz,1);s8+=tl.sum(w*dz*dz,1)
        s9+=tl.sum(w,1);s10+=tl.sum(w*w,1)
        if WEIGHTED:
            u0+=tl.sum(tl.where(mask,dx*dx,0.),1);u1+=tl.sum(tl.where(mask,dx*dy,0.),1)
            u2+=tl.sum(tl.where(mask,dx*dz,0.),1);u3+=tl.sum(tl.where(mask,dy*dy,0.),1)
            u4+=tl.sum(tl.where(mask,dy*dz,0.),1);u5+=tl.sum(tl.where(mask,dz*dz,0.),1)
    mass=tl.maximum(s9,1e-12)
    tl.store(out+node*WIDTH,s0/mass,valid);tl.store(out+node*WIDTH+1,s1/mass,valid);tl.store(out+node*WIDTH+2,s2/mass,valid)
    tl.store(out+node*WIDTH+3,s3/mass,valid);tl.store(out+node*WIDTH+4,s4/mass,valid);tl.store(out+node*WIDTH+5,s5/mass,valid)
    tl.store(out+node*WIDTH+6,s6/mass,valid);tl.store(out+node*WIDTH+7,s7/mass,valid);tl.store(out+node*WIDTH+8,s8/mass,valid)
    tl.store(out+node*WIDTH+9,s9*s9/tl.maximum(s10,1e-12),valid);tl.store(out+node*WIDTH+10,end-start,valid)
    if WEIGHTED:
        degree=tl.maximum(end-start,1)
        tl.store(out+node*WIDTH+11,u0/degree,valid);tl.store(out+node*WIDTH+12,u1/degree,valid);tl.store(out+node*WIDTH+13,u2/degree,valid)
        tl.store(out+node*WIDTH+14,u3/degree,valid);tl.store(out+node*WIDTH+15,u4/degree,valid);tl.store(out+node*WIDTH+16,u5/degree,valid)


@torch.no_grad()
def csr_joint_moments(xyz,adjacency,scale,weights=None):
    if not xyz.is_cuda or xyz.dtype!=torch.float32 or not xyz.is_contiguous():
        raise ValueError('CSR moments require contiguous CUDA FP32 xyz')
    offsets,neighbors,edge_index=adjacency
    width=17 if weights is not None else 11
    output=xyz.new_empty((xyz.shape[0],width))
    _moments[(triton.cdiv(xyz.shape[0],8),)](xyz,offsets,neighbors,edge_index,
        weights if weights is not None else xyz,output,xyz.shape[0],float(scale),
        WEIGHTED=weights is not None,ROWS=8,COLS=32,WIDTH=width,num_warps=4)
    second=symmetric_six(output[:,3:9])
    scatter=symmetric_six(output[:,11:17]) if weights is not None else second
    return scatter,output[:,10],output[:,:3],second,output[:,9]
