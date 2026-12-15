"""Node-owned full PNF geometry gradient; no endpoint float atomics."""
import os
import torch
import triton
import triton.language as tl
import triton.language.libdevice as libdevice
from pnf_geometry_fusion import enabled,supported,adjacency


@triton.jit
def _gradient(Field,Anchor,Rho,Gamma,Src,Dst,Weight,Smooth,Direction,Offsets,Edges,
              Output,Partial,N,beta_s,beta_t,beta_q,
              COLLECT_ENERGY:tl.constexpr,ROWS:tl.constexpr,COLS:tl.constexpr):
    node=tl.program_id(0)*ROWS+tl.arange(0,ROWS);valid=node<N
    begin=tl.load(Offsets+node,valid,0);end=tl.load(Offsets+node+1,valid,0)
    # Scalar row maximum avoids a SliceEncoding reduction bug in Triton 2.0.
    length=0
    for r in tl.static_range(ROWS):
        row=tl.program_id(0)*ROWS+r
        a=tl.load(Offsets+row,row<N,0);b=tl.load(Offsets+row+1,row<N,0)
        length=tl.maximum(length,b-a)
    current0=tl.load(Field+node*9+0,valid,0.)
    sum0=tl.full((ROWS,),0.,tl.float32)
    current1=tl.load(Field+node*9+1,valid,0.)
    sum1=tl.full((ROWS,),0.,tl.float32)
    current2=tl.load(Field+node*9+2,valid,0.)
    sum2=tl.full((ROWS,),0.,tl.float32)
    current3=tl.load(Field+node*9+3,valid,0.)
    sum3=tl.full((ROWS,),0.,tl.float32)
    current4=tl.load(Field+node*9+4,valid,0.)
    sum4=tl.full((ROWS,),0.,tl.float32)
    current5=tl.load(Field+node*9+5,valid,0.)
    sum5=tl.full((ROWS,),0.,tl.float32)
    current6=tl.load(Field+node*9+6,valid,0.)
    sum6=tl.full((ROWS,),0.,tl.float32)
    current7=tl.load(Field+node*9+7,valid,0.)
    sum7=tl.full((ROWS,),0.,tl.float32)
    current8=tl.load(Field+node*9+8,valid,0.)
    sum8=tl.full((ROWS,),0.,tl.float32)
    eh=tl.full((ROWS,),0.,tl.float32);et=eh;eq=eh
    for block in range(tl.cdiv(length,COLS)):
        slot=begin[:,None]+block*COLS+tl.arange(0,COLS)[None,:]
        edge_mask=valid[:,None] & (slot<end[:,None])
        encoded=tl.load(Edges+slot,edge_mask,0)
        edge=(encoded>>1).to(tl.int64);side=(encoded&1)!=0
        src=tl.load(Src+edge,edge_mask,0);dst=tl.load(Dst+edge,edge_mask,0)
        other=tl.where(side,src,dst)
        weight=tl.load(Weight+edge,edge_mask,0.)
        smooth=tl.load(Smooth+edge,edge_mask,0.)
        regularized=weight*smooth
        neighbor0=tl.load(Field+other*9+0,edge_mask,0.)
        mi0=tl.where(side,neighbor0,current0[:,None])
        mj0=tl.where(side,current0[:,None],neighbor0)
        neighbor1=tl.load(Field+other*9+1,edge_mask,0.)
        mi1=tl.where(side,neighbor1,current1[:,None])
        mj1=tl.where(side,current1[:,None],neighbor1)
        neighbor2=tl.load(Field+other*9+2,edge_mask,0.)
        mi2=tl.where(side,neighbor2,current2[:,None])
        mj2=tl.where(side,current2[:,None],neighbor2)
        neighbor3=tl.load(Field+other*9+3,edge_mask,0.)
        mi3=tl.where(side,neighbor3,current3[:,None])
        mj3=tl.where(side,current3[:,None],neighbor3)
        neighbor4=tl.load(Field+other*9+4,edge_mask,0.)
        mi4=tl.where(side,neighbor4,current4[:,None])
        mj4=tl.where(side,current4[:,None],neighbor4)
        neighbor5=tl.load(Field+other*9+5,edge_mask,0.)
        mi5=tl.where(side,neighbor5,current5[:,None])
        mj5=tl.where(side,current5[:,None],neighbor5)
        neighbor6=tl.load(Field+other*9+6,edge_mask,0.)
        mi6=tl.where(side,neighbor6,current6[:,None])
        mj6=tl.where(side,current6[:,None],neighbor6)
        neighbor7=tl.load(Field+other*9+7,edge_mask,0.)
        mi7=tl.where(side,neighbor7,current7[:,None])
        mj7=tl.where(side,current7[:,None],neighbor7)
        neighbor8=tl.load(Field+other*9+8,edge_mask,0.)
        mi8=tl.where(side,neighbor8,current8[:,None])
        mj8=tl.where(side,current8[:,None],neighbor8)
        d0=tl.load(Direction+edge*3+0,edge_mask,0.)
        d1=tl.load(Direction+edge*3+1,edge_mask,0.)
        d2=tl.load(Direction+edge*3+2,edge_mask,0.)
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

        value0=tl.where(side,-grad0+2.*tangent0,grad0)
        sum0+=tl.sum(tl.where(edge_mask,value0,0.),1)
        value1=tl.where(side,-grad1+2.*tangent1,grad1)
        sum1+=tl.sum(tl.where(edge_mask,value1,0.),1)
        value2=tl.where(side,-grad2+2.*tangent2,grad2)
        sum2+=tl.sum(tl.where(edge_mask,value2,0.),1)
        value3=tl.where(side,-grad3+2.*tangent3,grad3)
        sum3+=tl.sum(tl.where(edge_mask,value3,0.),1)
        value4=tl.where(side,-grad4+2.*tangent4,grad4)
        sum4+=tl.sum(tl.where(edge_mask,value4,0.),1)
        value5=tl.where(side,-grad5+2.*tangent5,grad5)
        sum5+=tl.sum(tl.where(edge_mask,value5,0.),1)
        value6=tl.where(side,-grad6+2.*tangent6,grad6)
        sum6+=tl.sum(tl.where(edge_mask,value6,0.),1)
        value7=tl.where(side,-grad7+2.*tangent7,grad7)
        sum7+=tl.sum(tl.where(edge_mask,value7,0.),1)
        value8=tl.where(side,-grad8+2.*tangent8,grad8)
        sum8+=tl.sum(tl.where(edge_mask,value8,0.),1)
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
            eh+=tl.sum(tl.where(edge_mask & ~side,hessian,0.),1)
            et+=tl.sum(tl.where(edge_mask & ~side,mid_gradient,0.),1)
            eq+=tl.sum(tl.where(edge_mask & ~side,mid_value_energy,0.),1)
    rho=tl.load(Rho+node,valid,0.)
    energy_tangent=tl.full((ROWS,),0.,tl.float32);energy_anchor=energy_tangent
    anchor0=tl.load(Anchor+node*9+0,valid,0.)
    gamma0=tl.load(Gamma+node*9+0,valid,0.)
    difference0=libdevice.sub_rn(current0,anchor0)
    base0=libdevice.add_rn(gamma0,libdevice.mul_rn(rho,difference0))
    tl.store(Output+node*9+0,base0+sum0,valid)
    if COLLECT_ENERGY:
        energy_tangent+=gamma0*current0
        energy_anchor+=rho*(difference0*difference0)
    anchor1=tl.load(Anchor+node*9+1,valid,0.)
    gamma1=tl.load(Gamma+node*9+1,valid,0.)
    difference1=libdevice.sub_rn(current1,anchor1)
    base1=libdevice.add_rn(gamma1,libdevice.mul_rn(rho,difference1))
    tl.store(Output+node*9+1,base1+sum1,valid)
    if COLLECT_ENERGY:
        energy_tangent+=gamma1*current1
        energy_anchor+=rho*(difference1*difference1)
    anchor2=tl.load(Anchor+node*9+2,valid,0.)
    gamma2=tl.load(Gamma+node*9+2,valid,0.)
    difference2=libdevice.sub_rn(current2,anchor2)
    base2=libdevice.add_rn(gamma2,libdevice.mul_rn(rho,difference2))
    tl.store(Output+node*9+2,base2+sum2,valid)
    if COLLECT_ENERGY:
        energy_tangent+=gamma2*current2
        energy_anchor+=rho*(difference2*difference2)
    anchor3=tl.load(Anchor+node*9+3,valid,0.)
    gamma3=tl.load(Gamma+node*9+3,valid,0.)
    difference3=libdevice.sub_rn(current3,anchor3)
    base3=libdevice.add_rn(gamma3,libdevice.mul_rn(rho,difference3))
    tl.store(Output+node*9+3,base3+sum3,valid)
    if COLLECT_ENERGY:
        energy_tangent+=gamma3*current3
        energy_anchor+=rho*(difference3*difference3)
    anchor4=tl.load(Anchor+node*9+4,valid,0.)
    gamma4=tl.load(Gamma+node*9+4,valid,0.)
    difference4=libdevice.sub_rn(current4,anchor4)
    base4=libdevice.add_rn(gamma4,libdevice.mul_rn(rho,difference4))
    tl.store(Output+node*9+4,base4+sum4,valid)
    if COLLECT_ENERGY:
        energy_tangent+=gamma4*current4
        energy_anchor+=rho*(difference4*difference4)
    anchor5=tl.load(Anchor+node*9+5,valid,0.)
    gamma5=tl.load(Gamma+node*9+5,valid,0.)
    difference5=libdevice.sub_rn(current5,anchor5)
    base5=libdevice.add_rn(gamma5,libdevice.mul_rn(rho,difference5))
    tl.store(Output+node*9+5,base5+sum5,valid)
    if COLLECT_ENERGY:
        energy_tangent+=gamma5*current5
        energy_anchor+=rho*(difference5*difference5)
    anchor6=tl.load(Anchor+node*9+6,valid,0.)
    gamma6=tl.load(Gamma+node*9+6,valid,0.)
    difference6=libdevice.sub_rn(current6,anchor6)
    base6=libdevice.add_rn(gamma6,libdevice.mul_rn(rho,difference6))
    tl.store(Output+node*9+6,base6+sum6,valid)
    if COLLECT_ENERGY:
        energy_tangent+=gamma6*current6
        energy_anchor+=rho*(difference6*difference6)
    anchor7=tl.load(Anchor+node*9+7,valid,0.)
    gamma7=tl.load(Gamma+node*9+7,valid,0.)
    difference7=libdevice.sub_rn(current7,anchor7)
    base7=libdevice.add_rn(gamma7,libdevice.mul_rn(rho,difference7))
    tl.store(Output+node*9+7,base7+sum7,valid)
    if COLLECT_ENERGY:
        energy_tangent+=gamma7*current7
        energy_anchor+=rho*(difference7*difference7)
    anchor8=tl.load(Anchor+node*9+8,valid,0.)
    gamma8=tl.load(Gamma+node*9+8,valid,0.)
    difference8=libdevice.sub_rn(current8,anchor8)
    base8=libdevice.add_rn(gamma8,libdevice.mul_rn(rho,difference8))
    tl.store(Output+node*9+8,base8+sum8,valid)
    if COLLECT_ENERGY:
        energy_tangent+=gamma8*current8
        energy_anchor+=rho*(difference8*difference8)
    if COLLECT_ENERGY:
        tl.store(Partial+node*5,energy_tangent,valid)
        tl.store(Partial+node*5+1,.5*energy_anchor,valid)
        tl.store(Partial+node*5+2,eh,valid)
        tl.store(Partial+node*5+3,et,valid)
        tl.store(Partial+node*5+4,eq,valid)


@torch.no_grad()
def gradient(owner,field,anchor,rho,gamma_scatter,collect,output=None):
    src,dst=owner.edge_src,owner.edge_dst
    if (not enabled('gradient') or os.environ.get('PNFSURF_RUN_FUSED_GRADIENT_BACKEND','segmented')!='csr'
            or owner.disable_overlap or src is None or len(src)==0
            or 2*len(src)>=2**31 or len(field)>=2**31):
        return None
    weight=owner.edge_weight;smooth=owner.edge_smooth_weight;direction=owner.edge_direction
    if smooth is None or smooth.shape!=weight.shape:return None
    if not supported(field,anchor,rho,gamma_scatter,weight,smooth,direction):return None
    if src.dtype!=torch.int64 or dst.dtype!=torch.int64 or not src.is_contiguous() or not dst.is_contiguous():return None
    offsets,edges=adjacency(owner,src,dst,len(field))
    output=torch.empty_like(field) if output is None else output
    rows,cols=8,16
    partial=field.new_empty((len(field),5)) if collect else output
    _gradient[(triton.cdiv(len(field),rows),)](field,anchor,rho,gamma_scatter,src,dst,
        weight,smooth,direction,offsets,edges,output,partial,len(field),float(owner.beta_s),
        float(owner.beta_t),float(owner.beta_q),COLLECT_ENERGY=collect,ROWS=rows,COLS=cols,
        num_warps=4)
    energies=None
    if collect:
        totals=partial.sum(0)
        energies={key:totals[i] for i,key in enumerate(['tangent','anchor','hessian','mid_gradient','mid_value'])}
    return output,energies
