"""Optional FP32 3x3 Jacobi eigensolver with per-matrix reference fallback.

Residual and orthogonality are checked in the kernel on normalized matrices.
This is an experimental numerical optimization, not an exact bitwise solver.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _rotation(a,b,c):
    tau=(c-a)/(2*tl.where(b!=0,b,1.))
    tau=tl.minimum(tl.maximum(tau,-1e15),1e15)
    t=tl.where(b!=0,tl.where(tau>=0,1.,-1.)/(tl.abs(tau)+tl.sqrt(1+tau*tau)),0.)
    co=1/tl.sqrt(1+t*t)
    return t,co,t*co


@triton.jit
def _jacobi(matrix,values,vectors,valid,n,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);mask=i<n
    a=tl.load(matrix+i*9,mask,0.);d=tl.load(matrix+i*9+4,mask,0.);f=tl.load(matrix+i*9+8,mask,0.)
    b=.5*(tl.load(matrix+i*9+1,mask,0.)+tl.load(matrix+i*9+3,mask,0.))
    c=.5*(tl.load(matrix+i*9+2,mask,0.)+tl.load(matrix+i*9+6,mask,0.))
    e=.5*(tl.load(matrix+i*9+5,mask,0.)+tl.load(matrix+i*9+7,mask,0.))
    scale=tl.maximum(tl.maximum(tl.maximum(tl.abs(a),tl.abs(d)),tl.maximum(tl.abs(f),tl.abs(b))),tl.maximum(tl.abs(c),tl.abs(e)))
    scale=tl.maximum(scale,1e-30)
    a/=scale;b/=scale;c/=scale;d/=scale;e/=scale;f/=scale
    oa=a;ob=b;oc=c;od=d;oe=e;of=f
    q00=tl.full((BLOCK,),1.,tl.float32);q01=tl.full((BLOCK,),0.,tl.float32);q02=q01
    q10=q01;q11=q00;q12=q01;q20=q01;q21=q01;q22=q00
    for sweep in tl.static_range(7):
        # (0,1)
        t,co,si=_rotation(a,b,d)
        a=a-t*b;d=d+t*b;b=tl.full((BLOCK,),0.,tl.float32)
        nc=co*c-si*e;e=si*c+co*e;c=nc
        z=co*q00-si*q01;q01=si*q00+co*q01;q00=z
        z=co*q10-si*q11;q11=si*q10+co*q11;q10=z
        z=co*q20-si*q21;q21=si*q20+co*q21;q20=z
        # (0,2)
        t,co,si=_rotation(a,c,f)
        a=a-t*c;f=f+t*c;c=tl.full((BLOCK,),0.,tl.float32)
        nb=co*b-si*e;e=si*b+co*e;b=nb
        z=co*q00-si*q02;q02=si*q00+co*q02;q00=z
        z=co*q10-si*q12;q12=si*q10+co*q12;q10=z
        z=co*q20-si*q22;q22=si*q20+co*q22;q20=z
        # (1,2)
        t,co,si=_rotation(d,e,f)
        d=d-t*e;f=f+t*e;e=tl.full((BLOCK,),0.,tl.float32)
        nb=co*b-si*c;c=si*b+co*c;b=nb
        z=co*q01-si*q02;q02=si*q01+co*q02;q01=z
        z=co*q11-si*q12;q12=si*q11+co*q12;q11=z
        z=co*q21-si*q22;q22=si*q21+co*q22;q21=z
    # Stable ascending sorting network and matching column permutations.
    swap=a>d;lo=tl.minimum(a,d);d=tl.maximum(a,d);a=lo
    z=tl.where(swap,q01,q00);q01=tl.where(swap,q00,q01);q00=z
    z=tl.where(swap,q11,q10);q11=tl.where(swap,q10,q11);q10=z
    z=tl.where(swap,q21,q20);q21=tl.where(swap,q20,q21);q20=z
    swap=d>f;lo=tl.minimum(d,f);f=tl.maximum(d,f);d=lo
    z=tl.where(swap,q02,q01);q02=tl.where(swap,q01,q02);q01=z
    z=tl.where(swap,q12,q11);q12=tl.where(swap,q11,q12);q11=z
    z=tl.where(swap,q22,q21);q22=tl.where(swap,q21,q22);q21=z
    swap=a>d;lo=tl.minimum(a,d);d=tl.maximum(a,d);a=lo
    z=tl.where(swap,q01,q00);q01=tl.where(swap,q00,q01);q00=z
    z=tl.where(swap,q11,q10);q11=tl.where(swap,q10,q11);q10=z
    z=tl.where(swap,q21,q20);q21=tl.where(swap,q20,q21);q20=z
    r0=tl.abs(oa*q00+ob*q10+oc*q20-q00*a)
    r1=tl.abs(ob*q00+od*q10+oe*q20-q10*a)
    r2=tl.abs(oc*q00+oe*q10+of*q20-q20*a)
    r3=tl.abs(oa*q01+ob*q11+oc*q21-q01*d)
    r4=tl.abs(ob*q01+od*q11+oe*q21-q11*d)
    r5=tl.abs(oc*q01+oe*q11+of*q21-q21*d)
    r6=tl.abs(oa*q02+ob*q12+oc*q22-q02*f)
    r7=tl.abs(ob*q02+od*q12+oe*q22-q12*f)
    r8=tl.abs(oc*q02+oe*q12+of*q22-q22*f)
    res=tl.maximum(tl.maximum(tl.maximum(r0,r1),tl.maximum(r2,r3)),tl.maximum(tl.maximum(r4,r5),tl.maximum(r6,tl.maximum(r7,r8))))
    orth=tl.maximum(tl.abs(q00*q01+q10*q11+q20*q21),tl.maximum(tl.abs(q00*q02+q10*q12+q20*q22),tl.abs(q01*q02+q11*q12+q21*q22)))
    orth=tl.maximum(orth,tl.maximum(tl.abs(q00*q00+q10*q10+q20*q20-1),tl.maximum(tl.abs(q01*q01+q11*q11+q21*q21-1),tl.abs(q02*q02+q12*q12+q22*q22-1))))
    tl.store(valid+i,(res<=5e-6)&(orth<=5e-6)&(scale<float('inf')),mask)
    tl.store(values+i*3,a*scale,mask);tl.store(values+i*3+1,d*scale,mask);tl.store(values+i*3+2,f*scale,mask)
    tl.store(vectors+i*9,q00,mask);tl.store(vectors+i*9+1,q01,mask);tl.store(vectors+i*9+2,q02,mask)
    tl.store(vectors+i*9+3,q10,mask);tl.store(vectors+i*9+4,q11,mask);tl.store(vectors+i*9+5,q12,mask)
    tl.store(vectors+i*9+6,q20,mask);tl.store(vectors+i*9+7,q21,mask);tl.store(vectors+i*9+8,q22,mask)


@torch.no_grad()
def checked_eigh(matrix,chunk_size=100000,diagnostics=None):
    if not matrix.is_cuda or matrix.dtype!=torch.float32 or matrix.shape[-2:]!=(3,3):
        return torch.linalg.eigh(matrix)
    flat=matrix.reshape(-1,3,3).contiguous()
    v=flat.new_empty((len(flat),3));q=torch.empty_like(flat);valid=torch.empty(len(flat),device=flat.device,dtype=torch.bool)
    if len(flat):
        _jacobi[(triton.cdiv(len(flat),128),)](flat,v,q,valid,len(flat),BLOCK=128,num_warps=4)
    invalid=(~valid).nonzero(as_tuple=False).flatten()
    for begin in range(0,len(invalid),chunk_size):
        ids=invalid[begin:begin+chunk_size]
        vv,qq=torch.linalg.eigh(flat[ids]);v[ids]=vv;q[ids]=qq
    if diagnostics is not None:
        diagnostics['matrices']=diagnostics.get('matrices',0)+len(flat)
        diagnostics['fallback_matrices']=diagnostics.get('fallback_matrices',0)+len(invalid)
    return v.reshape(matrix.shape[:-1]),q.reshape(matrix.shape)
