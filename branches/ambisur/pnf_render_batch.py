"""Bounded view batches; independent FP32 gradients summed in original order."""
import os
from pathlib import Path
import torch
_EXT=None


def enabled():
    return os.environ.get('PNFSURF_RUN_BATCH_REPLAY','0')=='1'


def supported(objective,field):
    return (enabled() and field.is_cuda and field.dtype==torch.float32
        and all(all(getattr(v,key).is_cuda for key in v.keys) for v in objective.views))


def extension():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load
        from ambisur_integration import pnf_extension_config
        footprint_tag, footprint_flags = pnf_extension_config()
        _EXT=load(name='pnfsurf_render_batch_r11_v1' + footprint_tag,sources=[str(Path(__file__).with_suffix('.cu'))],
                  extra_cuda_cflags=['-O3'] + footprint_flags,verbose=False)
    return _EXT


def descriptors(views,device):
    rows=[]
    for view in views:
        if view.w<=0 or view.h<=0 or view.n<=0:
            raise ValueError('Invalid frozen replay dimensions')
        types=(torch.float32,torch.float32,torch.int32,torch.int32,torch.int32,
               torch.float32,torch.bool,torch.float32,torch.float32)
        sizes=(view.n*2,view.n*4,2*((view.w+15)//16)*((view.h+15)//16),None,
               view.w*view.h,view.w*view.h,view.w*view.h,view.w*view.h*6,view.w*view.h)
        for key,dtype,size in zip(view.keys,types,sizes):
            tensor=getattr(view,key)
            if not tensor.is_cuda or tensor.device!=device or not tensor.is_contiguous():
                raise ValueError('Batch replay requires frozen contiguous device-resident inputs')
            if tensor.dtype!=dtype or (size is not None and tensor.numel()!=size):
                raise ValueError('Invalid replay buffer: '+key)
        rows.append([getattr(view,key).data_ptr() for key in view.keys]+[view.w,view.h])
    return torch.tensor(rows,dtype=torch.int64,device=device)


@torch.no_grad()
def quadratic(objective,field,gradient=True,collect=True,batch_size=8):
    from pnf_rendering import pack_symmetric,unpack_symmetric
    if not (1<=batch_size<=16):raise ValueError('batch size must be 1..16')
    if not gradient and not collect:raise ValueError('At least one output is required')
    if not field.is_cuda or field.dtype!=torch.float32 or field.shape!=(objective.n,3,3):
        raise ValueError('Batch replay requires CUDA FP32 N x 3 x 3 field')
    x=pack_symmetric(field).contiguous();ext=extension()
    if any(v.n!=len(x) for v in objective.views):raise ValueError('Replay Gaussian count mismatch')
    result=torch.zeros_like(x) if gradient else None
    energy=x.new_zeros(()) if collect else None
    # Reuse a bounded per-call workspace. Same-stream ordering protects it
    # until each preceding replay/accumulation has completed.
    local_buffer=x.new_empty((min(batch_size,len(objective.views)),len(x),6)) if gradient else x.new_empty(1)
    for begin in range(0,len(objective.views),batch_size):
        views=objective.views[begin:begin+batch_size]
        desc=descriptors(views,x.device)
        tw=max((v.w+15)//16 for v in views);th=max((v.h+15)//16 for v in views)
        partial=x.new_empty((len(views),tw*th)) if collect else x.new_empty(1)
        local=local_buffer[:len(views)].zero_() if gradient else local_buffer
        ext.quadratic(desc,x,local,partial,tw,th,gradient,collect)
        if gradient:ext.accumulate(local,result,len(views))
        if collect:
            for j,v in enumerate(views):energy.add_(partial[j,:((v.w+15)//16)*((v.h+15)//16)].sum())
    return (unpack_symmetric(result/objective.normalization) if gradient else None,
            energy/objective.normalization if collect else None)


@torch.no_grad()
def accumulate_statistics(views,x,grad,energy,mass,workspace):
    """One current-state view batch; no retained borrowed rasterizer buffers."""
    ext=extension();count=len(views);n=len(x)
    tw=max((v.w+15)//16 for v in views);th=max((v.h+15)//16 for v in views)
    if workspace.get('capacity',0)<count or workspace.get('n')!=n:
        workspace.update(capacity=count,n=n,gradient=x.new_empty((count,n,6)),mass=x.new_empty((count,n)))
    local=workspace['gradient'][:count].zero_();local_mass=workspace['mass'][:count].zero_()
    partial=x.new_empty((count,tw*th))
    ext.quadratic_mass(descriptors(views,x.device),x,local,partial,local_mass,tw,th)
    ext.accumulate(local,grad,count);ext.accumulate(local_mass,mass,count)
    for j,v in enumerate(views):energy.add_(partial[j,:((v.w+15)//16)*((v.h+15)//16)].sum())


def bounded_batch_size(field,requested=8):
    """Keep batch scratch below 1GiB, plus a 512MiB free-memory safety margin."""
    free,_=torch.cuda.mem_get_info(field.device)
    reusable=max(0,torch.cuda.memory_reserved(field.device)-torch.cuda.memory_allocated(field.device))
    budget=min(2**30,max(0,free+reusable-512*2**20))
    return max(1,min(requested,budget//max(1,len(field)*6*4*2)))


@torch.no_grad()
def preflight():
    from pnf_rendering import ReplayView,FrozenRenderingObjective,pack_symmetric
    n=2;pixels=256
    xy=torch.zeros(n*2,device='cuda')
    # Equal exactly representable b=1/2 avoids long serial FP32-reference
    # accumulation drift in this deterministic launch smoke test.
    conic=torch.tensor([[0.,0.,0.,.25],[0.,0.,0.,1/3]],device='cuda').flatten()
    ranges=torch.tensor([0,n],device='cuda',dtype=torch.int32)
    ids=torch.arange(n,device='cuda',dtype=torch.int32)
    last=torch.full((pixels,),2,device='cuda',dtype=torch.int32)
    alpha=torch.full((pixels,),.5,device='cuda');valid=torch.ones(pixels,device='cuda',dtype=torch.bool)
    target=torch.zeros(pixels,6,device='cuda');omega=torch.ones(pixels,device='cuda')
    view=ReplayView((xy,conic,ranges,ids,last),alpha,valid,target,omega,n,16,16,'preflight')
    objective=FrozenRenderingObjective([view]*3,n,xy.device,normalization=1.)
    field=torch.zeros(n,3,3,device='cuda');field[0,0,0]=1;field[1,1,1]=1
    ref,energy=objective.gradient_energy(field)
    grad,value=quadratic(objective,field,batch_size=2)
    torch.testing.assert_close(grad,ref,atol=1e-4,rtol=2e-6)
    torch.testing.assert_close(value,energy,atol=1e-4,rtol=2e-6)
    x=pack_symmetric(field);g=torch.zeros_like(x);m=x.new_zeros((n,1));e=x.new_zeros(())
    accumulate_statistics([view]*3,x,g,e,m,{})
    torch.testing.assert_close(g,pack_symmetric(ref),rtol=2e-6,atol=1e-4)
    torch.testing.assert_close(m[:,0],objective.column_mass,rtol=2e-6,atol=1e-4)
    torch.testing.assert_close(e,energy,rtol=2e-6,atol=1e-4)
    return dict(passed=True,all_contributions=True,ordered_per_view_accumulation=True,
                precision='original_fp32',bounded_workspace=True,streaming_mass_passed=True)
