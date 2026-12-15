"""Budgeted exact FP32 warp cache; no support/precision approximation."""
from pathlib import Path
import time
import torch

_EXT = None


def extension():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load
        from ambisur_integration import pnf_extension_config
        footprint_tag, footprint_flags = pnf_extension_config()
        _EXT=load(name='pnfsurf_fixed_render_cached_v1' + footprint_tag,
            sources=[str(Path(__file__).with_suffix('.cu'))],extra_cuda_cflags=['-O3'] + footprint_flags,verbose=False)
    return _EXT


@torch.no_grad()
def build_caches(objective, budget_mb=12288, reserve_mb=4096):
    """Cache what fits; uncached views keep the identical fused replay path."""
    from pnf_rendering import ReplayView
    start=time.perf_counter();budget=int(budget_mb)*2**20;used=0;caches=[];details=[]
    if budget<0 or reserve_mb<0:raise ValueError('Cache budgets must be nonnegative')
    ext=extension()
    for view in objective.views:
        if not isinstance(view,ReplayView) or not all(getattr(view,k).is_cuda for k in view.keys):
            caches.append(None);details.append(dict(name=view.name,cached=False,reason='not_cuda_replay'));continue
        if budget-used<=0:
            caches.append(None);details.append(dict(name=view.name,cached=False,reason='budget'));continue
        args=[getattr(view,k) for k in view.keys[:7]]
        ro,wo=ext.prepare(*args,view.w,view.h)
        nr,nw=int(ro[-1]),int(wo[-1]);required=nr*12+nw*4+ro.numel()*4
        # Includes reusable allocator blocks. Keep space for solver workspaces
        # and Gaussian training; actual PyTorch allocation is guarded below.
        free,_=torch.cuda.mem_get_info(view.alpha.device)
        available=free+torch.cuda.memory_reserved(view.alpha.device)-torch.cuda.memory_allocated(view.alpha.device)
        if required>min(budget-used,max(0,available-int(reserve_mb)*2**20)):
            cache=None;reason='memory_guard'
        else:
            cache=ext.fill(*args,ro,wo,view.w,view.h,min(budget-used,int(available-reserve_mb*2**20)))
            used+=required;reason='cached'
        caches.append(cache);details.append(dict(name=view.name,cached=cache is not None,reason=reason,
            records=nr,contributions=nw,required_bytes=required))
    objective.warp_caches=caches
    objective.metadata.update(cache='exact_fp32_warp_compaction',cache_bytes=used,
        cache_budget_bytes=budget,cache_reserved_free_bytes=int(reserve_mb)*2**20,
        cached_views=sum(c is not None for c in caches),uncached_views=sum(c is None for c in caches),
        cache_build_seconds=time.perf_counter()-start,cache_details=details)
    return objective.metadata
