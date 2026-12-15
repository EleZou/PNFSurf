"""Same full edge equations with warp aggregation of contiguous endpoints."""
from pathlib import Path
import os

import torch
from pnf_geometry_fusion import supported

_EXT=None


def extension():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load
        _EXT=load(name='pnfsurf_geometry_segmented_v1',
            sources=[str(Path(__file__).with_suffix('.cu'))],
            extra_cuda_cflags=['-O3','--fmad=false','-Xcompiler','-fno-gnu-unique'],verbose=False)
    return _EXT


def edge_gradient(field,src,dst,weight,smooth,direction,gradient,beta_s,beta_t,beta_q,collect):
    if (not supported(field,weight,direction,gradient) or len(src)==0 or len(field)>=2**31
            or src.dtype!=torch.int64 or dst.dtype!=torch.int64):return None
    smooth=torch.ones_like(weight) if smooth is None or smooth.shape!=weight.shape else smooth
    if not supported(smooth) or not src.is_contiguous() or not dst.is_contiguous():return None
    partial=extension().edge_gradient(field,src,dst,weight,smooth,direction,gradient,
        float(beta_s),float(beta_t),float(beta_q),bool(collect),
        int(os.environ.get('PNFSURF_RUN_GEOMETRY_BLOCK','256')))
    if not collect:return ()
    totals=partial.sum(0)
    return tuple(totals.unbind())
