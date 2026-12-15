"""Exact depth payloads; overlap GPU rendering with bounded CPU compression."""
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import os
from pathlib import Path
import zipfile

import numpy as np


def tile_membership_GPU(depth,K,ext,center,halo):
    """FP64 GPU partition with original CPU predicates for ambiguous boundaries."""
    import torch
    height,width=depth.shape
    z=torch.as_tensor(depth,device='cuda',dtype=torch.float64)
    yy=torch.arange(height,device='cuda',dtype=torch.float64)[:,None]
    xx=torch.arange(width,device='cuda',dtype=torch.float64)[None,:]
    camera=torch.stack(((xx-float(K[0,2]))*z/float(K[0,0]),
                        (yy-float(K[1,2]))*z/float(K[1,1]),z),-1)
    rotation=torch.as_tensor(ext[:3,:3],device='cuda',dtype=torch.float64)
    translation=torch.as_tensor(ext[:3,3],device='cuda',dtype=torch.float64)
    world=(camera-translation)@rotation
    valid=z>0;bits=torch.zeros((height,width),device='cuda',dtype=torch.uint8)
    uncertain=torch.zeros_like(valid)
    # A generous FP64 forward-error envelope protects comparisons affected by
    # different BLAS summation/FMA order at a partition's exact boundary.
    bound=256*np.finfo(np.float64).eps*((camera.abs()+translation.abs()).sum(-1)+1)
    for axis in range(3):
        uncertain|=(world[...,axis]-(float(center[axis])-halo)).abs()<=bound
        uncertain|=(world[...,axis]-(float(center[axis])+halo)).abs()<=bound
    for tile in range(8):
        mask=valid.clone()
        for axis in range(3):
            mask &= (world[...,axis]>=float(center[axis])-halo if (tile>>axis)&1
                     else world[...,axis]<=float(center[axis])+halo)
        bits|=mask.to(torch.uint8)*(1<<tile)
    result=bits.cpu().numpy()
    indices=torch.nonzero(uncertain&valid,as_tuple=False).cpu().numpy()
    if len(indices):
        y,x=indices[:,0],indices[:,1];zz=depth[y,x]
        cp=np.stack(((x-K[0,2])*zz/K[0,0],(y-K[1,2])*zz/K[1,1],zz),-1)
        wp=(cp-ext[:3,3])@ext[:3,:3]
        original=np.zeros(len(indices),np.uint8)
        for tile in range(8):
            keep=zz>0
            for axis in range(3):
                keep&=(wp[:,axis]>=center[axis]-halo if (tile>>axis)&1 else wp[:,axis]<=center[axis]+halo)
            original|=keep.astype(np.uint8)*np.uint8(1<<tile)
        result[y,x]=original
    return result


def write_payload(target,depth,color,membership,K,ext):
    target=Path(target);temporary=target.with_suffix('.partial.npz')
    # Identical NPY arrays inside a standard NPZ; level1 avoids spending GPU
    # idle time on level6 compression. np.load reads both formats identically.
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as archive:
        for name,array in [('depth',depth),('color',color),('membership',membership),('K',K),('ext',ext)]:
            with archive.open(name+'.npy','w',force_zip64=True) as member:
                np.lib.format.write_array(member,np.asanyarray(array),allow_pickle=False)
    temporary.replace(target)


class Writers:
    def __init__(self,workers=2,pending=3):
        self.pool=ThreadPoolExecutor(max_workers=workers)
        self.limit=pending;self.futures=deque()

    def submit(self,*args):
        # Bound retained full-resolution arrays before producing the next view.
        if len(self.futures)>=self.limit:self.futures.popleft().result()
        self.futures.append(self.pool.submit(write_payload,*args))

    def finish(self):
        try:
            while self.futures:self.futures.popleft().result()
        finally:self.pool.shutdown(wait=True)
