"""Exact all-point GPU BVH kNN with original SciPy tie semantics fallback."""
import os
from pathlib import Path
import torch

_EXT=None


def enabled():
    return os.environ.get('PNFSURF_RUN_GPU_KNN','0')=='1'


def supported(xyz,graph_k):
    from pnf_runtime_acceleration import enabled as runtime_enabled
    return (enabled() and runtime_enabled() and graph_k==16 and
            18<=len(xyz)<(1<<27) and xyz.is_cuda and xyz.dtype==torch.float32)


def extension():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load
        _EXT=load(name='pnfsurf_knn_gpu_r11_v1',sources=[str(Path(__file__).with_suffix('.cu'))],
                  extra_cuda_cflags=['-O3','--fmad=false'],verbose=False)
    return _EXT


@torch.no_grad()
def exact_knn(xyz,graph_k=16,leafsize=4,diagnostics=None,directed=True):
    if graph_k!=16 or len(xyz)<18 or not xyz.is_cuda or xyz.dtype!=torch.float32:
        raise ValueError('GPU exact kNN requires CUDA FP32, k=16 and at least18 nodes')
    xyz=xyz.detach().contiguous()
    if not bool(torch.isfinite(xyz).all()):raise ValueError('Nonfinite kNN input')
    keys=extension().morton(xyz)
    order=torch.argsort(keys,stable=True)
    ids,distances,ambiguous=extension().query(xyz,order,int(leafsize),directed)
    rows=ambiguous.nonzero(as_tuple=False).flatten()
    # Do not invent a different neighbor choice at exact or near-exact ties.
    if len(rows):
        from scipy.spatial import cKDTree
        from pnf_refresh_schedule import effective_workers
        points=xyz.cpu().numpy();query_rows=rows.cpu().numpy()
        tree=cKDTree(points,leafsize=64,compact_nodes=False,balanced_tree=False)
        d,i=tree.query(points[query_rows],k=17,workers=effective_workers())
        ids[rows]=torch.as_tensor(i[:,1:].copy(),device=xyz.device)
        distances[rows]=torch.as_tensor(d[:,1:].copy(),device=xyz.device,dtype=xyz.dtype)
    if diagnostics is not None:
        diagnostics.update(nodes=len(xyz),leafsize=leafsize,tie_reference_rows=len(rows),
            algorithm='exact_all_leaves_bvh_branch_bound',distance_precision='fp64',
            bounds='fp32_directed_downward' if directed else 'fp64',approximate=False)
    return ids,distances


class ExactKNNCache:
    """Retain18 candidates, prove current top17 (self included) or requery.

    The outside-set radius is decreased using an upper bound on ALL node
    displacement, not only the retained neighbors. This remains conservative
    across repeated updates. Storage/topology changes invalidate the cache.
    """
    def __init__(self):self.owner=None

    @torch.no_grad()
    def query(self,xyz,diagnostics=None):
        xyz=xyz.detach().contiguous();n=len(xyz)
        if n<18 or not xyz.is_cuda or xyz.dtype!=torch.float32:raise ValueError('unsupported cached kNN')
        if not bool(torch.isfinite(xyz).all()):raise ValueError('nonfinite kNN input')
        ext=extension()
        valid=(self.owner is not None and self.owner.data_ptr()==xyz.data_ptr()
            and self.owner.shape==xyz.shape and self.owner.device==xyz.device)
        if valid:
            ids,distances,ties,active=ext.certify(xyz,self.previous,self.candidates,self.lower)
            fallback=int(active.sum())
        else:
            self.candidates=torch.empty((n,18),device=xyz.device,dtype=torch.int32)
            self.lower=torch.empty(n,device=xyz.device,dtype=torch.float64)
            ids=torch.empty((n,16),device=xyz.device,dtype=torch.int64)
            distances=torch.empty((n,16),device=xyz.device,dtype=xyz.dtype)
            ties=torch.empty(n,device=xyz.device,dtype=torch.bool)
            active=torch.empty(0,device=xyz.device,dtype=torch.bool);fallback=n
        if fallback:
            order=torch.argsort(ext.morton(xyz),stable=True)
            ext.query_update(xyz,order,4,active,ids,distances,ties,self.candidates,self.lower)
        rows=ties.nonzero(as_tuple=False).flatten()
        if len(rows):
            from scipy.spatial import cKDTree
            from pnf_refresh_schedule import effective_workers
            points=xyz.cpu().numpy();qr=rows.cpu().numpy()
            d,i=cKDTree(points,leafsize=64,compact_nodes=False,balanced_tree=False).query(points[qr],k=17,workers=effective_workers())
            ids[rows]=torch.as_tensor(i[:,1:].copy(),device=xyz.device)
            distances[rows]=torch.as_tensor(d[:,1:].copy(),device=xyz.device,dtype=xyz.dtype)
        self.owner=xyz;self.previous=xyz.clone()
        if diagnostics is not None:
            diagnostics.update(nodes=n,algorithm='certified_incremental_exact_bvh',
                candidate_count=18,graph_k=16,certified_rows=n-fallback,
                full_search_rows=fallback,tie_reference_rows=len(rows),cold=not valid,
                approximate=False,bounds='global_motion_triangle_inequality')
        return ids,distances


@torch.no_grad()
def preflight():
    from pnf_refresh_schedule import query
    x=torch.arange(31,device='cuda',dtype=torch.float32)
    xyz=torch.stack((x,x.square()/31,x.square()*x/967),-1)
    indices,distances=query(xyz.cpu().numpy(),16)
    diag={};out,d=exact_knn(xyz,diagnostics=diag)
    assert torch.equal(out.cpu(),torch.from_numpy(indices))
    assert torch.equal(d.cpu(),torch.from_numpy(distances))
    return dict(passed=True,reference='original_cKDTree',**diag)


@torch.no_grad()
def incremental_preflight():
    from pnf_refresh_schedule import query
    t=torch.arange(31,device='cuda',dtype=torch.float32)
    xyz=torch.stack((t,t.square()/31,t*t*t/967),-1)
    cache=ExactKNNCache();cache.query(xyz);xyz.add_(1e-6)
    diag={};got,d=cache.query(xyz,diag);ids,dist=query(xyz.cpu().numpy(),16)
    assert torch.equal(got.cpu(),torch.from_numpy(ids)) and torch.equal(d.cpu(),torch.from_numpy(dist))
    assert diag['certified_rows']>0
    return dict(passed=True,**diag)
