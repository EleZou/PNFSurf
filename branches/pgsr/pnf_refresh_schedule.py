"""Overlap exact CPU kNN with GPU observation construction at the SAME state.

No graph/observation survives a Gaussian mutation. No approximation, changed
cadence, or alternate neighbor query. One worker bounds outstanding CPU work.
"""
import os
import math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch

_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix='pnfsurf-exact-knn')


def enabled():
    return os.environ.get('PNFSURF_RUN_REFRESH_OVERLAP', '1') != '0'


def xyz_key(xyz):
    return (xyz.data_ptr(), xyz._version, tuple(xyz.shape), xyz.dtype, xyz.device)


def effective_workers():
    """Match the existing container quota, never set quota or CPU affinity."""
    try:
        quota,period=(Path('/sys/fs/cgroup/cpu.max').read_text().split())
        if quota=='max':return -1
        return max(1,min(os.cpu_count() or 1,math.ceil(int(quota)/int(period))))
    except (OSError,ValueError,ZeroDivisionError):
        return -1


def query(points, graph_k):
    from scipy.spatial import cKDTree
    k=min(graph_k+1,len(points))
    if k<=1:
        return np.empty((len(points),0),np.int64),np.empty((len(points),0),np.float32)
    tree=cKDTree(points,leafsize=64,compact_nodes=False,balanced_tree=False)
    distances,indices=tree.query(points,k=k,workers=effective_workers())
    return indices[:,1:].astype(np.int64),distances[:,1:].astype(np.float32)


def take_knn(solver,xyz):
    pending=getattr(solver,'_scheduled_knn',None)
    if pending is None:return None
    solver._scheduled_knn=None
    key,graph_k,future=pending
    if key!=xyz_key(xyz) or graph_k!=solver.graph_k:
        future.result()
        raise RuntimeError('Gaussian state changed before exact kNN consumption')
    return future.result()


def take_image(solver,gaussians,cameras,pipe,iteration):
    from pnfsurf_evidence import observation_key
    pending=getattr(solver,'_scheduled_image',None)
    if pending is None:return None
    solver._scheduled_image=None
    key,step,pipe_id,objective=pending
    if (key!=observation_key(gaussians,cameras,solver.image_min_alpha)
            or step!=iteration or pipe_id!=id(pipe)):
        raise RuntimeError('Gaussian/view state changed before exact image consumption')
    return objective


@torch.no_grad()
def prepare(solver,gaussians,cameras,pipe,iteration):
    if (not enabled() or not gaussians.get_xyz.is_cuda or solver.lambda_img<=0
            or solver.image_mode!='temporal_mm'
            or getattr(solver,'study_visibility_mode','frustum')!='frustum'):
        return False
    # Do not construct exact observations for an ordinary temporal surrogate.
    rebuilding=(not solver.refresh_every_iteration
        or solver.topology_needs_rebuild(gaussians.get_xyz.detach(),iteration)
        or solver.edge_visibility_factor is None or solver.edge_src is None
        or solver.edge_src.numel()==0
        or (solver.radiance_enabled and solver.observations_need_refresh(gaussians,iteration,cameras)))
    if not rebuilding:return False
    if getattr(solver,'_scheduled_knn',None) is not None or getattr(solver,'_scheduled_image',None) is not None:
        raise RuntimeError('Unconsumed same-update refresh work')
    from pnf_rendering import build_rendering_objective
    from pnfsurf_evidence import observation_key
    xyz=gaussians.get_xyz.detach()
    from pnf_knn_gpu import supported as gpu_knn_supported
    if not gpu_knn_supported(xyz,solver.graph_k):
        points=xyz.float().cpu().numpy()  # blocking copy completed before submitting
        solver._scheduled_knn=(xyz_key(xyz),solver.graph_k,_POOL.submit(query,points,solver.graph_k))
    from pnf_image_temporal import topology_proxy_enabled,original_solve_reason
    from pnf_runtime_acceleration import enabled as runtime_enabled
    # A compatible graph rebuild now needs ONE current all-view tangent pass,
    # not a resident all-view operator. Leave that pass to streaming inference.
    # Contribution visibility retains its original ownership path (above).
    if (topology_proxy_enabled() and runtime_enabled()
            and solver.image_operator in ('fused_cuda','fused_cuda_warp','fused_cuda_adaptive')
            and original_solve_reason(solver,gaussians,cameras,iteration,solver.field) is None):
        return True
    try:
        objective=build_rendering_objective(gaussians,cameras,pipe,solver.image_min_alpha,
            solver.image_gpu_budget_mb,evaluation_backend=solver.image_operator,
            weight_cache_mb=solver.image_weight_cache_mb)
        solver._scheduled_image=(observation_key(gaussians,cameras,solver.image_min_alpha),
                                 iteration,id(pipe),objective)
    except BaseException:
        take_knn(solver,xyz)
        raise
    return True
