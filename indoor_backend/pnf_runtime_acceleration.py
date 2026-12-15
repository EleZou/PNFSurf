"""R6 scheduling/storage optimizations, with no observation subsampling.

PNFSURF_RUN_RUNTIME_FAST=0 is the original execution path for paired benchmarks.
The scientific settings, FP32 operators, summation order across views, and
temporal refresh guards are unchanged. GPU residency is a resource policy.
"""
import os
import time
import threading
from types import SimpleNamespace
from functools import lru_cache

import torch

_PINNED_SLOTS = {}
_PINNED_LOCK = threading.Lock()
_TRANSFER_STREAMS = {}


def _transfer_stream(device, identity):
    """Reuse the serialized prefetch stream; release idle cache on driver OOM.

    CUDA stream creation allocates outside PyTorch's caching allocator. Unlike
    a tensor allocation it cannot reclaim idle allocator blocks automatically.
    This can fail even with several GiB of unused, reserved tensor memory.
    """
    if identity not in _TRANSFER_STREAMS:
        try:
            stream = torch.cuda.Stream(device=device)
        except RuntimeError as error:
            if 'out of memory' not in str(error).lower():
                raise
            torch.cuda.empty_cache()
            stream = torch.cuda.Stream(device=device)
        _TRANSFER_STREAMS[identity] = stream
    return _TRANSFER_STREAMS[identity]


@lru_cache(maxsize=4)
def _depth_grid(width, height, device_index):
    device=torch.device('cuda',device_index)
    x=torch.arange(width,dtype=torch.float32,device=device)/(width-1)
    y=torch.arange(height,dtype=torch.float32,device=device)/(height-1)
    x,y=torch.meshgrid(x,y,indexing='xy')
    scale=torch.tensor([[width-1,height-1]],device=device)
    return torch.stack((x,y),dim=-1)*scale


@lru_cache(maxsize=64)
def _inverse_intrinsics(fx, fy, cx, cy, device_index):
    matrix=torch.tensor([[fx,0,cx],[0,fy,cy],[0,0,1]],dtype=torch.float32,
        device=torch.device('cuda',device_index))
    return torch.inverse(matrix.t())


@torch.no_grad()
def observation_normal(camera, depth):
    """Exact original projection/cross product, cached constant grids/inverse."""
    from utils.graphics_utils import depth_pcd2normal
    h,w=depth.shape
    grid=_depth_grid(w,h,depth.device.index)
    inv=_inverse_intrinsics(float(camera.Fx),float(camera.Fy),float(camera.Cx),
        float(camera.Cy),depth.device.index)
    xyz=torch.cat((grid*depth[...,None],depth[...,None]),dim=-1)@inv
    return depth_pcd2normal(xyz)


def enabled():
    return os.environ.get('PNFSURF_RUN_RUNTIME_FAST', '1') != '0'


def runtime_policy(field_update_interval=None):
    from pnf_refresh_memory import enabled as low_memory, cache_cap_mb
    from pnf_image_temporal import topology_proxy_enabled
    from pnf_graph_acceleration import enabled as graph_enabled
    from pnf_observation_acceleration import enabled as observation_fast
    from pnf_refresh_schedule import effective_workers, enabled as overlap_enabled
    from pnfsurf_radiance_acceleration import enabled as radiance_enabled
    from pnf_geometry_fusion import enabled as geometry_fusion
    return dict(version=('topology_tangent_approximation_r12_candidate' if topology_proxy_enabled()
                         else 'exact_work_preserving_r9_candidate'),enabled=enabled(),
        topology_tangent_approximation=topology_proxy_enabled(),
        original_image_correction_interval=(int(os.environ.get('PNFSURF_RUN_TOPOLOGY_EXACT_INTERVAL','32'))
            if topology_proxy_enabled() else None),
        topology_solver_policy='r2_current_original_energy' if not topology_proxy_enabled() else 'topology_proxy',
        field_update_cadence_changed=(field_update_interval is not None and field_update_interval!=1),
        configured_field_update_interval=field_update_interval,
        cadence_control='experiment_method_config',views_subsampled=False,resolution_changed=False,
        all_view_radiance_fused=radiance_enabled(),
        knn_observation_overlap=overlap_enabled(),
        exact_knn_workers=effective_workers(),cpu_quota_modified=False,cpu_affinity_modified=False,
        split_normal_eigvalsh_chunk_size=32768,
        observation_fusion=observation_fast(), fused_image_mass_gradient=observation_fast(),
        compact_geometry_observations=os.environ.get('PNFSURF_RUN_COMPACT_OBSERVATIONS','1')!='0',
        streaming_buffers='owned_borrow_no_long_lived_alias',
        observation_counts='single_batched_int64_transfer',
        gpu_budget='phase_aware_workspace_reserve' if low_memory() else 'adaptive_available_memory',
        gpu_cache_max_mib=cache_cap_mb() if low_memory() else 20480,
        gpu_reserve_min_mib=10240 if low_memory() else 8192,gpu_reserve_fraction=.25,pinned_staging_max_mib=512,
        prefetch_slots=2,observations_subsampled=False,precision='original_fp32',
        refresh_guards_changed=False,solver_tolerance_changed=False,
        graph='same_exact_cpu_knn_gpu_integer_canonicalization',
        graph_evidence='all_view_fused_cuda' if graph_enabled() else 'original_tensor_ops',
        graph_discrete_gates_changed=False,
        graph_fused_workspace='linear_in_edges_no_view_edge_tensor',
        graph_view_workspace_target_mib=512,
        nonbootstrap_refresh='streaming_same_exact_tangent',
        new_image_approximation=False,
        geometry_fusion=dict(enabled=geometry_fusion(),statistics=geometry_fusion('stats'),
            tangent=geometry_fusion('tangent'),gradient_experiments=geometry_fusion('gradient'),
            field_update_cadence_changed=False,objective_changed=False,tolerance_changed=False))


def gpu_budget_mb(configured, device, nodes=0, views=0, graph_k=16):
    if not enabled() or torch.device(device).type != 'cuda':
        return int(configured)
    # Includes this process's reclaimable allocator blocks, NOT other processes.
    free, total = torch.cuda.mem_get_info(device)
    reusable = max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
    from pnf_refresh_memory import enabled as low_memory, cache_budget_mb
    if low_memory():
        return cache_budget_mb(free, total, reusable, nodes, views, graph_k)
    reserve = max(8192 * 2**20, int(total * .25))
    return min(20480, max(0, (free + reusable - reserve) // 2**20))


@torch.no_grad()
def observation_geometry(gaussians, pipe):
    """Only same-frozen-update, camera-independent quantities; never persistent."""
    if not enabled():
        return None
    xyz = gaussians.get_xyz.detach()
    empty = xyz.new_empty(0)
    return dict(axis=gaussians.get_smallest_axis().detach(),
        opacity=gaussians.get_opacity.detach(),
        covariance=gaussians.get_covariance(1.).detach() if pipe.compute_cov3D_python else empty,
        scales=empty if pipe.compute_cov3D_python else gaussians.get_scaling.detach(),
        rotations=empty if pipe.compute_cov3D_python else gaussians.get_rotation.detach())


@torch.no_grad()
def canonical_edges(neighbors, xyz, axes, opacity):
    """Exact integer counterpart of CPU filter/min/max/np.unique(sorted)."""
    n, k = neighbors.shape
    dst = (neighbors if isinstance(neighbors,torch.Tensor) else torch.from_numpy(neighbors)).to(device=xyz.device).reshape(-1)
    src = torch.arange(n, device=xyz.device).repeat_interleave(k)
    valid_nodes = (torch.isfinite(xyz.float()).all(-1)
                   & torch.isfinite(axes.float()).all(-1) & torch.isfinite(opacity.float()))
    safe = dst.clamp(0, max(n-1, 0))
    keep = (dst >= 0) & (dst < n) & valid_nodes[src] & valid_nodes[safe]
    src, dst = src[keep], dst[keep]
    edge_ids = torch.unique(torch.minimum(src, dst)*n + torch.maximum(src, dst), sorted=True)
    return torch.div(edge_ids, n, rounding_mode='floor'), edge_ids.remainder(n)


def graph_chunk_size(configured, views):
    if not enabled() or views<=0:return int(configured)
    # Gathered depths, masks, temporary int64 reductions, abs/min/division,
    # and the preceding chunk's still-live tensors all need workspace. Keep
    # every edge and view, changing only the batch size of independent edges.
    return min(int(configured),max(256,(512*2**20//(max(views,1)*48)//256)*256))


def _packed_layout(view):
    offset=0; layout=[]
    for key in view.keys:
        tensor=getattr(view,key)
        offset=(offset+255)//256*256
        size=tensor.numel()*tensor.element_size()
        layout.append((key,offset,size,tensor.dtype,tensor.shape))
        offset+=size
    return layout,offset


def replay_inputs(views, device):
    """Bounded two-slot prefetch for CPU spills; original per-view sum order.

    At most 512 MiB pinned RAM, independent of number of views. Only two GPU
    staging views, no full-observation pinning or unbounded prefetch queue.
    All transfers retain the original dtype and every byte of input data.
    """
    spilled=[i for i,v in enumerate(views) if not v.xy.is_cuda]
    if not enabled() or not spilled or os.environ.get('PNFSURF_RUN_PREFETCH','1')=='0':
        for v in views:
            yield [getattr(v,key).to(device,non_blocking=True) for key in v.keys]
        return
    layouts={i:_packed_layout(views[i]) for i in spilled}
    largest=max(size for _,size in layouts.values())
    capacity=max(2**20,1<<(largest-1).bit_length())
    if capacity>256*2**20:
        for v in views:
            yield [getattr(v,key).to(device,non_blocking=True) for key in v.keys]
        return
    with _PINNED_LOCK:
        dev=torch.device(device)
        identity=dev.index if dev.index is not None else torch.cuda.current_device()
        previous=_PINNED_SLOTS.get(identity)
        if previous is None or previous[0].numel()<capacity:
            previous=[torch.empty(capacity,dtype=torch.uint8,pin_memory=True) for _ in range(2)]
            _PINNED_SLOTS[identity]=previous
        compute=torch.cuda.current_stream(device)
        transfer=_transfer_stream(device,identity)
        buffers=[torch.empty(capacity,dtype=torch.uint8,device=device) for _ in range(2)]
        transfer.wait_stream(compute)
        for b in buffers:b.record_stream(transfer)
        ready=[None,None]; consumed=[None,None]; scheduled={}

        def schedule(index,slot):
            if ready[slot] is not None:
                # Do not overwrite pinned source until its preceding H2D ends.
                ready[slot].synchronize()
            layout,size=layouts[index]
            host=previous[slot];gpu=buffers[slot]
            args=[]
            for key,start,count,dtype,shape in layout:
                host[start:start+count].view(dtype).reshape(shape).copy_(getattr(views[index],key))
                args.append(gpu[start:start+count].view(dtype).reshape(shape))
            with torch.cuda.stream(transfer):
                if consumed[slot] is not None:transfer.wait_event(consumed[slot])
                gpu[:size].copy_(host[:size],non_blocking=True)
                ready[slot]=torch.cuda.Event();ready[slot].record(transfer)
            scheduled[index]=(slot,args,ready[slot])

        cursor=0
        try:
            schedule(spilled[0],0)
            for i,v in enumerate(views):
                if v.xy.is_cuda:
                    yield [getattr(v,key) for key in v.keys]
                    continue
                slot,args,event=scheduled.pop(i)
                compute.wait_event(event)
                cursor+=1
                if cursor<len(spilled):schedule(spilled[cursor],1-slot)
                yield args
                consumed[slot]=torch.cuda.Event();consumed[slot].record(compute)
        finally:
            # Also safe on early generator close/kernel exception. GPU buffers
            # belong to compute and are recorded on transfer for allocator use.
            transfer.synchronize()


@torch.no_grad()
def streaming_majorizer(gaussians, cameras, pipe, min_alpha, reference,
                        evaluation_backend='fused_cuda_warp'):
    """Construct the SAME tangent quadratic without retaining all observations.

    Each view is rasterized once. Accumulate B^T omega, g(P0), E(P0) in the
    original camera order, then discard that view. Normalize only after the
    full pass. Neither B nor its targets/support/weights are approximated here.
    """
    from pnf_rendering import (render_observation, pack_symmetric, unpack_symmetric,
                               fused_extension, OBJECTIVE_VERSION)
    from pnf_image_majorizer import DiagonalImageMajorizer
    if not cameras:
        raise ValueError('Streaming image objective requires training views')
    if evaluation_backend not in ('fused_cuda', 'fused_cuda_warp', 'fused_cuda_adaptive'):
        raise ValueError('Unsupported streaming image operator: ' + evaluation_backend)
    if getattr(gaussians, '_study_pending_observations', None) is not None:
        raise RuntimeError('Pending topology observations must be consumed by the full builder')
    started = time.perf_counter()
    n = len(gaussians.get_xyz)
    x = pack_symmetric(reference).contiguous()
    grad, view_grad = torch.zeros_like(x), torch.empty_like(x)
    energy = x.new_zeros(())
    mass = x.new_zeros((n, 1))
    total_valid = stored_bytes = peak_view_bytes = 0
    diagnostics = []
    geometry = observation_geometry(gaussians, pipe)
    from pnf_observation_acceleration import enabled as observation_fast, mass_extension, finalize_diagnostics
    fast=observation_fast()
    view_mass=x.new_empty((n,1)) if fast else None
    stream_batch=(fast and evaluation_backend=='fused_cuda_warp'
                  and os.environ.get('PNFSURF_RUN_STREAM_BATCH','0')=='1')
    from pnf_render_batch import accumulate_statistics,bounded_batch_size
    requested=max(1,min(8,int(os.environ.get('PNFSURF_RUN_STREAM_BATCH_SIZE','4'))))
    batch_size=bounded_batch_size(reference,requested=requested) if stream_batch else 1
    pending_views=[];batch_workspace={}
    for camera in cameras:
        view, diag = render_observation(camera, gaussians, pipe, min_alpha,
            backend='replay', geometry=geometry,defer_diagnostics=fast,borrow=fast)
        stored_bytes += view.bytes()
        peak_view_bytes = max(peak_view_bytes, view.bytes())
        diagnostics.append(diag)
        if stream_batch:
            pending_views.append(view)
            if len(pending_views)==1 and batch_size>1:
                # Borrowed slices retain complete rasterizer allocations;
                # view.bytes() alone undercounts them. Account for owners and
                # reserve space for a larger following view before batching.
                storages={getattr(view,key).untyped_storage().data_ptr():
                    getattr(view,key).untyped_storage().nbytes() for key in view.keys}
                backing=sum(storages.values())
                free,_=torch.cuda.mem_get_info(x.device)
                reusable=max(0,torch.cuda.memory_reserved(x.device)-torch.cuda.memory_allocated(x.device))
                capacity=1+max(0,free+reusable-2*2**30)//max(1,2*backing+n*7*4)
                batch_size=min(batch_size,max(1,capacity))
            if len(pending_views)>=batch_size:
                accumulate_statistics(pending_views,x,grad,energy,mass,batch_workspace)
                pending_views.clear()
            del view
            continue
        if not fast:
            mass.add_(view.apply(view.omega[:, None].contiguous(), True))
        args = [getattr(view, key) for key in view.keys]
        partial = x.new_empty(((view.w + 15)//16) * ((view.h + 15)//16))
        view_grad.zero_()
        if fast:
            view_mass.zero_()
            mass_extension().quadratic(*args,x,view_grad,partial,view_mass,view.w,view.h,
                True,True,evaluation_backend!='fused_cuda',evaluation_backend=='fused_cuda_adaptive')
            mass.add_(view_mass)
        else:
            fused_extension().quadratic(*args, x, view_grad, partial, view.w, view.h,
                True, True, evaluation_backend != 'fused_cuda',
                evaluation_backend == 'fused_cuda_adaptive')
        grad.add_(view_grad)
        energy.add_(partial.sum())
        # Avoid retaining previous view buffers during the next rasterization.
        del view, args, partial
    if pending_views:
        accumulate_statistics(pending_views,x,grad,energy,mass,batch_workspace)
        pending_views.clear()
    total_valid=finalize_diagnostics(diagnostics)
    if total_valid == 0:
        raise RuntimeError('No valid depth-normal observations; refusing to omit E_img')
    normalization = total_valid / max(n, 1)
    column_mass = mass[:, 0] / normalization
    metadata = dict(version=OBJECTIVE_VERSION,
        observation_scope='all_training_views_all_valid_full_resolution_pixels',
        views=len(cameras), valid_pixels=total_valid, explicit_contributions=0,
        stored_bytes=stored_bytes, gpu_cache_bytes=0, resident_observation_bytes=0,
        peak_streamed_view_bytes=peak_view_bytes, backend='replay',
        evaluation_backend=evaluation_backend, normalization=normalization,
        cimg_max=float(column_mass.max()), confidence_in_b=False,
        coordinates='world_equivalent_to_camera',
        support='all_accepted_physical_compositing_contributions',
        min_valid_pixels_per_view=min(d['valid_pixels'] for d in diagnostics),
        max_valid_pixels_per_view=max(d['valid_pixels'] for d in diagnostics),
        resolutions=sorted(set((d['width'], d['height']) for d in diagnostics)),
        runtime_construction='streaming_exact_tangent', all_views_retained=True,
        r11_stream_batch_size=batch_size)
    exact_summary = SimpleNamespace(n=n, column_mass=column_mass, metadata=metadata)
    proxy = DiagonalImageMajorizer(exact_summary, reference,
        tangent_evaluation=(unpack_symmetric(grad / normalization), energy / normalization))
    proxy.metadata['build_seconds'] = time.perf_counter() - started
    return proxy
