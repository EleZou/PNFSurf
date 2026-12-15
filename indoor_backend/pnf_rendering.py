"""Frozen, full-resolution rendering-aware convex PNF observation term.

No normal-axis surrogate, stochastic support truncation or stale coefficients.
World-coordinate residuals equal the paper's camera-coordinate residuals by
orthogonal invariance. Symmetric-six packing is an isometry (sqrt(2) off-diagonals).
"""
import math
from pathlib import Path
import time
import torch
import torch.nn.functional as F

OBJECTIVE_VERSION = 'pnfsurf_ambisur_truncated_rendering_convex_eq7_15_v1'
_EXT = None
_FUSED_EXT = None


def fused_extension():
    global _FUSED_EXT
    if _FUSED_EXT is None:
        from torch.utils.cpp_extension import load
        from ambisur_integration import pnf_extension_config
        footprint_tag, footprint_flags = pnf_extension_config()
        _FUSED_EXT = load(name='pnfsurf_fixed_render_fused_v2' + footprint_tag,
            sources=[str(Path(__file__).with_name('pnf_render_fused.cu'))],
            extra_cuda_cflags=['-O3'] + footprint_flags, verbose=False)
    return _FUSED_EXT


def extension():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load
        from ambisur_integration import pnf_extension_config
        footprint_tag, footprint_flags = pnf_extension_config()
        _EXT = load(name='pnfsurf_fixed_render_v1' + footprint_tag,
            sources=[str(Path(__file__).with_name('pnf_render_ops.cu'))],
            extra_cuda_cflags=['-O3'] + footprint_flags, verbose=False)
    return _EXT


def pack_symmetric(p):
    return torch.stack((p[...,0,0],p[...,1,1],p[...,2,2],
        (p[...,0,1]+p[...,1,0])/math.sqrt(2),
        (p[...,0,2]+p[...,2,0])/math.sqrt(2),
        (p[...,1,2]+p[...,2,1])/math.sqrt(2)), -1)


def unpack_symmetric(s):
    a,b,c,d,e,f = s.unbind(-1)
    d,e,f = d/math.sqrt(2),e/math.sqrt(2),f/math.sqrt(2)
    return torch.stack((a,d,e,d,b,f,e,f,c),-1).reshape(*s.shape[:-1],3,3)


class FrozenView:
    def __init__(self, offsets, columns, weights, target, omega, n, name=''):
        # Clone inputs to make the fixed-data contract independent of callers.
        self.offsets=offsets.detach().clone().contiguous()
        self.columns=columns.detach().clone().contiguous()
        self.weights=weights.detach().clone().contiguous()
        self.target=target.detach().clone().contiguous()
        self.omega=omega.detach().clone().contiguous()
        self.n=n; self.name=name
        if target.shape != (offsets.numel()-1,6) or omega.shape != target.shape[:1]:
            raise ValueError('Invalid frozen observation dimensions')
        if not bool((torch.isfinite(omega)&(omega>=0)).all()) or not bool(torch.isfinite(target).all()):
            raise ValueError('Fixed targets must be finite and weights nonnegative')
        if weights.numel()!=columns.numel() or not bool((torch.isfinite(weights)&(weights>=0)).all()):
            raise ValueError('Invalid physical compositing weights')
        if int(self.offsets[0])!=0 or int(self.offsets[-1])!=weights.numel() or not bool((self.offsets.diff()>=0).all()):
            raise ValueError('Invalid sparse row pointers')
        if columns.numel() and not bool(((columns>=0)&(columns<n)).all()):
            raise ValueError('Gaussian index out of bounds')

    def tensors(self, device):
        return tuple(t.to(device,non_blocking=True) for t in
            (self.offsets,self.columns,self.weights,self.target,self.omega))

    def bytes(self):
        return sum(t.numel()*t.element_size() for t in
            (self.offsets,self.columns,self.weights,self.target,self.omega))

    def to_cpu(self):
        for key in ('offsets','columns','weights','target','omega'):
            setattr(self,key,getattr(self,key).cpu())

    def apply(self,values,transpose=False):
        offsets,cols,b,_,_=self.tensors(values.device)
        return sparse_apply(offsets,cols,b,values,self.n,transpose)


class ReplayView:
    """Compact frozen rasterization, no explicit pixel-Gaussian COO/CSR matrix."""
    keys=('xy','conic','ranges','ids','last','alpha','valid','target','omega')

    def __init__(self,buffers,alpha,valid,target,omega,n,w,h,name,borrow=False):
        xy,conic,ranges,ids,last=buffers
        ranges=ranges[:2*((w+15)//16)*((h+15)//16)]
        for key,value in zip(self.keys,(xy,conic,ranges,ids,last,alpha,valid,target,omega)):
            # Only streaming consumers may borrow freshly produced buffers.
            # Tensor storage owners stay alive via these views. Long-lived
            # frozen observations retain their original independent clones.
            setattr(self,key,(value.detach() if borrow else value.detach().clone()).contiguous())
        self.n=n;self.w=w;self.h=h;self.name=name

    def apply(self,values,transpose=False):
        args=[getattr(self,key).to(values.device,non_blocking=True) for key in self.keys[:7]]
        return extension().replay(*args,values.contiguous(),self.w,self.h,self.n,transpose)

    def bytes(self):
        return sum(getattr(self,key).numel()*getattr(self,key).element_size() for key in self.keys)

    def to_cpu(self):
        for key in self.keys: setattr(self,key,getattr(self,key).cpu())


def sparse_apply(offsets, columns, weights, values, n, transpose=False):
    if values.is_cuda and values.dtype==torch.float32:
        return extension().apply(offsets,columns,weights,values.contiguous(),n,transpose)
    rows=torch.repeat_interleave(torch.arange(offsets.numel()-1,device=values.device),offsets.diff())
    out=values.new_zeros((n if transpose else offsets.numel()-1,values.shape[1]))
    out.index_add_(0,columns.long() if transpose else rows,
        weights[:,None]*values[rows if transpose else columns.long()])
    return out


class FrozenRenderingObjective:
    def __init__(self, views, n, device, normalization=1., metadata=None,
                 precomputed_mass=None, valid_pixels=None):
        self.views=views; self.n=n; self.device=device
        self.normalization=float(normalization)
        if not math.isfinite(self.normalization) or self.normalization<=0:
            raise ValueError('Image normalization must be positive')
        self.metadata=dict(metadata or {})
        self.evaluation_backend = self.metadata.get('evaluation_backend', 'replay')
        dtype=views[0].omega.dtype if views else torch.float32
        mass=torch.zeros((n,1),device=device,dtype=dtype) if precomputed_mass is None else precomputed_mass
        if precomputed_mass is not None:
            requested_device=torch.device(device)
            if (mass.shape != (n,1) or mass.device.type != requested_device.type
                or (requested_device.index is not None and mass.device.index != requested_device.index)
                or mass.dtype != dtype):
                raise ValueError('Invalid precomputed image column mass')
            if not bool((torch.isfinite(mass) & (mass>=0)).all()):
                raise ValueError('Nonfinite or negative image column mass')
        else:
            for view in views:
                omega=view.omega.to(device)
                if isinstance(view,FrozenView):
                    rowsum=view.apply(mass.new_ones((n,1)))[:,0]
                    if not bool((torch.abs(rowsum[omega>0]-1)<2e-5).all()):
                        raise ValueError('Positive-weight rows must have normalized physical contributions')
                mass.add_(view.apply(omega[:,None],True))
        self.column_mass=mass[:,0]/self.normalization
        self.lipschitz=self.column_mass.max() if n else mass.new_zeros(())
        self.metadata.update(version=OBJECTIVE_VERSION,views=len(views),
            valid_pixels=sum(int((v.omega>0).sum()) for v in views) if valid_pixels is None else int(valid_pixels),
            explicit_contributions=sum(v.weights.numel() for v in views if isinstance(v,FrozenView)),
            stored_bytes=sum(v.bytes() for v in views),
            normalization=self.normalization,cimg_max=float(self.lipschitz),
            confidence_in_b=False,coordinates='world_equivalent_to_camera',
            support='all_accepted_physical_compositing_contributions')

    @torch.no_grad()
    def gradient_energy(self, field, collect=True):
        if self.evaluation_backend in ('fused_cuda', 'fused_cuda_warp', 'fused_cuda_adaptive', 'cached_cuda_warp'):
            result = self._fused_quadratic(field, True, collect)
            from pnf_runtime_acceleration import enabled
            if collect and enabled():
                # Hold a strong reference to prevent allocator pointer reuse;
                # version check rejects in-place mutation before consuming it.
                self._last_tangent = (field, field._version, result)
            return result
        x=pack_symmetric(field).contiguous()
        grad=torch.zeros_like(x)
        energy=x.new_zeros(()) if collect else None
        for view in self.views:
            target=view.target.to(field.device);omega=view.omega.to(field.device)
            residual=view.apply(x)-target
            weighted=residual*omega[:,None]
            grad.add_(view.apply(weighted.contiguous(),True))
            if collect: energy.add_(.5*(residual*weighted).sum())
        return unpack_symmetric(grad/self.normalization), (
            energy/self.normalization if collect else None)

    def take_tangent_evaluation(self, field):
        cached = getattr(self, '_last_tangent', None)
        self._last_tangent = None
        if (cached is not None and cached[1] == field._version
            and cached[0].data_ptr() == field.data_ptr() and cached[0].shape == field.shape
            and cached[0].stride() == field.stride() and cached[0].device == field.device):
            return cached[2]
        return None

    @torch.no_grad()
    def energy(self,field):
        """The identical fixed quadratic without computing its transpose."""
        if self.evaluation_backend in ('fused_cuda', 'fused_cuda_warp', 'fused_cuda_adaptive', 'cached_cuda_warp'):
            return self._fused_quadratic(field, False, True)[1]
        x=pack_symmetric(field).contiguous()
        energy=x.new_zeros(())
        for view in self.views:
            target=view.target.to(field.device);omega=view.omega.to(field.device)
            residual=view.apply(x)-target
            energy.add_(.5*(residual*(residual*omega[:,None])).sum())
        return energy/self.normalization

    @torch.no_grad()
    def _fused_quadratic(self, field, gradient, collect):
        if not field.is_cuda or field.dtype != torch.float32 or not all(isinstance(v,ReplayView) for v in self.views):
            raise RuntimeError('Fused replay requires CUDA float32 and ReplayView; no silent fallback')
        from pnf_render_batch import supported as batch_supported, quadratic as batch_quadratic, bounded_batch_size
        if self.evaluation_backend=='fused_cuda_warp' and batch_supported(self,field):
            batch_size=bounded_batch_size(field)
            if batch_size>=2:
                self.metadata['r10_view_batch_size']=batch_size
                return batch_quadratic(self,field,gradient,collect,batch_size)
        x = pack_symmetric(field).contiguous()
        grad = torch.zeros_like(x) if gradient else x
        # Summing millions of contributions from all views in a single FP32
        # atomic accumulator amplifies rounding error. Preserve per-view sums.
        view_grad = torch.empty_like(x) if gradient else x
        energy = x.new_zeros(()) if collect else None
        caches = getattr(self, 'warp_caches', None) if self.evaluation_backend=='cached_cuda_warp' else None
        if self.evaluation_backend=='cached_cuda_warp' and caches is None:
            raise RuntimeError('Explicitly build the per-objective warp cache before evaluating it')
        from pnf_runtime_acceleration import replay_inputs
        for index, (view,args) in enumerate(zip(self.views,replay_inputs(self.views,field.device))):
            tiles = ((view.w+15)//16)*((view.h+15)//16)
            partial = x.new_empty(tiles) if collect else x
            if gradient: view_grad.zero_()
            if caches is not None and caches[index] is not None:
                from pnf_render_cached import extension as cached_extension
                cached_extension().quadratic(*caches[index],*args[6:],x,view_grad,partial,
                    view.w,view.h,gradient,collect)
            else:
                fused_extension().quadratic(*args,x,view_grad,partial,view.w,view.h,gradient,collect,
                    self.evaluation_backend in ('fused_cuda_warp','fused_cuda_adaptive','cached_cuda_warp'),
                    self.evaluation_backend=='fused_cuda_adaptive')
            if gradient: grad.add_(view_grad)
            if collect: energy.add_(partial.sum())
        return (unpack_symmetric(grad/self.normalization) if gradient else None,
            energy/self.normalization if collect else None)


def _buffer_view(buffer, dtype, offset, count):
    alignment=128
    offset=(offset+alignment-1)//alignment*alignment
    size=torch.empty((),dtype=dtype).element_size()*count
    if offset+size>buffer.numel():
        raise RuntimeError('Rasterizer buffer layout mismatch')
    return buffer[offset:offset+size].view(dtype),offset+size


def raster_buffers(geom, binning, image, n, rendered, pixels, ambisur=False):
    # Layout from cuda_rasterizer/rasterizer_impl.cu. Only prefixes preceding
    # CUB workspaces are read. Real-render parity is tested before experiment.
    off=0
    for dtype,count in ((torch.float32,n),(torch.bool,3*n),(torch.int32,n)):
        _,off=_buffer_view(geom,dtype,off,count)
    xy,off=_buffer_view(geom,torch.float32,off,2*n)
    _,off=_buffer_view(geom,torch.float32,off,6*n)
    conic,_=_buffer_view(geom,torch.float32,off,4*n)
    ids,_=_buffer_view(binning,torch.int32,0,rendered)
    _,off=_buffer_view(image,torch.float32,0,pixels)
    last,off=_buffer_view(image,torch.int32,off,pixels)
    if ambisur:
        _,off=_buffer_view(image,torch.int32,off,pixels)
    ranges,_=_buffer_view(image,torch.int32,off,2*pixels)
    return xy,conic,ranges,ids,last


@torch.no_grad()
def render_observation(camera, gaussians, pipe, min_alpha=.5, max_bytes=2**30,
                       probe_field=None,backend='sparse',geometry=None,
                       defer_diagnostics=False,borrow=False):
    ambisur = bool(getattr(gaussians, "ambisur_enabled", False))
    from ambisur_integration import configure_footprint
    configure_footprint(getattr(gaussians, "trunc_sigma", 2.0),
                        getattr(gaussians, "disable_trunc", not ambisur))
    from pnf_observation_compact import supported, extension as compact_extension, prepare_maps
    compact = supported(gaussians, backend, probe_field)
    if compact:
        _C = compact_extension()
    elif ambisur:
        from diff_plane_rasterization_pnfsurf_ambisur import _C
    else:
        from diff_plane_rasterization import _C
    from gaussian_renderer import render_normal
    xyz=gaussians.get_xyz.detach(); n=len(xyz)
    empty=xyz.new_empty(0)
    rotation=camera.world_view_transform[:3,:3]
    if compact:
        maps, colors = prepare_maps(camera, gaussians, geometry, 5)
    else:
        if geometry is None:
            local_normal=gaussians.get_normal(camera).detach()@rotation
        else:
            normal_global=geometry['axis'].clone()
            neg_mask=(normal_global*(camera.camera_center-xyz)).sum(-1)<0.
            normal_global[neg_mask]=-normal_global[neg_mask]
            local_normal=normal_global@rotation
        cam_xyz=xyz@rotation+camera.world_view_transform[3,:3]
        maps=xyz.new_zeros((n,13 if ambisur else 11))
        maps[:,:3]=local_normal; maps[:,3]=1.
        maps[:,4]=(local_normal*cam_xyz).sum(-1).abs()
        colors=xyz.new_zeros((n,3))
    if probe_field is not None: maps[:,5:11]=pack_symmetric(probe_field)
    covariance=(gaussians.get_covariance(1.).detach() if pipe.compute_cov3D_python else empty) if geometry is None else geometry['covariance']
    scales=(empty if pipe.compute_cov3D_python else gaussians.get_scaling.detach()) if geometry is None else geometry['scales']
    rotations=(empty if pipe.compute_cov3D_python else gaussians.get_rotation.detach()) if geometry is None else geometry['rotations']
    opacity=gaussians.get_opacity.detach() if geometry is None else geometry['opacity']
    h,w=int(camera.image_height),int(camera.image_width)
    # Colors do not affect geometry, ordering, alpha or depth. No SH evaluation
    # is needed when building this fixed linear operator.
    result=_C.rasterize_gaussians(xyz.new_zeros(3),xyz,colors,
        opacity,scales,rotations,1.,covariance,maps,
        camera.world_view_transform,camera.full_proj_transform,
        math.tan(camera.FoVx*.5),math.tan(camera.FoVy*.5),h,w,empty,0,
        camera.camera_center,False,True,
        *((getattr(gaussians,'trunc_sigma',2.),getattr(gaussians,'disable_trunc',not ambisur))
          if ambisur or compact else ()),False)
    rendered,_,_,_,out,depth,geom,binning,image=result
    alpha=out[3].flatten()
    depth=depth.reshape(h,w)
    # Despite its name, this repository's depth2point_world returns xyz_cam:
    # its inverse-extrinsic multiplication is commented out. Thus depth normals
    # are CAMERA coordinates; convert row normals with the inverse row rotation.
    from pnf_runtime_acceleration import enabled, observation_normal
    normal=(observation_normal(camera,depth) if enabled() else
        render_normal(camera,depth).permute(1,2,0)).reshape(-1,3)
    normal=normal@rotation.T
    from pnf_observation_acceleration import enabled as observation_fast, targets
    if observation_fast() and backend=='replay':
        valid,target,omega=targets(normal,depth,alpha,min_alpha)
    else:
        depth_valid=torch.isfinite(depth)&(depth>0)
        support=(torch.isfinite(alpha)&(alpha>=min_alpha)).reshape(h,w)&depth_valid
        # Same full 3x3 support stencil, including diagonal neighbors.
        invalid=F.max_pool2d((~support).float()[None,None],3,1,1)[0,0]>0
        valid=(~invalid).flatten()&torch.isfinite(normal).all(-1)&(normal.norm(dim=-1)>.5)
        valid=valid.reshape(h,w); valid[0]=False; valid[-1]=False; valid[:,0]=False; valid[:,-1]=False
        valid=valid.flatten().contiguous()
        normal=F.normalize(torch.nan_to_num(normal),dim=-1,eps=1e-8)
        target=pack_symmetric(normal[:,:,None]*normal[:,None,:])
        target[~valid]=0
        omega=torch.where(valid,alpha.clamp(0,1),torch.zeros_like(alpha))
    # Compact inference uses the AmbiSuR buffer ABI for both backbones.
    buffers=raster_buffers(geom,binning,image,n,rendered,h*w,ambisur=ambisur or compact)
    if backend=='replay':
        view=ReplayView(buffers,alpha,valid,target,omega,n,w,h,getattr(camera,'image_name',''),borrow=borrow)
        count=valid.sum()
        diagnostic=dict(width=w,height=h,rendered=rendered,
            valid_pixels=count if defer_diagnostics else int(count),backend='fixed_tile_replay')
        if probe_field is not None:
            ref=(out[5:11].permute(1,2,0).reshape(-1,6)/alpha.clamp_min(1e-6)[:,None])[valid]
            actual=view.apply(pack_symmetric(probe_field))[valid]
            diagnostic['field_error']=float((ref-actual).abs().max())
        return view,diagnostic
    if backend!='sparse': raise ValueError('Unknown rendering backend: '+backend)
    offsets,cols,b,sums=extension().extract(*buffers,valid,w,h,int(max_bytes))
    parity=(sums[valid]-alpha[valid]).abs().max() if bool(valid.any()) else alpha.new_zeros(())
    if float(parity)>3e-5:
        raise RuntimeError('Physical alpha extraction disagrees with installed rasterizer: '+str(float(parity)))
    view=FrozenView(offsets,cols,b,target,omega,n,getattr(camera,'image_name',''))
    diagnostic=dict(alpha_error=float(parity),width=w,height=h,rendered=rendered,
        valid_pixels=int(valid.sum()),contributions=cols.numel())
    if probe_field is not None:
        ref=(out[5:11].permute(1,2,0).reshape(-1,6)/alpha.clamp_min(1e-6)[:,None])[valid]
        actual=sparse_apply(offsets,cols,b,pack_symmetric(probe_field),n)[valid]
        diagnostic['field_error']=float((ref-actual).abs().max())
    return view,diagnostic


@torch.no_grad()
def build_rendering_objective(gaussians,cameras,pipe,min_alpha=.5,gpu_budget_mb=6144,backend='replay',evaluation_backend='replay',weight_cache_mb=12288):
    if not cameras: raise ValueError('Image objective requires training cameras')
    from pnf_runtime_acceleration import enabled, gpu_budget_mb as runtime_budget
    fast = enabled() and backend == 'replay' and gaussians.get_xyz.is_cuda
    from pnf_observation_acceleration import enabled as observation_fast, finalize_diagnostics
    defer_counts=fast and observation_fast()
    gpu_budget_mb = runtime_budget(gpu_budget_mb, gaussians.get_xyz.device,
        nodes=len(gaussians.get_xyz),views=len(cameras)) if fast else gpu_budget_mb
    started=time.perf_counter(); views=[]; diagnostics=[]; used=0; total_valid=0
    mass = gaussians.get_xyz.new_zeros((len(gaussians.get_xyz),1)) if fast else None
    pending=getattr(gaussians,'_study_pending_observations',None)
    if pending is not None:
        del gaussians._study_pending_observations
        from pnfsurf_evidence import observation_key
        if backend!='replay' or pending[0]!=observation_key(gaussians,cameras,min_alpha):
            raise RuntimeError('Stale physical visibility observations; refusing reuse')
        _,views,diagnostics,used=pending[:4]
        mass=pending[4] if len(pending)>4 else None
        total_valid=sum(d['valid_pixels'] for d in diagnostics)
    else:
        from pnf_runtime_acceleration import observation_geometry
        geometry=observation_geometry(gaussians,pipe) if fast else None
        for camera in cameras:
            view,diag=render_observation(camera,gaussians,pipe,min_alpha,
                max_bytes=int(gpu_budget_mb)*2**20,backend=backend,geometry=geometry,
                defer_diagnostics=defer_counts)
            if mass is not None:
                mass.add_(view.apply(view.omega[:,None].contiguous(),True))
            if used+view.bytes()<=gpu_budget_mb*2**20:
                used+=view.bytes()
            else:
                view.to_cpu()
            views.append(view); diagnostics.append(diag)
    total_valid=finalize_diagnostics(diagnostics)
    if total_valid==0: raise RuntimeError('No valid depth-normal observations; refusing to omit E_img')
    # Geometric energy is a sum over nodes. Normalize image pixels to node mass
    # so lambda_img does not vanish with image count/resolution. This is fixed
    # omega scaling allowed by Eq.10; no data-derived target tuning.
    normalization=total_valid/max(len(gaussians.get_xyz),1)
    objective=FrozenRenderingObjective(views,len(gaussians.get_xyz),gaussians.get_xyz.device,
        normalization,dict(observation_scope='all_training_views_all_valid_full_resolution_pixels',
        gpu_cache_bytes=used,backend=backend,evaluation_backend=evaluation_backend,
        min_valid_pixels_per_view=min(d['valid_pixels'] for d in diagnostics),
        max_valid_pixels_per_view=max(d['valid_pixels'] for d in diagnostics),
        resolutions=sorted(set((d['width'],d['height']) for d in diagnostics)),
        runtime_gpu_budget_mb=gpu_budget_mb),precomputed_mass=mass,
        valid_pixels=total_valid if fast else None)
    if evaluation_backend=='cached_cuda_warp':
        from pnf_render_cached import build_caches
        build_caches(objective,budget_mb=weight_cache_mb)
    objective.metadata['build_seconds']=time.perf_counter()-started
    return objective
