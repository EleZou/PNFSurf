"""R15: R2 topology-solve policy with accelerated storage and GPU operators.

Cold starts and graph rebuilds solve the current original all-view objective.
Ordinary updates retain R2's lagged diagonal energy and unchanged drift guards;
their stationarity is NOT an original-current objective certificate. The later
topology proxy and adaptive proxy recovery are disabled for this release, even
if a shell inherits experimental flags. Final equality to R2 is not claimed.
"""
import math
import os
import torch
from pnf_image_majorizer import DiagonalImageMajorizer

def topology_proxy_enabled():
    return False


def adaptive_recovery_enabled():
    return topology_proxy_enabled() and os.environ.get('PNFSURF_RUN_PROXY_RECOVERY', '0') == '1'


def recovery_policy(solver):
    from pnf_proxy_recovery import ProxyRecovery
    interval = int(os.environ.get('PNFSURF_RUN_TOPOLOGY_EXACT_INTERVAL', '32'))
    if interval < 1:
        raise ValueError('Original-objective correction interval must be positive')
    policy = getattr(solver, '_proxy_recovery_policy', None)
    if policy is None:
        policy = solver._proxy_recovery_policy = ProxyRecovery(interval)
    elif interval != policy.maximum_interval:
        raise ValueError('Do not change correction interval during a running solve')
    return policy


OBJECTIVE_VERSION=('pnfsurf_adaptive_recovery_tangent_experimental_v3' if adaptive_recovery_enabled() else
    'pnfsurf_current_topology_tangent_experimental_v2'
    if topology_proxy_enabled() else 'pnfsurf_lagged_image_diagonal_experimental_v1')
DRIFT_LIMITS=dict(position_p99=.1,position_max=1.,log_scale_p99=.05,log_scale_max=.5,
    opacity_p99=.03,opacity_max=.3,rotation_p99_radians=.1,rotation_max_radians=1.)
MASS_LIMITS=dict(position_rms=.03,log_scale_rms=.02,opacity_rms=.02,rotation_rms=.04,
    tail_mass=.01,large_tail_mass=.001)


class TemporalImageState:
    def __init__(self,proxy,gaussians,iteration,camera_key):
        self.proxy=proxy;self.iteration=int(iteration);self.camera_key=camera_key
        self.xyz=gaussians.get_xyz.detach().clone()
        self.scale=gaussians.get_scaling.detach().clone()
        self.opacity=gaussians.get_opacity.detach().clone()
        self.rotation=gaussians.get_rotation.detach().clone()
        # SGD modifies values in place; births/prunes replace row storage.
        self.row_storage=int(gaussians.get_xyz.data_ptr())

    @torch.no_grad()
    def refresh_reason(self,gaussians,iteration,interval,rebuild_topology,camera_key,guard='strict'):
        if rebuild_topology:return 'topology',{}
        if self.xyz.shape!=gaussians.get_xyz.shape:return 'node_count',{}
        if camera_key!=self.camera_key:return 'cameras',{}
        if iteration<=self.iteration:return 'iteration_restart',{}
        if iteration-self.iteration>=interval:return 'maximum_age',{}
        position=(gaussians.get_xyz.detach()-self.xyz).norm(dim=-1)/self.scale.amax(-1).clamp_min(1e-5)
        log_scale=(gaussians.get_scaling.detach().clamp_min(1e-12).log()-self.scale.clamp_min(1e-12).log()).abs().amax(-1)
        opacity=(gaussians.get_opacity.detach()-self.opacity).abs().flatten()
        q=gaussians.get_rotation.detach();dot=(q*self.rotation).sum(-1).abs().clamp(0,1)
        # atan2 form avoids acos noise near one; rotation is sign-invariant.
        rotation=2*torch.atan2((1-dot.square()).clamp_min(0).sqrt(),dot)
        if guard=='mass':
            # All nodes retain a 1% uniform floor, including newly visible ones.
            # This is an experimental refresh heuristic, NOT an error bound.
            mass=self.proxy.column_mass.clamp_min(0)
            weight=.99*mass/mass.sum().clamp_min(1e-12)+.01/max(mass.numel(),1)
            metrics={};thresholds={}
            for key,value,tail,large in [('position',position,.1,1.),('log_scale',log_scale,.05,.5),
                ('opacity',opacity,.03,.3),('rotation',rotation,.1,1.)]:
                metrics[key+'_finite']=torch.isfinite(value).all().to(value.dtype)
                metrics[key+'_rms']=(weight*value.square()).sum().sqrt();thresholds[key+'_rms']=MASS_LIMITS[key+'_rms']
                metrics[key+'_tail_mass']=(weight*(value>tail)).sum();thresholds[key+'_tail_mass']=MASS_LIMITS['tail_mass']
                metrics[key+'_large_tail_mass']=(weight*(value>large)).sum();thresholds[key+'_large_tail_mass']=MASS_LIMITS['large_tail_mass']
                metrics[key+'_max']=value.max()
            metrics=dict(zip(metrics,torch.stack(list(metrics.values())).tolist()))
            import math
            for key,value in metrics.items():
                if not math.isfinite(value) or (key.endswith('_finite') and value!=1.):return 'nonfinite_'+key,metrics
                if key in thresholds and value>thresholds[key]:return 'mass_drift_'+key,metrics
            # Absolute emergency guards stay independent of stale image mass.
            for key,limit in [('position_max',8.),('log_scale_max',.5),('opacity_max',.3),('rotation_max',1.)]:
                if metrics[key]>limit:return 'emergency_'+key,metrics
            return None,metrics
        if guard!='strict':raise ValueError('Unknown temporal image drift guard')
        metrics={}
        for key,value in [('position',position),('log_scale',log_scale),('opacity',opacity),('rotation',rotation)]:
            suffix='_radians' if key=='rotation' else ''
            metrics[key+'_p99'+suffix]=torch.quantile(value,.99)
            metrics[key+'_max'+suffix]=value.max()
        names=list(metrics);values=torch.stack([metrics[k] for k in names]).tolist()
        metrics=dict(zip(names,values))
        import math
        for key,value in metrics.items():
            if not math.isfinite(value) or value>DRIFT_LIMITS[key]:return 'drift_'+key,metrics
        return None,metrics


def original_solve_reason(solver,gaussians,cameras,iteration,initial_field):
    """Same decision in prefetch and inference; no stale row cache is accepted."""
    state=getattr(solver,'_temporal_image_state',None)
    if state is None:return 'cold_start'
    xyz=gaussians.get_xyz
    if initial_field is None or initial_field.shape!=(len(xyz),3,3):return 'incompatible_field'
    if state.xyz.shape!=xyz.shape:return 'node_count'
    if getattr(state,'row_storage',None)!=int(xyz.data_ptr()):return 'row_storage_changed'
    if state.camera_key!=solver._radiance_camera_signature(cameras):return 'cameras'
    if iteration<=state.iteration:return 'iteration_restart'
    if adaptive_recovery_enabled():
        return recovery_policy(solver).reason(iteration,
            getattr(solver,'_last_original_image_solve_iteration',None))
    if getattr(solver,'_topology_proxy_disabled',False):return 'accuracy_guard_disabled_proxy'
    interval=int(os.environ.get('PNFSURF_RUN_TOPOLOGY_EXACT_INTERVAL','32'))
    if interval<1:raise ValueError('Original-objective correction interval must be positive')
    last=getattr(solver,'_last_original_image_solve_iteration',None)
    if last is None or iteration-last>=interval:return 'periodic_original_correction'
    return None


@torch.no_grad()
def approximation_audit(solver,candidate,reference,exact,scatter,anchor,gamma,rho,record):
    """Measure against this SAME current full objective, not a stale proxy."""
    from projective_field import _project_psd_trace_one,TRITON_AVAILABLE
    image_grad,image_energy=exact.gradient_energy(candidate,True)
    geometry=(solver._gradient_and_energy_triton if candidate.is_cuda and TRITON_AVAILABLE
              else solver._gradient_and_energy)
    gradient,energies=geometry(candidate,scatter,anchor,gamma,rho,True)
    gradient.add_(image_grad,alpha=solver.lambda_img)
    step=float(record['step_size'])
    projected=_project_psd_trace_one(candidate-step*gradient,solver.solver_chunk_size,
        solver.spectral_backend,solver.spectral_diagnostics)
    residual=float((candidate-projected).norm()/(math.sqrt(9*len(candidate))*step))
    candidate_energy=float(sum(energies.values())+solver.lambda_img*image_energy)
    reference_energy=float(record['energy']['objective'])
    relative=float((candidate-reference).norm()/reference.norm().clamp_min(1e-12))
    # Tensor error covers ALL nodes. Axis angles are deterministic diagnostics
    # on up to16384 nodes, excluding ill-defined near-isotropic eigenspaces.
    stride=max(1,math.ceil(len(candidate)/16384))
    val,vec=torch.linalg.eigh(reference[::stride]);_,candvec=torch.linalg.eigh(candidate[::stride])
    valid=(val[:,2]-val[:,1])>=.1
    dot=(vec[:,:,2]*candvec[:,:,2]).sum(-1).abs().clamp(0,1)
    angle=torch.acos(dot[valid])*180/math.pi
    p95=float(torch.quantile(angle,.95)) if angle.numel() else None
    passed=(math.isfinite(relative) and relative<=.01 and math.isfinite(residual)
            and math.isfinite(candidate_energy) and (p95 is None or p95<=3.))
    return dict(passed=passed,scope='same_current_full_objective_NOT_final_reconstruction',
        all_node_relative_field_l2=relative,original_projected_gradient_residual=residual,
        original_tolerance=solver.solver_tolerance,
        candidate_original_energy=candidate_energy,reference_original_energy=reference_energy,
        relative_objective_gap=(candidate_energy-reference_energy)/max(1.,abs(reference_energy)),
        axis_sample_stride=stride,axis_valid_samples=int(angle.numel()),
        axis_p95_degrees=p95,axis_mean_degrees=float(angle.mean()) if angle.numel() else None,
        acceptance_limits=dict(relative_field_l2=.01,nondegenerate_axis_p95_degrees=3.),
        original_exact_correction_applied=True)


@torch.no_grad()
def solve_temporal(solver,gaussians,cameras,render_pipe,iteration,rebuild_topology,
    scatter,anchor,gamma,rho,initial_field,max_steps,prediction_previous):
    from pnf_rendering import build_rendering_objective
    camera_key=solver._radiance_camera_signature(cameras)
    state=getattr(solver,'_temporal_image_state',None)
    reason,drift=('cold_start',{}) if state is None else state.refresh_reason(gaussians,iteration,
        solver.image_temporal_interval,rebuild_topology,camera_key,solver.image_temporal_guard)
    refresh_reason = reason
    approximate=topology_proxy_enabled()
    adaptive = adaptive_recovery_enabled()
    controller = recovery_policy(solver) if adaptive else None
    exact_reason=(original_solve_reason(solver,gaussians,cameras,iteration,initial_field)
                  if approximate else None)
    if exact_reason is not None:reason=exact_reason
    audit=None
    recovery_action=None
    kwargs=dict(initial_field=initial_field,max_steps=max_steps,prediction_previous=prediction_previous)
    if reason is not None:
        bootstrap=(exact_reason is not None if approximate else
            state is None or rebuild_topology or initial_field is None or initial_field.shape!=anchor.shape)
        from pnf_runtime_acceleration import enabled, streaming_majorizer
        can_stream=(enabled() and not bootstrap and bool(cameras) and initial_field.is_cuda
            and solver.image_operator in ('fused_cuda','fused_cuda_warp','fused_cuda_adaptive')
            and getattr(solver,'_scheduled_image',None) is None
            and getattr(gaussians,'_study_pending_observations',None) is None)
        if can_stream:
            proxy=streaming_majorizer(gaussians,cameras,render_pipe,solver.image_min_alpha,
                initial_field,solver.image_operator)
        else:
            from pnf_refresh_schedule import take_image
            exact=take_image(solver,gaussians,cameras,render_pipe,iteration)
            if exact is None:
                exact=build_rendering_objective(gaussians,cameras,render_pipe,solver.image_min_alpha,
                    solver.image_gpu_budget_mb,evaluation_backend=solver.image_operator,
                    weight_cache_mb=solver.image_weight_cache_mb)
            if bootstrap:
                candidate=None
                if approximate and (exact_reason=='periodic_original_correction' or
                        adaptive and exact_reason=='accuracy_guard_recovery' and controller.trial_due(iteration)):
                    # Periodic checks audit the path that would actually have
                    # run (lagged or fresh). Recovery trials always use a fresh
                    # current all-view tangent; their output is never applied.
                    audit_lagged = (adaptive and exact_reason=='periodic_original_correction'
                                    and refresh_reason is None)
                    proposal=state.proxy if audit_lagged else DiagonalImageMajorizer(exact,initial_field)
                    candidate,candidate_record=solver._solve_pnf_fista(scatter,anchor,gamma,rho,
                        image_objective=proposal,**kwargs)
                    if not candidate_record['converged']:
                        raise RuntimeError('Periodic topology proxy failed surrogate convergence')
                    del proposal
                field,record=solver._solve_pnf_fista(scatter,anchor,gamma,rho,image_objective=exact,**kwargs)
                if not record['converged']:raise RuntimeError('Temporal bootstrap failed original-current certificate')
                if candidate is not None:
                    audit=approximation_audit(solver,candidate,field,exact,scatter,anchor,gamma,rho,record)
                    audit['proposal_source']='lagged_used_path' if audit_lagged else 'fresh_current_tangent' if adaptive else 'fresh_current_tangent'
                    if adaptive:
                        recovery_action=controller.observe(iteration,audit)
                        solver._topology_proxy_disabled=controller.recovering
                    elif not audit['passed']:solver._topology_proxy_disabled=True
                    del candidate
                proxy=DiagonalImageMajorizer(exact,field)
                if approximate:solver._last_original_image_solve_iteration=int(iteration)
            else:
                proxy=DiagonalImageMajorizer(exact,initial_field)
            del exact
        proxy.metadata.update(version=OBJECTIVE_VERSION,approximation='lagged_tangent_diagonal',
            reference_iteration=int(iteration),original_current_objective_certified=False)
        state=TemporalImageState(proxy,gaussians,iteration,camera_key)
        solver._temporal_image_state=state
        if not bootstrap:
            field,record=solver._solve_pnf_fista(scatter,anchor,gamma,rho,image_objective=proxy,**kwargs)
            if not record['converged']:raise RuntimeError('Refreshed temporal surrogate did not converge')
    else:
        bootstrap=False
        field,record=solver._solve_pnf_fista(scatter,anchor,gamma,rho,image_objective=state.proxy,**kwargs)
        if not record['converged']:raise RuntimeError('Temporal image surrogate did not converge')
    record.update(temporal_image_approximation=True,exact_image_refreshed=reason is not None,
        original_current_objective_certified=bootstrap,
        temporal_reference_iteration=state.iteration,temporal_age=int(iteration-state.iteration),
        temporal_refresh_reason=reason,temporal_drift=drift,temporal_drift_limits=DRIFT_LIMITS,
        temporal_guard=solver.image_temporal_guard,temporal_mass_limits=MASS_LIMITS if solver.image_temporal_guard=='mass' else None,
        residual_objective='original_current' if bootstrap else 'lagged_diagonal_surrogate_NOT_original_current')
    record.update(topology_proxy_enabled=approximate,
        topology_proxy_used=bool(approximate and rebuild_topology and not bootstrap),
        original_solve_reason=exact_reason,topology_proxy_audit=audit,
        topology_proxy_disabled=bool(getattr(solver,'_topology_proxy_disabled',False)),
        adaptive_proxy_recovery=controller.snapshot() if adaptive else None,
        proxy_recovery_action=recovery_action,
        field_update_interval=solver.field_update_interval)
    return field,record
