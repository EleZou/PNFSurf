"""Full-objective-certified MM, with projected FISTA surrogate solves.

This is an opt-in solver change, not a claim of bitwise-identical iterates or
unchanged training quality. Every accepted field meets the ORIGINAL mapping
tolerance; no surrogate residual can certify the original problem. Data remain
fixed within each solve, and all original image observations are retained.
"""
import math
import copy
import torch
from pnf_image_majorizer import DiagonalImageMajorizer, verify_majorizer_step

SOLVER_VERSION = 'pnfsurf_image_certified_mm_fista_v2_tail_guard'


class CountedObjective:
    def __init__(self, objective):
        self.objective=objective
        self.gradient_calls=0
        self.energy_calls=0

    def __getattr__(self, key):
        return getattr(self.objective,key)

    def gradient_energy(self, field, collect=True):
        self.gradient_calls+=1
        return self.objective.gradient_energy(field,collect)

    def energy(self, field):
        self.energy_calls+=1
        return self.objective.energy(field)


@torch.no_grad()
def solve_certified(solver, scatter, anchor, gamma, rho, initial_field=None,
                    max_steps=None, prediction_previous=None, image_objective=None):
    from projective_field import _project_psd_trace_one, TRITON_AVAILABLE
    n=len(anchor)
    if image_objective is None or image_objective.n!=n or not n:
        raise ValueError('Certified solver needs a nonempty current frozen image objective')
    exact=CountedObjective(image_objective)
    target_tolerance=solver.solver_tolerance*solver.image_certificate_scale
    node_tolerance=solver.image_node_tolerance
    local_solver=solver
    if solver.image_certificate_scale<1 or node_tolerance>0:
        # Do not mutate the caller or the historical exact-FISTA tolerance.
        local_solver=copy.copy(solver)
        local_solver.solver_tolerance=target_tolerance*.5
    if not bool((torch.isfinite(rho)&(rho>0)).all()) or not all(
            math.isfinite(b) and b>=0 for b in (solver.beta_s,solver.beta_t,solver.beta_q)):
        raise ValueError('Certified convex inference needs positive rho and nonnegative beta')
    degree=torch.zeros_like(rho)
    if solver.edge_src is not None and solver.edge_src.numel() and not solver.disable_overlap:
        weight=solver.edge_weight
        if solver.edge_smooth_weight is not None and solver.edge_smooth_weight.shape==weight.shape:
            weight=weight*solver.edge_smooth_weight
        if not bool((torch.isfinite(weight)&(weight>=0)).all()):
            raise ValueError('Invalid convex graph weights')
        if not bool(torch.isfinite(solver.edge_direction).all()) or float(solver.edge_direction.norm(dim=-1).max())>1.000001:
            raise ValueError('Lipschitz bound requires normalized directions')
        degree.index_add_(0,solver.edge_src,weight);degree.index_add_(0,solver.edge_dst,weight)
    geom_l=rho.max()+2*degree.max()*(solver.beta_s+solver.beta_t+solver.beta_q)
    lipschitz=geom_l+solver.lambda_img*exact.lipschitz
    step=.95/lipschitz.clamp_min(1e-6)
    project=lambda p:_project_psd_trace_one(p,solver.solver_chunk_size,
        solver.spectral_backend,solver.spectral_diagnostics)
    use_triton=anchor.is_cuda and TRITON_AVAILABLE
    if getattr(solver,'require_accelerated',False) and not use_triton:
        raise RuntimeError('Required accelerated certified solve unavailable')
    gamma_scatter=gamma[:,None,None]*scatter
    buffer=torch.empty_like(anchor)
    def geometry(p,collect):
        if use_triton:
            return solver._gradient_and_energy_triton(p,scatter,anchor,gamma,rho,collect,
                gamma_scatter=gamma_scatter,gradient_buffer=buffer)
        return solver._gradient_and_energy(p,scatter,anchor,gamma,rho,collect)

    def evaluate(p):
        image_grad,image_energy=exact.gradient_energy(p,True)
        grad,energies=geometry(p,True)
        grad.add_(image_grad,alpha=solver.lambda_img)
        mapping=p-project(p-step*grad)
        residual=float(torch.linalg.vector_norm(mapping)/(math.sqrt(9*n)*step))
        node_residual=float(torch.linalg.vector_norm(mapping.reshape(n,9),dim=1).max()/(3*step))
        energies['image']=solver.lambda_img*image_energy
        return dict(tangent=(image_grad,image_energy),energy=sum(energies.values()),
            energies=energies,residual=residual,node_residual=node_residual)

    def certified(evaluation):
        return (math.isfinite(evaluation['residual']) and evaluation['residual']<=target_tolerance
            and (node_tolerance<=0 or evaluation['node_residual']<=node_tolerance))

    compatible=(initial_field is not None and initial_field.shape==anchor.shape
        and bool(torch.isfinite(initial_field).all()))
    field=project(initial_field.detach() if compatible else anchor)
    current=evaluate(field)
    initial_energy=current['energy'].clone()
    prediction=dict(attempted=False,accepted=False,beta=solver.prediction_beta)
    if (not certified(current) and solver.predict_warm_start
            and prediction_previous is not None):
        from pnfsurf_optim import safe_prediction
        def objective(candidate):
            if candidate is field:
                return current['energy']
            _,energies=geometry(candidate,True)
            return sum(energies.values())+solver.lambda_img*exact.energy(candidate)
        predicted,prediction=safe_prediction(field,prediction_previous,solver.prediction_beta,project,objective)
        if prediction['accepted']:
            field=predicted;current=evaluate(field)

    history=[];inner_steps=0;fallback_reason=None;fallback_record=None
    for correction in range(solver.image_mm_max_updates):
        if certified(current):
            break
        surrogate=DiagonalImageMajorizer(exact,field,tangent_evaluation=current['tangent'])
        if node_tolerance>0 and current['residual']<=target_tolerance:
            local_solver.solver_tolerance=min(local_solver.solver_tolerance,target_tolerance*.05)
        candidate,inner=local_solver._solve_pnf_fista(scatter,anchor,gamma,rho,initial_field=field,
            max_steps=max_steps,prediction_previous=None,image_objective=surrogate)
        inner_steps+=inner['steps']
        audited=evaluate(candidate)
        # The exact evaluator's geometric values avoid relying on separately
        # rounded geometry reductions in the inner solver's float record.
        geom_after=sum(v for k,v in audited['energies'].items() if k!='image')
        surrogate_after=geom_after+solver.lambda_img*surrogate.energy(candidate)
        try:
            guard=verify_majorizer_step(current['energy'],audited['energy'],surrogate_after)
        except RuntimeError as error:
            fallback_reason='surrogate_descent_guard: '+str(error)
            history.append(dict(correction=correction+1,accepted=False,reason=fallback_reason,
                inner_steps=inner['steps'],exact_residual=audited['residual']))
            break
        history.append(dict(correction=correction+1,accepted=True,inner_steps=inner['steps'],
            surrogate_converged=inner['converged'],surrogate_residual=inner['projected_gradient_residual'],
            exact_residual=audited['residual'],exact_node_max_residual=audited['node_residual'],guard=guard))
        field=candidate;current=audited
    if not certified(current):
        fallback_reason=fallback_reason or 'maximum_local_corrections_reached'
        field,fallback_record=local_solver._solve_pnf_fista(scatter,anchor,gamma,rho,initial_field=field,
            max_steps=max_steps,prediction_previous=None,image_objective=exact)
        current=evaluate(field)
    # Do not silently accept a worse field, even if a truncated fallback exits.
    values=torch.stack((initial_energy,current['energy']))
    if not bool(torch.isfinite(values).all()):
        raise RuntimeError('Nonfinite certified full-objective energy')
    energy_slack=2e-6*max(1.,abs(float(initial_energy)),abs(float(current['energy'])))
    if float(current['energy'])>float(initial_energy)+energy_slack:
        raise RuntimeError('Certified solve increased the original objective')
    if not certified(current):
        # A failed original certificate is fatal regardless of whether the
        # caller enabled the historical generic require_convergence flag.
        raise RuntimeError('Original PNF residual failed certification after exact fallback: '+str(current['residual']))
    energies={k:float(v) for k,v in current['energies'].items()}
    energies['objective']=sum(energies.values())
    record=dict(solver='certified_mm_inner_projected_fista',solver_version=SOLVER_VERSION,
        objective_version=exact.metadata['version'],image_objective=dict(exact.metadata),
        lambda_img=solver.lambda_img,steps=inner_steps+(fallback_record['steps'] if fallback_record else 0),
        inner_fista_steps=inner_steps,mm_updates=len(history),converged=True,
        tolerance=solver.solver_tolerance,projected_gradient_residual=current['residual'],
        certificate_tolerance=target_tolerance,exact_node_max_residual=current['node_residual'],
        node_certificate_tolerance=node_tolerance if node_tolerance>0 else None,
        residual_definition='RMS feasible projected-gradient mapping of original full objective',
        residual_objective='original_full_coupled_objective',
        exact_projected_gradient_residual=current['residual'],exact_residual_audited=True,
        exact_objective_converged=True,original_objective_certified=True,
        exact_gradient_calls=exact.gradient_calls,exact_energy_calls=exact.energy_calls,
        original_energy_before=float(initial_energy),original_energy_after=float(current['energy']),
        original_energy_decrease=float(initial_energy-current['energy']),
        warm_start_already_stationary=not history and fallback_record is None,
        reused_exact_tangent_evaluation=True,observations_reused_across_gaussian_updates=False,
        fallback_used=fallback_record is not None,fallback_reason=fallback_reason,
        fallback_record=fallback_record,prediction=prediction,
        step_size=float(step),lipschitz_bound=float(lipschitz),
        geometric_lipschitz_bound=float(geom_l),image_lipschitz_bound=float(solver.lambda_img*exact.lipschitz),
        strong_convexity_modulus=float(rho.min()),energy=energies,history=history,
        edge_operator='triton_atomic' if use_triton else 'chunked_reference',
        base_operator='triton_fused' if use_triton else 'torch',spectral_backend=solver.spectral_backend,
        momentum_restarted=True,certification_frequency='every_accepted_field_update',
        stopping_precheck='original_full_objective_mapping')
    return field.detach(),record
