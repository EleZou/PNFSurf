#!/usr/bin/env python3
"""Original-objective certification, cache reuse, warm exit and fallback tests."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from projective_field import ProjectiveSurfaceField,_project_psd_trace_one
from pnf_rendering import FrozenRenderingObjective,pack_symmetric
from pnf_image_majorizer import DiagonalImageMajorizer
from test_pnf_rendering import dense_view


def check(device):
    torch.manual_seed(73)
    kw=dict(device=device,dtype=torch.float64 if device=='cpu' else torch.float32)
    n=20;b=torch.rand(33,n,**kw);b[b<.65]=0;b[:,0]+=.01;b[:,-1]=0;b/=b.sum(-1,keepdim=True)
    omega=torch.rand(33,**kw);omega[0]=0
    normals=torch.nn.functional.normalize(torch.randn(33,3,**kw),dim=-1)
    target=pack_symmetric(normals[:,:,None]*normals[:,None,:])
    obs=FrozenRenderingObjective([dense_view(b,target,omega)],n,torch.device(device))
    opt=SimpleNamespace(pnfsurf=True,pnfsurf_lambda_img=.3,pnfsurf_img_mode='certified_mm',
        pnfsurf_img_mapping_stop=True,pnfsurf_solver_max_steps=1000,
        pnfsurf_solver_tol=1e-7 if device=='cpu' else 1e-4,pnfsurf_img_mm_max_updates=32,
        pnfsurf_predict_warm_start=True,pnfsurf_refresh_every_iter=True,pnfsurf_field_update_interval=1)
    solver=ProjectiveSurfaceField(opt)
    solver.edge_src=torch.tensor([0,1,2,3,4,6],device=device)
    solver.edge_dst=torch.tensor([1,2,3,4,6,7],device=device)
    solver.edge_weight=torch.rand(6,**kw);solver.edge_smooth_weight=torch.rand(6,**kw)
    solver.edge_direction=torch.nn.functional.normalize(torch.randn(6,3,**kw),dim=-1)
    anchor=torch.eye(3,**kw)[None].repeat(n,1,1)/3
    scatter=torch.randn(n,3,3,**kw);scatter=scatter@scatter.transpose(-1,-2)
    gamma=torch.full((n,),.03,**kw);rho=torch.linspace(.4,1,n,**kw)
    args=(scatter,anchor,gamma,rho)
    with torch.no_grad():
        reference,ref_record=solver._solve_pnf_fista(*args,image_objective=obs)
        solution,record=solver._solve_pnf(*args,image_objective=obs)
        assert record['converged'] and record['original_objective_certified']
        gradient,geom=solver._gradient_and_energy(solution,*args,True)
        ig,ie=obs.gradient_energy(solution)
        mapped=_project_psd_trace_one(solution-record['step_size']*(gradient+.3*ig),1000)
        measured=float((solution-mapped).norm()/((9*n)**.5*record['step_size']))
        assert measured<=solver.solver_tolerance*1.01
        rms=float((solution-reference).square().mean().sqrt())
        assert rms<10*solver.solver_tolerance/float(rho.min())
        torch.testing.assert_close(solution.diagonal(dim1=-2,dim2=-1).sum(-1),torch.ones(n,**kw),
            atol=1e-5 if device=='cuda' else 1e-10,rtol=1e-6)
        assert float(torch.linalg.eigvalsh(solution).min())>=-1e-6 and not solution.requires_grad
        if not record['fallback_used']:
            assert record['exact_gradient_calls']==1+record['mm_updates']
        # Already-converged warm field still gets an exact current-data audit.
        warm,wr=solver._solve_pnf(*args,initial_field=solution,image_objective=obs)
        assert wr['exact_gradient_calls']==1 and wr['mm_updates']==0
        assert wr['original_objective_certified'] and wr['warm_start_already_stationary']
        # Zero local budget forces an exact FISTA fallback, never surrogate acceptance.
        solver.image_mm_max_updates=0
        fallback,fr=solver._solve_pnf(*args,image_objective=obs)
        assert fr['fallback_used'] and fr['converged'] and fr['fallback_record']['solver']=='projected_fista'
        torch.testing.assert_close(fallback,reference,atol=1e-5,rtol=1e-5)
        # A deliberately non-solving fallback must fail closed, even without
        # pnfsurf_require_convergence. It cannot claim success on surrogate data.
        failed=False
        with patch.object(solver,'_solve_pnf_fista',return_value=(anchor,dict(steps=0))):
            try:solver._solve_pnf(*args,image_objective=obs)
            except RuntimeError as exc:failed='failed certification' in str(exc)
        assert failed
        # Tangent data reuse does not call the expensive operator again.
        evaluation=obs.gradient_energy(anchor)
        with patch.object(obs,'gradient_energy',side_effect=AssertionError('redundant exact replay')):
            major=DiagonalImageMajorizer(obs,anchor,tangent_evaluation=evaluation)
            g,e=major.gradient_energy(anchor)
        torch.testing.assert_close(g,evaluation[0]);torch.testing.assert_close(e,evaluation[1])
        # New targets must trigger a new full-gradient audit. No previous-problem cache.
        changed=FrozenRenderingObjective([dense_view(b,target.flip(0),omega)],n,torch.device(device))
        solver.image_mm_max_updates=32
        changed_field,cr=solver._solve_pnf(*args,initial_field=solution,image_objective=changed)
        assert cr['exact_gradient_calls']>1 and cr['original_objective_certified']
        # Same source default still routes to plain exact FISTA.
        solver.image_mode='exact'
        plain,pr=solver._solve_pnf(*args,image_objective=obs)
        torch.testing.assert_close(plain,reference,atol=1e-5,rtol=1e-5)
        assert pr['solver']=='projected_fista'
    return dict(device=device,passed=True,mm_updates=record['mm_updates'],
        exact_gradient_calls=record['exact_gradient_calls'],independent_exact_residual=measured,
        field_rms_vs_exact=rms,local_tangent_reuse=True,warm_exit_audited=True,
        fallback_checked=True,failed_certificate_rejected=True,no_stale_targets=True,
        default_exact_unchanged=True,k_preserved=solver.field_update_interval)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(8);result=dict(passed=True,checks=[check('cpu'),check('cuda')])
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
