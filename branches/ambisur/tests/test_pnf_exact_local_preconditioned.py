#!/usr/bin/env python3
"""Exact coupled-image node metric: Hessian bound and minimizer checks.

CPU is the default and can run while the frozen training queue owns the GPU.
CUDA must be requested explicitly and only in a later serial experiment slot.
"""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from projective_field import ProjectiveSurfaceField,_project_psd_trace_one
from pnf_rendering import FrozenRenderingObjective,pack_symmetric,unpack_symmetric
from test_pnf_rendering import dense_view


def check(device):
    torch.manual_seed(28641)
    kw=dict(device=device,dtype=torch.float64 if device=='cpu' else torch.float32)
    n=16;b=torch.rand(31,n,**kw);b/=b.sum(-1,keepdim=True)
    b[0]=0;b[0,0]=1
    omega=torch.ones(31,**kw);omega[0]=100
    normal=torch.nn.functional.normalize(torch.randn(31,3,**kw),dim=-1)
    target=pack_symmetric(normal[:,:,None]*normal[:,None,:])
    obs=FrozenRenderingObjective([dense_view(b,target,omega)],n,torch.device(device))
    opt=SimpleNamespace(pnfsurf=True,pnfsurf_lambda_img=.3,pnfsurf_img_mode='exact',
        pnfsurf_img_mapping_stop=True,pnfsurf_img_local_preconditioned=True,
        pnfsurf_solver_max_steps=5000,pnfsurf_solver_tol=1e-8 if device=='cpu' else 1e-5)
    solver=ProjectiveSurfaceField(opt)
    solver.edge_src=torch.arange(n-1,device=device);solver.edge_dst=solver.edge_src+1
    solver.edge_weight=torch.rand(n-1,**kw);solver.edge_smooth_weight=torch.ones(n-1,**kw)
    solver.edge_direction=torch.nn.functional.normalize(torch.randn(n-1,3,**kw),dim=-1)
    anchor=torch.eye(3,**kw)[None].repeat(n,1,1)/3
    gamma=torch.full((n,),.04,**kw);rho=torch.linspace(.3,.8,n,**kw)
    s=torch.randn(n,3,3,**kw);scatter=s@s.transpose(-1,-2)
    with torch.no_grad():
        reference,original=solver._solve_pnf_fista(scatter,anchor,gamma,rho,image_objective=obs)
        assert original['converged'] and not original['local_image_preconditioned']
        solver.image_exact_local_preconditioned=True
        candidate,fast=solver._solve_pnf_fista(scatter,anchor,gamma,rho,image_objective=obs)
        assert fast['converged'] and fast['exact_image_node_preconditioned']
        assert fast['objective_version']==original['objective_version']
        tol=2e-6 if device=='cpu' else 2e-4
        torch.testing.assert_close(candidate,reference,atol=tol,rtol=tol)
        grad,_=solver._gradient_and_energy(candidate,scatter,anchor,gamma,rho,False)
        ig,_=obs.gradient_energy(candidate,False);grad+=.3*ig
        mapped=_project_psd_trace_one(candidate-fast['step_size']*grad,1000)
        residual=float((candidate-mapped).norm()/((9*n)**.5*fast['step_size']))
        assert residual<=solver.solver_tolerance*1.1
        assert float(torch.linalg.eigvalsh(candidate).min())>=-tol
        torch.testing.assert_close(candidate.diagonal(dim1=-2,dim2=-1).sum(-1),torch.ones(n,**kw),atol=tol,rtol=0)
        assert not candidate.requires_grad
        majorizer_eig=None
        if device=='cpu':
            degree=torch.zeros(n,**kw)
            degree.index_add_(0,solver.edge_src,solver.edge_weight)
            degree.index_add_(0,solver.edge_dst,solver.edge_weight)
            bound=rho+2*degree*(solver.beta_s+solver.beta_t+solver.beta_q)+.3*obs.column_mass
            def gradient(p):
                g,_=solver._gradient_and_energy(p,scatter,anchor,gamma,rho,False)
                ig,_=obs.gradient_energy(p,False)
                return pack_symmetric(g+.3*ig).flatten()
            g0=gradient(torch.zeros_like(anchor));columns=[]
            for i in range(n*6):
                basis=torch.zeros(n*6,**kw);basis[i]=1
                columns.append(gradient(unpack_symmetric(basis.reshape(n,6)))-g0)
            hessian=torch.stack(columns,1)
            majorizer_eig=float(torch.linalg.eigvalsh(torch.diag(bound.repeat_interleave(6))-
                (hessian+hessian.T)/2).min())
            assert majorizer_eig>=-1e-9
    return dict(device=device,passed=True,global_steps=original['steps'],node_metric_steps=fast['steps'],
        independent_original_mapping=residual,hessian_majorizer_min_eigenvalue=majorizer_eig,
        rms_field_difference=float((candidate-reference).square().mean().sqrt()),
        objective_difference=float(fast['energy']['objective']-original['energy']['objective']),
        unchanged_exact_objective=True,legacy_option_does_not_enable_exact_metric=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--output',type=Path);args=parser.parse_args();torch.set_num_threads(8)
    result=check(args.device)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open('x') as handle:json.dump(result,handle,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2,allow_nan=False))
