#!/usr/bin/env python3
"""Node-metric Hessian upper bound and original-surrogate stationarity audit."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import torch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from projective_field import ProjectiveSurfaceField,_project_psd_trace_one
from pnf_rendering import FrozenRenderingObjective,pack_symmetric,unpack_symmetric
from pnf_image_majorizer import DiagonalImageMajorizer
from test_pnf_rendering import dense_view


def check(device):
    torch.manual_seed(846);dtype=torch.float64 if device=='cpu' else torch.float32
    kw=dict(device=device,dtype=dtype);n=16
    b=torch.rand(31,n,**kw);b/=b.sum(-1,keepdim=True)
    b[0]=0;b[0,0]=1
    omega=torch.ones(31,**kw);omega[0]=20
    normal=torch.nn.functional.normalize(torch.randn(31,3,**kw),dim=-1)
    target=pack_symmetric(normal[:,:,None]*normal[:,None,:])
    obs=FrozenRenderingObjective([dense_view(b,target,omega)],n,torch.device(device))
    opt=SimpleNamespace(pnfsurf=True,pnfsurf_lambda_img=.3,pnfsurf_img_mode='exact',
        pnfsurf_img_mapping_stop=True,pnfsurf_solver_max_steps=3000,pnfsurf_solver_tol=1e-8 if device=='cpu' else 1e-5)
    solver=ProjectiveSurfaceField(opt)
    solver.edge_src=torch.arange(n-1,device=device);solver.edge_dst=solver.edge_src+1
    solver.edge_weight=torch.rand(n-1,**kw);solver.edge_smooth_weight=torch.ones(n-1,**kw)
    solver.edge_direction=torch.nn.functional.normalize(torch.randn(n-1,3,**kw),dim=-1)
    anchor=torch.eye(3,**kw)[None].repeat(n,1,1)/3;gamma=torch.ones(n,**kw)*.04;rho=torch.ones(n,**kw)*.5
    s=torch.randn(n,3,3,**kw);scatter=s@s.transpose(-1,-2)
    major=DiagonalImageMajorizer(obs,anchor)
    with torch.no_grad():
        exact,er=solver._solve_pnf_fista(scatter,anchor,gamma,rho,image_objective=major)
        solver.image_local_preconditioned=True
        fast,fr=solver._solve_pnf_fista(scatter,anchor,gamma,rho,image_objective=major)
        assert er['converged'] and fr['converged'] and fr['local_image_preconditioned']
        tol=2e-6 if device=='cpu' else 2e-4
        torch.testing.assert_close(fast,exact,atol=tol,rtol=tol)
        g,_=solver._gradient_and_energy(fast,scatter,anchor,gamma,rho,False)
        ig,_=major.gradient_energy(fast,False);g+=.3*ig
        mapped=_project_psd_trace_one(fast-fr['step_size']*g,1000)
        residual=float((fast-mapped).norm()/((9*n)**.5*fr['step_size']))
        assert residual<=solver.solver_tolerance*1.1
        assert float(torch.linalg.eigvalsh(fast).min())>=-1e-6 and not fast.requires_grad
        # The non-diagonal exact image path must ignore this option.
        _,unchanged=solver._solve_pnf_fista(scatter,anchor,gamma,rho,image_objective=obs)
        assert not unchanged['local_image_preconditioned']
        eig=None
        if device=='cpu':
            degree=torch.zeros(n,**kw);degree.index_add_(0,solver.edge_src,solver.edge_weight)
            degree.index_add_(0,solver.edge_dst,solver.edge_weight)
            bound=rho+2*degree*(solver.beta_s+solver.beta_t+solver.beta_q)+.3*major.column_mass
            def grad(p):
                g,_=solver._gradient_and_energy(p,scatter,anchor,gamma,rho,False)
                ig,_=major.gradient_energy(p,False);return pack_symmetric(g+.3*ig).flatten()
            zero=torch.zeros_like(anchor);g0=grad(zero);columns=[]
            for k in range(n*6):
                basis=torch.zeros(n*6,**kw);basis[k]=1
                columns.append(grad(unpack_symmetric(basis.reshape(n,6)))-g0)
            h=torch.stack(columns,1);eig=float(torch.linalg.eigvalsh(torch.diag(bound.repeat_interleave(6))-(h+h.T)/2).min())
            assert eig>=-1e-9,eig
    return dict(device=device,passed=True,original_steps=er['steps'],preconditioned_steps=fr['steps'],
        independent_original_mapping=residual,hessian_majorizer_min_eigenvalue=eig,exact_path_unchanged=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(8)
    result=dict(passed=True,checks=[check(d) for d in ('cpu','cuda')]);a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
