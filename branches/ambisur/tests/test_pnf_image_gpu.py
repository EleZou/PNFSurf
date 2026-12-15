#!/usr/bin/env python3
"""Exact CUDA equivalence first; optional local-MM correctness tests second."""
import argparse
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pnf_rendering import ReplayView,FrozenRenderingObjective,pack_symmetric,unpack_symmetric
from projective_field import ProjectiveSurfaceField,_project_psd_trace_one
from test_pnf_rendering import dense_view


def synthetic_view():
    torch.manual_seed(912)
    n,w,h=31,19,21
    xy=torch.rand(n,2)*20
    conic=torch.zeros(n,4);conic[:,0]=.08;conic[:,2]=.12
    conic[:,3]=torch.linspace(.1,.95,n)
    yy,xx=torch.meshgrid(torch.arange(h),torch.arange(w),indexing='ij')
    t=torch.ones(h*w);b=torch.zeros(h*w,n);last=torch.zeros(h*w,dtype=torch.int32)
    active=torch.ones(h*w,dtype=torch.bool)
    for i in range(n):
        dx=xy[i,0]-xx.flatten();dy=xy[i,1]-yy.flatten()
        from ambisur_integration import _FOOTPRINT
        sigma, disabled = _FOOTPRINT or (2., False)
        power = -.5*(.08*dx.square()+.12*dy.square())
        if not disabled:
            power = torch.where(power < -.5*sigma*sigma, power*100., power)
        a=(conic[i,3]*torch.exp(power)).clamp_max(.99)
        accepted=active & (a>=1/255)
        nt=t*(1-a)
        active &= ~(accepted & (nt<.0001))
        accepted &= active
        b[:,i]=torch.where(accepted,a*t,0)
        t=torch.where(accepted,nt,t)
        last[accepted]=i+1
    alpha=b.sum(-1);valid=alpha>.5;valid[::7]=False
    b/=alpha.clamp_min(1e-8)[:,None];b[~valid]=0
    tiles=((w+15)//16)*((h+15)//16)
    ranges=torch.stack((torch.arange(tiles)*n,(torch.arange(tiles)+1)*n),-1).flatten().int()
    ids=torch.arange(n).repeat(tiles).int()
    target=pack_symmetric(_project_psd_trace_one(torch.randn(h*w,3,3),1000))
    omega=alpha*valid
    view=ReplayView(tuple(v.cuda() for v in (xy.flatten(),conic.flatten(),ranges,ids,last)),
        alpha.cuda(),valid.cuda(),target.cuda(),omega.cuda(),n,w,h,'synthetic_boundary')
    return view,b,target,omega


def exact_tests():
    view,b,target,omega=synthetic_view();n=b.shape[1]
    obs=FrozenRenderingObjective([view],n,torch.device('cuda'),normalization=3.)
    torch.manual_seed(18);field=unpack_symmetric(torch.randn(n,6,device='cuda'))
    reference,energy=obs.gradient_energy(field)
    dense=b.T@(omega[:,None]*(b@pack_symmetric(field.cpu())-target))/3
    torch.testing.assert_close(pack_symmetric(reference).cpu(),dense,atol=3e-6,rtol=3e-5)
    rows=[]
    for backend in ('fused_cuda','fused_cuda_warp'):
        obs.evaluation_backend=backend
        grad,e=obs.gradient_energy(field)
        torch.testing.assert_close(grad,reference,atol=3e-6,rtol=3e-5)
        torch.testing.assert_close(e,energy,atol=3e-6,rtol=3e-6)
        torch.testing.assert_close(obs.energy(field),energy,atol=3e-6,rtol=3e-6)
        g,missing=obs.gradient_energy(field,False)
        assert missing is None
        torch.testing.assert_close(g,reference,atol=3e-6,rtol=3e-5)
        # Non-default stream tests launch ordering and guard correctness.
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):sg,se=obs.gradient_energy(field)
        torch.cuda.current_stream().wait_stream(stream)
        torch.testing.assert_close(sg,reference,atol=3e-6,rtol=3e-5)
        torch.testing.assert_close(se,energy,atol=3e-6,rtol=3e-6)
        rows.append(dict(backend=backend,gradient_max_error=float((grad-reference).abs().max()),
            gradient_relative_error=float((grad-reference).norm()/reference.norm()),
            energy_relative_error=float((e-energy).abs()/energy.abs()),passed=True))
    # Empty masks, partial edge tiles and terminating opacity are not sampled.
    view.valid.zero_();view.omega.zero_()
    for backend in ('fused_cuda','fused_cuda_warp'):
        obs.evaluation_backend=backend;g,e=obs.gradient_energy(field)
        assert float(g.abs().max())==0 and float(e)==0
    return dict(passed=True,checks=rows,empty_valid_mask=True,nondefault_stream=True)


def approximate_tests(device):
    from pnf_image_majorizer import DiagonalImageMajorizer,verify_majorizer_step
    torch.manual_seed(182)
    kw=dict(device=device,dtype=torch.float64 if device=='cpu' else torch.float32)
    n=17;b=torch.rand(39,n,**kw);b[b<.7]=0;b[:,0]+=.1;b[:,-1]=0;b/=b.sum(-1,keepdim=True)
    target=pack_symmetric(_project_psd_trace_one(torch.randn(39,3,3,**kw),1000))
    omega=torch.rand(39,**kw);omega[0]=0
    exact=FrozenRenderingObjective([dense_view(b,target,omega)],n,torch.device(device),normalization=3.)
    reference=_project_psd_trace_one(torch.randn(n,3,3,**kw),1000)
    major=DiagonalImageMajorizer(exact,reference)
    tol=1e-5 if device=='cuda' else 1e-11
    g,e=major.gradient_energy(reference);eg,ee=exact.gradient_energy(reference)
    torch.testing.assert_close(g,eg,atol=tol,rtol=tol);torch.testing.assert_close(e,ee,atol=tol,rtol=tol)
    gaps=[]
    for _ in range(8):
        trial=unpack_symmetric(torch.randn(n,6,**kw))
        grad,energy=major.gradient_energy(trial)
        d=trial-reference
        expected=major.e0+(major.g0*d+.5*major.column_mass[:,None,None]*d.square()).sum()
        torch.testing.assert_close(energy,expected,atol=tol,rtol=tol)
        torch.testing.assert_close(grad,major.g0+major.column_mass[:,None,None]*d,atol=tol,rtol=tol)
        gaps.append(float(energy-exact.energy(trial)));assert gaps[-1]>=-tol
        accum=torch.randn_like(trial);saved=accum.clone()
        got=major.add_gradient(trial,accum,.1,True)
        torch.testing.assert_close(accum,saved+.1*grad,atol=tol,rtol=tol)
        torch.testing.assert_close(got,energy,atol=tol,rtol=tol)
    h=b.T@(omega[:,None]*b)/3
    assert float(torch.linalg.eigvalsh(torch.diag(major.column_mass)-h).min())>=-tol
    if device=='cpu':
        direction=unpack_symmetric(torch.randn(n,6,**kw));eps=1e-5
        numerical=(major.energy(trial+eps*direction)-major.energy(trial-eps*direction))/(2*eps)
        torch.testing.assert_close(numerical,(grad*direction).sum(),atol=1e-9,rtol=1e-9)
    opt=SimpleNamespace(pnfsurf=True,pnfsurf_lambda_img=.1,pnfsurf_img_mode='diagonal_mm',
        pnfsurf_img_mapping_stop=True,pnfsurf_solver_max_steps=500,
        pnfsurf_solver_tol=1e-4 if device=='cuda' else 1e-8)
    solver=ProjectiveSurfaceField(opt)
    scatter=torch.eye(3,**kw)[None].repeat(n,1,1)*.1
    gamma=torch.ones(n,**kw)*.1;rho=torch.ones(n,**kw)*.5
    solved,record=solver._solve_pnf(scatter,reference,gamma,rho,image_objective=exact)
    assert record['converged'] and record['image_mm_guard']['passed'] and record['exact_residual_audited']
    torch.testing.assert_close(solved.diagonal(dim1=-2,dim2=-1).sum(-1),torch.ones(n,**kw),atol=tol,rtol=tol)
    assert float(torch.linalg.eigvalsh(solved).min())>=-tol and not solved.requires_grad
    # The original-coupled mapping is explicitly separate from surrogate convergence.
    assert record['residual_objective']=='diagonal_surrogate_not_exact_coupled_objective'
    rejected=False
    try:verify_majorizer_step(reference.new_tensor(1.),reference.new_tensor(2.),reference.new_tensor(3.))
    except RuntimeError:rejected=True
    assert rejected
    return dict(passed=True,device=device,min_upper_bound_gap=min(gaps),solver=record,
        finite_difference=device=='cpu',zero_column=True,guard_rejects_increase=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--approx',action='store_true');p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(8)
    result=dict(exact=exact_tests())
    if a.approx:result['approximate']=[approximate_tests(d) for d in ('cpu','cuda')]
    result['passed']=True;a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
