#!/usr/bin/env python3
"""Experimental surrogate labels, invalidation and frozen-cache ownership."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import torch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from pnf_image_temporal import TemporalImageState,solve_temporal
from projective_field import ProjectiveSurfaceField
from pnf_rendering import FrozenRenderingObjective,pack_symmetric
from test_pnf_rendering import dense_view


def check(device):
    torch.manual_seed(73);kw=dict(device=device,dtype=torch.float32);n=20
    g=SimpleNamespace(get_xyz=torch.zeros(n,3,**kw),get_scaling=torch.ones(n,3,**kw),
        get_opacity=torch.full((n,1),.5,**kw),get_rotation=torch.tensor([[1.,0,0,0]],**kw).repeat(n,1))
    state=TemporalImageState(None,g,10,())
    assert state.refresh_reason(g,11,32,False,())[0] is None
    assert state.refresh_reason(g,42,32,False,())[0]=='maximum_age'
    assert state.refresh_reason(g,11,32,True,())[0]=='topology'
    assert state.refresh_reason(g,11,32,False,('changed',))[0]=='cameras'
    for attr,delta in [('get_xyz',2.),('get_scaling',1.),('get_opacity',.4)]:
        before=getattr(g,attr).clone();getattr(g,attr).add_(delta)
        assert state.refresh_reason(g,11,32,False,())[0].startswith('drift_')
        getattr(g,attr).copy_(before)
    g.get_rotation.copy_(torch.tensor([[0.,1,0,0]],**kw));assert 'rotation' in state.refresh_reason(g,11,32,False,())[0]
    g.get_rotation.copy_(state.rotation)
    assert state.xyz.data_ptr()!=g.get_xyz.data_ptr()
    mass_state=TemporalImageState(SimpleNamespace(column_mass=torch.ones(n,**kw)),g,10,())
    assert mass_state.refresh_reason(g,11,32,False,(),'mass')[0] is None
    g.get_xyz.add_(.1)
    assert mass_state.refresh_reason(g,11,32,False,(),'mass')[0].startswith('mass_drift_')
    g.get_xyz.copy_(mass_state.xyz)
    b=torch.rand(33,n,**kw);b/=b.sum(-1,keepdim=True)
    normal=torch.nn.functional.normalize(torch.randn(33,3,**kw),dim=-1)
    target=pack_symmetric(normal[:,:,None]*normal[:,None,:]);omega=torch.ones(33,**kw)
    obs=FrozenRenderingObjective([dense_view(b,target,omega)],n,torch.device(device))
    solver=ProjectiveSurfaceField(SimpleNamespace(pnfsurf=True,pnfsurf_lambda_img=.1,
        pnfsurf_img_mode='temporal_mm',pnfsurf_img_mapping_stop=True,pnfsurf_img_temporal_interval=4,
        pnfsurf_solver_max_steps=500,pnfsurf_solver_tol=1e-4,pnfsurf_refresh_every_iter=True,pnfsurf_field_update_interval=1))
    anchor=torch.eye(3,**kw)[None].repeat(n,1,1)/3;scatter=anchor.clone()
    gamma=torch.ones(n,**kw)*.03;rho=torch.ones(n,**kw)*.5
    with patch('pnf_rendering.build_rendering_objective',return_value=obs) as build:
        p,r=solve_temporal(solver,g,[],None,10,False,scatter,anchor,gamma,rho,None,500,None)
        assert build.call_count==1 and r['original_current_objective_certified']
        proxy=solver._temporal_image_state.proxy
        g.get_xyz.add_(.0001)
        p,r=solve_temporal(solver,g,[],None,11,False,scatter,anchor,gamma,rho,p,500,None)
        assert build.call_count==1 and not r['original_current_objective_certified'] and not r['exact_image_refreshed']
        assert solver._temporal_image_state.proxy is proxy and r['temporal_age']==1
        assert r['residual_objective']=='lagged_diagonal_surrogate_NOT_original_current'
        p,r=solve_temporal(solver,g,[],None,14,False,scatter,anchor,gamma,rho,p,500,None)
        assert build.call_count==2 and r['exact_image_refreshed'] and not r['original_current_objective_certified']
        assert solver._temporal_image_state.proxy is not proxy and r['temporal_age']==0
        p,r=solve_temporal(solver,g,[],None,15,True,scatter,anchor,gamma,rho,p,500,None)
        assert build.call_count==3 and r['original_current_objective_certified']
        solver.image_temporal_guard='mass'
        p,r=solve_temporal(solver,g,[],None,16,False,scatter,anchor,gamma,rho,p,500,None)
        assert build.call_count==3 and r['temporal_guard']=='mass' and not r['original_current_objective_certified']
    assert not p.requires_grad and float(torch.linalg.eigvalsh(p).min())>=-1e-6
    torch.testing.assert_close(p.diagonal(dim1=-2,dim2=-1).sum(-1),torch.ones(n,**kw),atol=1e-6,rtol=1e-6)
    assert solver.field_update_interval==1
    return dict(device=device,passed=True,k=1,cold_bootstrap_exact=True,explicit_approximation_labels=True,
        age_and_drift_and_topology_guards=True,all_view_refresh_mock_count=3,no_gaussian_mutation=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(8)
    result=dict(passed=True,checks=[check(d) for d in ('cpu','cuda')]);a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
