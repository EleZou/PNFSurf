#!/usr/bin/env python3
"""Dense-reference, adjoint, convex-bound, FISTA and real-rasterizer tests."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pnf_rendering import (FrozenView,FrozenRenderingObjective,pack_symmetric,
    unpack_symmetric,sparse_apply,render_observation,build_rendering_objective)
from projective_field import ProjectiveSurfaceField,_project_psd_trace_one


def dense_view(b,target,omega):
    rows,cols=b.nonzero(as_tuple=True)
    counts=torch.bincount(rows,minlength=len(b))
    offsets=torch.cat((counts.new_zeros(1),counts.cumsum(0)))
    return FrozenView(offsets,cols.to(torch.int32),b[rows,cols],target,omega,b.shape[1])


def unit_tests(device,dtype):
    torch.manual_seed(2718)
    options=dict(device=device,dtype=dtype)
    b=torch.rand((9,5),**options)
    b[b<.45]=0; b[:,0]+=.1; b/=b.sum(-1,keepdim=True)
    b[0]=0
    normals=torch.nn.functional.normalize(torch.randn((9,3),**options),dim=-1)
    target=pack_symmetric(normals[:,:,None]*normals[:,None,:])
    omega=torch.rand(9,**options); omega[0]=0
    view=dense_view(b,target,omega)
    obs=FrozenRenderingObjective([view],5,torch.device(device),normalization=2.)
    # Original caller tensors changing must not change fixed observations.
    saved=view.target.clone(); target.add_(1)
    torch.testing.assert_close(view.target,saved)
    target=saved
    x=torch.randn((5,6),**options,requires_grad=True)
    p=unpack_symmetric(x)
    energy=.5*((b@x-target).square()*omega[:,None]).sum()/2
    reference=torch.autograd.grad(energy,x)[0]
    grad,actual=obs.gradient_energy(p)
    tolerance=2e-6 if dtype==torch.float32 else 1e-11
    torch.testing.assert_close(actual,energy,atol=tolerance,rtol=tolerance)
    torch.testing.assert_close(pack_symmetric(grad),reference,atol=tolerance,rtol=tolerance)
    torch.testing.assert_close(pack_symmetric(p).square().sum(),p.square().sum(),atol=tolerance,rtol=tolerance)
    residual=torch.randn((9,6),**options)
    bx=sparse_apply(view.offsets,view.columns,view.weights,x.detach(),5)
    bt=sparse_apply(view.offsets,view.columns,view.weights,residual,5,True)
    torch.testing.assert_close((bx*residual).sum(),(x.detach()*bt).sum(),atol=tolerance*5,rtol=tolerance)
    hessian=b.T@(omega[:,None]*b)/2
    eigmax=torch.linalg.eigvalsh(hessian).max()
    assert float(eigmax)<=float(obs.lipschitz)+tolerance
    torch.testing.assert_close(obs.column_mass,(b.T@omega)/2,atol=tolerance,rtol=tolerance)
    # World versus camera coordinates for a non-identity camera rotation.
    rotation=torch.linalg.qr(torch.randn((3,3),**options))[0]
    tensor=unpack_symmetric(b@x.detach())
    target_tensor=unpack_symmetric(target)
    camera_residual=rotation@(tensor-target_tensor)@rotation.T
    torch.testing.assert_close(camera_residual.square().sum(),
        (tensor-target_tensor).square().sum(),atol=tolerance*20,rtol=tolerance)
    if dtype==torch.float64:
        direction=unpack_symmetric(torch.randn((5,6),**options))
        eps=1e-5
        plus=obs.gradient_energy(p+eps*direction)[1]
        minus=obs.gradient_energy(p-eps*direction)[1]
        torch.testing.assert_close((plus-minus)/(2*eps),(grad*direction).sum(),atol=1e-9,rtol=1e-9)
    # A one-node problem has a closed-form constrained minimizer.
    one_b=torch.ones((1,1),**options)
    one_t=pack_symmetric(torch.diag(torch.tensor([0.,0.,1.],**options))[None])
    one=FrozenRenderingObjective([dense_view(one_b,one_t,torch.ones(1,**options))],1,torch.device(device))
    opt=SimpleNamespace(pnfsurf=True,pnfsurf_lambda_img=.7,pnfsurf_solver_tol=1e-5 if device=='cuda' else 1e-9,
        pnfsurf_solver_max_steps=500,pnfsurf_predict_warm_start=True)
    solver=ProjectiveSurfaceField(opt)
    anchor=torch.eye(3,**options)[None]/3
    scatter=torch.diag(torch.tensor([.4,.2,.1],**options))[None]
    rho=torch.tensor([1.3],**options); gamma=torch.tensor([.1],**options)
    solution,record=solver._solve_pnf(scatter,anchor,gamma,rho,
        prediction_previous=anchor*1.01,image_objective=one)
    expected=_project_psd_trace_one((rho[:,None,None]*anchor+.7*unpack_symmetric(one_t)
        -gamma[:,None,None]*scatter)/(rho[:,None,None]+.7),1000)
    assert record['converged'],record
    torch.testing.assert_close(solution,expected,atol=2e-5 if device=='cuda' else 1e-8,rtol=1e-6)
    assert not solution.requires_grad
    torch.testing.assert_close(solution.diagonal(dim1=-2,dim2=-1).sum(-1),torch.ones(1,**options),atol=tolerance,rtol=tolerance)
    assert float(torch.linalg.eigvalsh(solution).min())>=-tolerance
    assert 'image' in record['energy'] and record['image_lipschitz_bound']>0
    assert abs(record['step_size']-.95/(1.3+.7))<1e-6
    # lambda=0 must ignore the observation operator and retain the old path.
    solver.lambda_img=0.
    plain,a=solver._solve_pnf(scatter,anchor,gamma,rho)
    ignored,c=solver._solve_pnf(scatter,anchor,gamma,rho,image_objective=one)
    torch.testing.assert_close(plain,ignored,atol=0,rtol=0)
    assert a==c
    # Independent dense Eq.7+10 with each undirected edge counted ONCE.
    solver.lambda_img=.3
    solver.edge_src=torch.tensor([0,0,1,2,3],device=device)
    solver.edge_dst=torch.tensor([1,2,3,4,4],device=device)
    solver.edge_weight=torch.rand(5,**options)
    solver.edge_smooth_weight=torch.rand(5,**options)
    solver.edge_direction=torch.nn.functional.normalize(torch.randn((5,3),**options),dim=-1)
    anchors=torch.eye(3,**options)[None].repeat(5,1,1)/3
    scatters=torch.eye(3,**options)[None].repeat(5,1,1)*.2
    rhos=torch.rand(5,**options)+.25;gammas=torch.rand(5,**options)
    def dense_energy(packed):
        matrices=unpack_symmetric(packed)
        mi,mj=matrices[solver.edge_src],matrices[solver.edge_dst]
        difference=mi-mj;d=solver.edge_direction
        gradient=torch.einsum('eij,ej->ei',mi+mj,d)
        value=torch.einsum('ei,eij,ej->e',d,difference,d)
        edge=.5*(solver.edge_weight*solver.edge_smooth_weight*(
            solver.beta_s*difference.square().sum((-1,-2))+
            solver.beta_t*gradient.square().sum(-1)+solver.beta_q*value.square())).sum()
        nodes=(gammas[:,None,None]*scatters*matrices).sum()+.5*(
            rhos[:,None,None]*(matrices-anchors).square()).sum()
        image=.3*.5*((b@packed-target).square()*omega[:,None]).sum()/2
        return nodes+edge+image
    gx,ge=solver._gradient_and_energy(p,scatters,anchors,gammas,rhos,True)
    ig,ie=obs.gradient_energy(p)
    expected_gradient=torch.autograd.grad(dense_energy(x),x)[0]
    torch.testing.assert_close(pack_symmetric(gx+.3*ig),expected_gradient,atol=tolerance*10,rtol=tolerance*10)
    torch.testing.assert_close(sum(ge.values())+.3*ie,dense_energy(x),atol=tolerance*10,rtol=tolerance*10)
    degree=torch.zeros(5,**options)
    for ends in (solver.edge_src,solver.edge_dst):degree.index_add_(0,ends,solver.edge_weight*solver.edge_smooth_weight)
    bound=rhos.max()+2*degree.max()*(solver.beta_s+solver.beta_t+solver.beta_q)+.3*obs.lipschitz
    if dtype==torch.float64:
        full_hessian=torch.autograd.functional.hessian(dense_energy,x).reshape(30,30)
        eigenvalues=torch.linalg.eigvalsh(full_hessian)
        assert eigenvalues.max()<=bound+1e-10
        assert eigenvalues.min()>=rhos.min()-1e-10
    solved,combined_record=solver._solve_pnf(scatters,anchors,gammas,rhos,image_objective=obs)
    assert combined_record['converged']
    assert float(dense_energy(pack_symmetric(solved)))<=float(dense_energy(pack_symmetric(anchors)))+1e-6
    try:
        FrozenRenderingObjective([dense_view(b*2,target,omega)],5,torch.device(device))
    except ValueError: pass
    else: raise AssertionError('Unnormalized b accepted')
    return dict(passed=True,device=device,dtype=str(dtype),
        dense_gradient=True,adjoint=True,frozen_data=True,camera_world_equivalence=True,
        finite_difference=dtype==torch.float64,psd_trace=True,closed_form_solver=True,
        lipschitz_upper_bound=float(obs.lipschitz),hessian_eigenvalue=float(eigmax),
        lambda_zero_bitwise=True,solver_steps=record['steps'],combined_dense_equations=True,
        combined_solver_steps=combined_record['steps'],combined_lipschitz_bound=float(bound))


def real_scene_test(source, checkpoint, all_views=False):
    from arguments import ModelParams,OptimizationParams,PipelineParams
    from scene import Scene,GaussianModel
    from gaussian_renderer import render_normal
    parser=argparse.ArgumentParser()
    mp,op,pp=ModelParams(parser),OptimizationParams(parser),PipelineParams(parser)
    with tempfile.TemporaryDirectory(prefix='pnf_render_test_') as tmp:
        args=parser.parse_args(['-s',str(source),
            '-m',tmp,'--eval','--data_device','cpu'])
        gaussian=GaussianModel(args.sh_degree)
        scene=Scene(mp.extract(args),gaussian,shuffle=False)
        payload=torch.load(checkpoint)
        if isinstance(payload,dict): model,iteration=payload['gaussians'],payload['iteration']
        else: model,iteration=payload
        gaussian.restore(model,op.extract(args)); del model,payload
        cameras=scene.getTrainCameras(); camera=cameras[0]
        pipe=pp.extract(args)
        # Arbitrary symmetric tensors, not Gaussian normal projectors.
        torch.manual_seed(321)
        probe=unpack_symmetric(torch.randn((len(gaussian.get_xyz),6),device='cuda'))
        view,diag=render_observation(camera,gaussian,pipe,probe_field=probe)
        assert diag['field_error']<3e-5,diag
        replay,replay_diag=render_observation(camera,gaussian,pipe,probe_field=probe,backend='replay')
        assert replay_diag['field_error']<3e-5,replay_diag
        residual=torch.randn_like(view.target)*view.omega[:,None]
        sparse_adjoint=view.apply(residual,True)
        replay_adjoint=replay.apply(residual,True)
        torch.testing.assert_close(replay_adjoint,sparse_adjoint,atol=2e-4,rtol=3e-4)
        # Numerical adjoint identity independently checks transpose replay.
        lhs=(replay.apply(pack_symmetric(probe))*residual).sum()
        rhs=(pack_symmetric(probe)*replay_adjoint).sum()
        torch.testing.assert_close(lhs,rhs,atol=.02,rtol=1e-4)
        diag['replay']=replay_diag
        diag['adjoint_relative_error']=float((replay_adjoint-sparse_adjoint).norm()/sparse_adjoint.norm())
        ones=torch.ones((len(probe),1),device='cuda')
        rowsum=sparse_apply(view.offsets,view.columns,view.weights,ones,len(probe))[:,0]
        torch.testing.assert_close(rowsum[view.omega>0],torch.ones_like(rowsum[view.omega>0]),atol=3e-6,rtol=3e-6)
        # A constant positive camera depth must give camera +/-Z normals.
        depth=torch.ones((camera.image_height,camera.image_width),device='cuda')
        normal=render_normal(camera,depth)[:,2:-2,2:-2]
        assert float(normal[:2].abs().max())<1e-5
        assert float((normal[2].abs()-1).abs().max())<1e-5
        del probe,view,replay,residual,sparse_adjoint,replay_adjoint
        torch.cuda.synchronize(); start=time.perf_counter()
        objective=build_rendering_objective(gaussian,cameras if all_views else cameras[:1],pipe)
        torch.cuda.synchronize(); build_seconds=time.perf_counter()-start
        field=torch.eye(3,device='cuda')[None].repeat(len(gaussian.get_xyz),1,1)/3
        start=time.perf_counter()
        gradient,energy=objective.gradient_energy(field)
        torch.cuda.synchronize(); apply_seconds=time.perf_counter()-start
        assert torch.isfinite(gradient).all() and torch.isfinite(energy)
        return dict(passed=True,checkpoint_iteration=iteration,nodes=len(field),
            total_training_views=len(cameras),tested_views=len(objective.views),renderer_parity=diag,
            build_seconds=build_seconds,gradient_energy_seconds=apply_seconds,
            peak_memory_mib=torch.cuda.max_memory_allocated()/2**20,
            image_energy=float(energy),metadata=objective.metadata)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,help='Optional prepared scene for an additional GPU replay test')
    parser.add_argument('--checkpoint',type=Path,help='Trusted checkpoint for the optional scene test')
    parser.add_argument('--all-views',action='store_true')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args(); torch.set_num_threads(8)
    results=dict(unit=[unit_tests('cpu',torch.float64),unit_tests('cuda',torch.float32)])
    if bool(args.source) != bool(args.checkpoint): parser.error('--source and --checkpoint must be supplied together')
    if args.source: results['real_scene']=real_scene_test(args.source,args.checkpoint,args.all_views)
    results['passed']=True
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=2),flush=True)


if __name__=='__main__': main()
