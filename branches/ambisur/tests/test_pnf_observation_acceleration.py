#!/usr/bin/env python3
"""R8 mask/support/target/mass/lifetime/stream tests, no training mutation."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from pnf_observation_acceleration import targets, mass_extension, preflight, finalize_diagnostics
from pnf_rendering import pack_symmetric, unpack_symmetric, fused_extension, ReplayView
from test_pnf_image_gpu import synthetic_view


def reference(normal,depth,alpha,threshold):
    h,w=depth.shape
    support=(torch.isfinite(alpha)&(alpha>=threshold)).reshape(h,w)&torch.isfinite(depth)&(depth>0)
    invalid=F.max_pool2d((~support).float()[None,None],3,1,1)[0,0]>0
    valid=(~invalid).flatten()&torch.isfinite(normal).all(-1)&(normal.norm(dim=-1)>.5)
    valid=valid.reshape(h,w);valid[0]=False;valid[-1]=False;valid[:,0]=False;valid[:,-1]=False
    valid=valid.flatten().contiguous()
    clean=F.normalize(torch.nan_to_num(normal),dim=-1,eps=1e-8)
    target=pack_symmetric(clean[:,:,None]*clean[:,None,:]);target[~valid]=0
    omega=torch.where(valid,alpha.clamp(0,1),torch.zeros_like(alpha))
    return valid,target,omega


def check_target(normal,depth,alpha,threshold):
    expected=reference(normal,depth,alpha,threshold);actual=targets(normal,depth,alpha,threshold)
    assert torch.equal(actual[0],expected[0]), 'Validity mask changed'
    assert torch.equal(actual[2],expected[2]), 'Pixel weights changed'
    torch.testing.assert_close(actual[1],expected[1],atol=3e-7,rtol=3e-6,equal_nan=True)
    return float((actual[1]-expected[1]).abs().max()) if normal.numel() else 0.


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(8);started=time.perf_counter()
    rng=torch.random.get_rng_state();crng=torch.cuda.get_rng_state()
    preflight();assert torch.equal(rng,torch.random.get_rng_state());assert torch.equal(crng,torch.cuda.get_rng_state())
    gen=torch.Generator(device='cuda').manual_seed(1932);errors=[]
    for h,w in ((1,1),(2,5),(5,2),(17,19),(32,32),(37,65)):
        normal=torch.randn(h*w,3,device='cuda',generator=gen)
        depth=torch.rand(h,w,device='cuda',generator=gen)+.1
        alpha=torch.rand(h*w,device='cuda',generator=gen)*1.5
        for threshold in (0.,.5,1.): errors.append(check_target(normal,depth,alpha,threshold))
        alpha.fill_(1);depth.fill_(2)
        errors.append(check_target(normal,depth,alpha,.5))
        if h*w>25:
            for bad in (0.,float('nan'),float('inf'),-float('inf')):
                alpha[h*w//2]=bad;errors.append(check_target(normal,depth,alpha,.5));alpha.fill_(1)
                depth[h//2,w//2]=bad;errors.append(check_target(normal,depth,alpha,.5));depth.fill_(2)
                normal[h*w//2]=bad;errors.append(check_target(normal,depth,alpha,.5))
        depth.fill_(0);errors.append(check_target(normal,depth,alpha,.5))
    # Unit-normal threshold ties and neighboring float32 values.
    normal=torch.zeros(49,3,device='cuda');normal[:,0]=.5
    depth=torch.ones(7,7,device='cuda');alpha=torch.ones(49,device='cuda')
    for towards in (0.,1.):
        for _ in range(4):
            errors.append(check_target(normal,depth,alpha,.5))
            normal[:,0]=torch.nextafter(normal[:,0],normal[:,0].new_full((49,),towards))
    view,dense,_,_=synthetic_view();args=[getattr(view,key) for key in view.keys]
    field=unpack_symmetric(torch.randn(dense.shape[1],6,device='cuda',generator=gen))
    n=field.shape[0];x=pack_symmetric(field).contiguous()
    records=[]
    for warp,adaptive in ((False,False),(True,False),(True,True)):
        g0=torch.zeros_like(x);g1=torch.zeros_like(x)
        tiles=((view.w+15)//16)*((view.h+15)//16)
        e0=x.new_empty(tiles);e1=x.new_empty(tiles);mass=x.new_zeros((n,1))
        expected_mass=view.apply(view.omega[:,None].contiguous(),True)
        fused_extension().quadratic(*args,x,g0,e0,view.w,view.h,True,True,warp,adaptive)
        mass_extension().quadratic(*args,x,g1,e1,mass,view.w,view.h,True,True,warp,adaptive)
        torch.testing.assert_close(g1,g0,atol=5e-6,rtol=3e-5)
        torch.testing.assert_close(e1,e0,atol=0,rtol=0)
        torch.testing.assert_close(mass,expected_mass,atol=5e-6,rtol=3e-5)
        records.append(dict(warp=warp,adaptive=adaptive,mass_relative_l2=float((mass-expected_mass).norm()/expected_mass.norm())))
    # Borrowed stream buffers retain storage even when the rasterization result
    # goes out of scope. Long-lived clones never alias caller mutations.
    buffers=[getattr(view,key).clone() for key in view.keys[:5]]
    values=[getattr(view,key).clone() for key in view.keys[5:]]
    borrowed=ReplayView(buffers,*values,n,view.w,view.h,'borrowed',borrow=True)
    frozen=ReplayView(buffers,*values,n,view.w,view.h,'frozen')
    expected=frozen.target.clone();values[2].add_(1)
    assert torch.equal(frozen.target,expected)
    assert torch.equal(borrowed.target,expected+1)
    del buffers,values;gc.collect();assert torch.equal(borrowed.target,expected+1)
    diagnostics=[{'valid_pixels':view.valid.sum()},{'valid_pixels':view.valid.sum()},{'valid_pixels':4}]
    count=finalize_diagnostics(diagnostics);assert count==int(view.valid.sum())*2+4
    assert all(isinstance(d['valid_pixels'],int) for d in diagnostics)
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        errors.append(check_target(normal,depth,alpha,.5))
        mass=x.new_zeros((n,1));g1.zero_()
        mass_extension().quadratic(*args,x,g1,e1,mass,view.w,view.h,True,True,True,False)
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(mass,expected_mass,atol=5e-6,rtol=3e-5)
    # Existing streaming, temporal guard, prefetch, and ownership regressions.
    import test_pnf_runtime_acceleration
    runtime=test_pnf_runtime_acceleration.run();assert runtime['passed']
    names=('pnf_observation_acceleration.py','pnf_observation_ops.cu','pnf_refresh_fused.cu',
           'pnf_runtime_acceleration.py','pnf_rendering.py','pnfsurf_evidence.py','pnf_acceleration.py','train.py')
    result=dict(passed=True,target_cases=len(errors),max_target_abs=max(errors),mass_tests=records,
        masks_and_weights_exact=True,nondefault_stream=True,borrowed_lifetime=True,
        frozen_clone_independence=True,batched_counts_exact=True,preflight_rng_preserved=True,
        runtime_regression=runtime,seconds=time.perf_counter()-started,
        source_sha256={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in names})
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
