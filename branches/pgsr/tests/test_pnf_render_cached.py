#!/usr/bin/env python3
"""Exact cache: dense/replay parity, budget fallback, streams, empty support."""
import argparse
import json
from pathlib import Path
import sys
import torch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from pnf_rendering import FrozenRenderingObjective,pack_symmetric,unpack_symmetric
from pnf_render_cached import build_caches
from test_pnf_image_gpu import synthetic_view


def tests():
    torch.set_num_threads(8)
    view,b,target,omega=synthetic_view();n=b.shape[1]
    obs=FrozenRenderingObjective([view],n,torch.device('cuda'),normalization=3.)
    field=unpack_symmetric(torch.randn(n,6,device='cuda'))
    ref,energy=obs.gradient_energy(field)
    dense=b.T@(omega[:,None]*(b@pack_symmetric(field.cpu())-target))/3
    torch.testing.assert_close(pack_symmetric(ref).cpu(),dense,atol=3e-6,rtol=3e-5)
    rows=[]
    for budget in (0,32):
        build_caches(obs,budget_mb=budget,reserve_mb=4096);obs.evaluation_backend='cached_cuda_warp'
        assert obs.metadata['cache_bytes']<=budget*2**20
        assert obs.metadata['cached_views']==int(budget>0)
        for collect in (False,True):
            g,e=obs.gradient_energy(field,collect)
            torch.testing.assert_close(g,ref,atol=3e-6,rtol=3e-5)
            if collect:torch.testing.assert_close(e,energy,atol=3e-6,rtol=3e-6)
            else:assert e is None
        torch.testing.assert_close(obs.energy(field),energy,atol=3e-6,rtol=3e-6)
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            build_caches(obs,budget_mb=budget);g,e=obs.gradient_energy(field)
        torch.cuda.current_stream().wait_stream(stream)
        torch.testing.assert_close(g,ref,atol=3e-6,rtol=3e-5)
        torch.testing.assert_close(e,energy,atol=3e-6,rtol=3e-6)
        rows.append(dict(budget_mb=budget,cached_views=obs.metadata['cached_views'],
            relative_gradient=float((g-ref).norm()/ref.norm()),cache_bytes=obs.metadata['cache_bytes']))
    # Independent new objective has new support; no previous cache is reused.
    view.valid.zero_();view.omega.zero_()
    empty=FrozenRenderingObjective([view],n,torch.device('cuda'))
    build_caches(empty,budget_mb=32);empty.evaluation_backend='cached_cuda_warp'
    g,e=empty.gradient_energy(field);assert float(g.abs().max())==0 and float(e)==0
    assert empty.metadata['cache_details'][0]['contributions']==0
    assert empty.warp_caches is not obs.warp_caches
    return dict(passed=True,checks=rows,empty_support=True,partial_tiles=True,
        nondefault_stream=True,budget_fallback=True,dense_reference=True,no_cross_objective_cache=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=tests();a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
