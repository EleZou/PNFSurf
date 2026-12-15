#!/usr/bin/env python3
"""Numerical/ownership tests for R6 exact-work-preserving runtime paths."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pnf_rendering import FrozenRenderingObjective, pack_symmetric, unpack_symmetric
from pnf_image_majorizer import DiagonalImageMajorizer
from pnf_runtime_acceleration import (gpu_budget_mb, streaming_majorizer, canonical_edges,
                                      replay_inputs, observation_normal)
from test_pnf_image_gpu import synthetic_view, exact_tests, approximate_tests
from test_pnf_image_temporal import check as temporal_check


def run():
    torch.set_num_threads(8)
    os.environ['PNFSURF_RUN_RUNTIME_FAST'] = '1'
    rows = [exact_tests(), approximate_tests('cpu'), approximate_tests('cuda'),
            temporal_check('cpu'), temporal_check('cuda')]
    view, b, _, _ = synthetic_view()
    n = b.shape[1]
    field = unpack_symmetric(torch.randn(n, 6, device='cuda'))
    views = [view, view, view]
    total = 3 * int((view.omega > 0).sum())
    norm = total / n
    obs = FrozenRenderingObjective(views, n, torch.device('cuda'), norm,
        {'evaluation_backend': 'fused_cuda_warp'})
    grad, energy = obs.gradient_energy(field)
    # The solver returns .detach(); this alias must reuse the same evaluation.
    with patch.object(obs, 'gradient_energy', side_effect=AssertionError('duplicate pass')):
        major = DiagonalImageMajorizer(obs, field.detach())
    torch.testing.assert_close(major.g0, grad, rtol=0, atol=0)
    # Mutated references and equal-valued copies must never hit the cache.
    obs.gradient_energy(field)
    assert obs.take_tangent_evaluation(field.clone()) is None
    obs.gradient_energy(field)
    field.add_(.001)
    assert obs.take_tangent_evaluation(field) is None
    grad, energy = obs.gradient_energy(field)
    diag = dict(valid_pixels=total//3, width=view.w, height=view.h)
    g = SimpleNamespace(get_xyz=torch.zeros(n, 3, device='cuda'))
    with patch('pnf_rendering.render_observation', return_value=(view, diag)), \
         patch('pnf_runtime_acceleration.observation_geometry', return_value=None):
        streamed = streaming_majorizer(g, [object()]*3, None, .5, field)
    torch.testing.assert_close(streamed.g0, grad, atol=3e-6, rtol=3e-5)
    torch.testing.assert_close(streamed.e0, energy, atol=3e-6, rtol=3e-6)
    torch.testing.assert_close(streamed.column_mass, obs.column_mass, atol=3e-6, rtol=3e-5)
    assert streamed.metadata['valid_pixels'] == total
    assert streamed.metadata['views'] == 3
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), \
         patch('pnf_rendering.render_observation', return_value=(view, diag)), \
         patch('pnf_runtime_acceleration.observation_geometry', return_value=None):
        other = streaming_majorizer(g, [object()]*3, None, .5, field)
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(other.g0, grad, atol=3e-6, rtol=3e-5)
    mass = torch.zeros((n, 1), device='cuda')
    for item in views:
        mass.add_(item.apply(item.omega[:, None].contiguous(), True))
    pre = FrozenRenderingObjective(views, n, torch.device('cuda'), norm,
        precomputed_mass=mass, valid_pixels=total)
    torch.testing.assert_close(pre.column_mass, obs.column_mass, atol=3e-6, rtol=3e-5)
    with patch('torch.cuda.mem_get_info', return_value=(30*2**30, 32*2**30)), \
         patch('torch.cuda.memory_reserved', return_value=2*2**30), \
         patch('torch.cuda.memory_allocated', return_value=1*2**30):
        assert gpu_budget_mb(6144, 'cuda') == 20480
    with patch('torch.cuda.mem_get_info', return_value=(3*2**30, 32*2**30)), \
         patch('torch.cuda.memory_reserved', return_value=2*2**30), \
         patch('torch.cuda.memory_allocated', return_value=1*2**30):
        assert gpu_budget_mb(6144, 'cuda') == 0
    with patch.dict(os.environ, PNFSURF_RUN_RUNTIME_FAST='0'):
        assert gpu_budget_mb(6144, 'cuda') == 6144
    rng = np.random.RandomState(402)
    neighbors = rng.randint(-2, 33, size=(n, 8), dtype=np.int64)
    xyz = torch.randn(n, 3, device='cuda'); axes = torch.randn_like(xyz)
    opacity = torch.rand(n, device='cuda')
    axes[3] = float('nan'); opacity[7] = float('inf')
    source, dest = canonical_edges(neighbors, xyz, axes, opacity)
    pairs = set()
    for i in range(n):
        for j in neighbors[i]:
            if 0 <= j < n and i not in (3, 7) and j not in (3, 7):
                pairs.add((min(i, j), max(i, j)))
    expected = torch.tensor(sorted(pairs), device='cuda')
    assert torch.equal(source, expected[:, 0]) and torch.equal(dest, expected[:, 1])
    assert canonical_edges(np.empty((n, 0), dtype=np.int64), xyz, axes, opacity)[0].numel() == 0
    cpu_view,_,_,_=synthetic_view();cpu_view.to_cpu()
    mixed=[view,cpu_view,view,cpu_view,cpu_view]
    mixed_obs=FrozenRenderingObjective(mixed,n,torch.device('cuda'),norm,
        {'evaluation_backend':'fused_cuda_warp'})
    with patch.dict(os.environ,PNFSURF_RUN_PREFETCH='0'):
        bg,be=mixed_obs.gradient_energy(field)
    with patch.dict(os.environ,PNFSURF_RUN_PREFETCH='1'):
        for _ in range(3):
            ag,ae=mixed_obs.gradient_energy(field)
            torch.testing.assert_close(ag,bg,atol=3e-6,rtol=3e-5)
            torch.testing.assert_close(ae,be,atol=3e-6,rtol=3e-6)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):sg,se=mixed_obs.gradient_energy(field)
        torch.cuda.current_stream().wait_stream(stream)
        torch.testing.assert_close(sg,bg,atol=3e-6,rtol=3e-5)
        torch.testing.assert_close(se,be,atol=3e-6,rtol=3e-6)
        iterator=replay_inputs(mixed,field.device);next(iterator);iterator.close()
    from gaussian_renderer import render_normal
    for height,width in ((21,19),(31,37)):
        for fx,fy in ((14.,17.),(18.3,19.7)):
            cam=SimpleNamespace(Fx=fx,Fy=fy,Cx=width*.5,Cy=height*.5)
            cam.get_calib_matrix_nerf=lambda scale=1.,c=cam: (torch.tensor([
                [c.Fx,0.,c.Cx],[0.,c.Fy,c.Cy],[0.,0.,1.]]),torch.eye(4,device='cuda'))
            depth=torch.rand(height,width,device='cuda')*3+.1
            actual=observation_normal(cam,depth)
            expected=render_normal(cam,depth).permute(1,2,0)
            torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    rows.append(dict(passed=True, streaming_gradient_relative_error=float((streamed.g0-grad).norm()/grad.norm()),
        streaming_energy_relative_error=float((streamed.e0-energy).abs()/energy.abs()),
        mutation_invalidates_cache=True, detached_alias_reuses_tangent=True,
        nondefault_stream=True, adaptive_budget_reserve=True, zero_spare_memory=True,
        graph_integer_order_exact=True,bounded_prefetch_mixed_residency=True,
        prefetch_nondefault_stream=True,prefetch_early_close=True,depth_projection_bit_exact=True))
    return dict(passed=True, checks=rows)


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(); p.add_argument('--output', type=Path, required=True)
    args = p.parse_args(); result = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
