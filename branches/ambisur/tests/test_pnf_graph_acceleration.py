#!/usr/bin/env python3
"""Full-view fused graph tests, including discrete threshold/empty/NaN cases."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pnf_graph_acceleration import edge_view_evidence, preflight, supported


def reference(src, dst, vis, depth, rt=.2, jt=.35, at=.05, mv=2, jf=.5):
    same = vis[:, src] & vis[:, dst]
    shared = same.sum(0).float()
    if depth is None:
        return shared, torch.ones_like(shared), torch.zeros_like(shared, dtype=torch.bool)
    zi, zj = depth[:, src], depth[:, dst]
    absolute = (zi - zj).abs()
    relative = absolute / torch.minimum(zi.abs(), zj.abs()).clamp_min(1.e-3)
    absolute.masked_fill_(~same, 0.)
    relative.masked_fill_(~same, 0.)
    mean = relative.sum(0) / shared.clamp_min(1.)
    soft = torch.exp(-mean / max(rt, 1.e-6))
    jumps = ((relative >= jt) & (absolute >= at) & same).sum(0)
    rejected = ((jumps >= mv) & (jumps.float() / shared.clamp_min(1.) >= jf))
    return shared, soft, rejected


def compare(src, dst, vis, depth, params=(.2, .35, .05, 2, .5)):
    expected = reference(src, dst, vis, depth, *params)
    actual = edge_view_evidence(src, dst, vis, depth, *params)
    assert torch.equal(expected[0], actual[0]), 'shared counts changed'
    assert torch.equal(expected[2], actual[2]), 'discrete depth gate changed'
    torch.testing.assert_close(actual[1], expected[1], rtol=3.e-6, atol=1.e-7, equal_nan=True)
    finite = torch.isfinite(expected[1]) & torch.isfinite(actual[1])
    return float((actual[1][finite] - expected[1][finite]).abs().max()) if finite.any() else 0.


def main():
    p = argparse.ArgumentParser(); p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); torch.set_num_threads(8)
    started = time.perf_counter()
    rng_before = torch.random.get_rng_state()
    gpu_rng_before = torch.cuda.get_rng_state()
    report = dict(passed=False, preflight=preflight(), cases=[])
    assert torch.equal(torch.random.get_rng_state(), rng_before)
    assert torch.equal(torch.cuda.get_rng_state(), gpu_rng_before)
    generator = torch.Generator(device='cuda').manual_seed(184)
    for count in (0, 1, 7, 8, 9, 87, 347):
        n = 143; e = 311
        src = torch.randint(n, (e,), generator=generator, device='cuda')
        dst = torch.randint(n, (e,), generator=generator, device='cuda')
        vis = torch.rand(count, n, generator=generator, device='cuda') > .25
        depth = torch.randn(count, n, generator=generator, device='cuda') * 2.
        error = compare(src, dst, vis, depth)
        compare(src, dst, vis, None)
        compare(src[:0], dst[:0], vis, depth)
        vis.fill_(False); compare(src, dst, vis, depth)
        report['cases'].append(dict(views=count, max_soft_weight_error=error))
    # Test exact equality and adjacent floats at both discrete thresholds.
    values = torch.tensor([0., .001, 1., 1.35, 1.05, -1., float('nan'),
                           float('inf'), -float('inf')], device='cuda')
    values = torch.cat((values, torch.nextafter(values[:6], values[:6].new_full((6,), float('inf'))),
                        torch.nextafter(values[:6], values[:6].new_full((6,), -float('inf')))))
    src = torch.arange(values.numel(), device='cuda').repeat_interleave(values.numel())
    dst = torch.arange(values.numel(), device='cuda').repeat(values.numel())
    depth = values[None].repeat(9, 1)
    vis = torch.ones_like(depth, dtype=torch.bool)
    for params in ((.2, .35, .05, 2, .5), (.2, 0., 0., 0, 0.), (0., 1., 1., 9, 1.)):
        compare(src, dst, vis, depth, params)
    with torch.cuda.stream(torch.cuda.Stream()):
        depth_stream = depth.clone(); vis_stream = vis.clone()
        compare(src, dst, vis_stream, depth_stream)
    torch.cuda.synchronize()
    assert not supported(torch.zeros(1, 3), None, None)
    # Exercise the complete canonical graph path, fallback variants, and order.
    from arguments import OptimizationParams
    from projective_field import ProjectiveSurfaceField
    parser = argparse.ArgumentParser(); params = OptimizationParams(parser)
    options = params.extract(parser.parse_args([]))
    method = json.loads((ROOT.parent / 'method.json').read_text())
    for key, value in method['effective_training_options'].items(): setattr(options, key, value)
    xyz = torch.randn(512, 3, generator=generator, device='cuda')
    axes = torch.nn.functional.normalize(torch.randn(512, 3, generator=generator, device='cuda'), dim=-1)
    opacity = torch.rand(512, generator=generator, device='cuda')
    depth = torch.rand(87, 512, generator=generator, device='cuda') + 2.
    vis = torch.rand(87, 512, generator=generator, device='cuda') > .3
    for fallback, empty, use_depth in ((False, False, True), (True, True, True), (False, False, False)):
        solver = ProjectiveSurfaceField(options); solver.allow_graph_fallback = fallback
        v = torch.zeros_like(vis) if empty else vis
        z = depth if use_depth else None
        os.environ['PNFSURF_RUN_GRAPH_FUSED'] = '0'
        left = solver._undirected_visibility_graph_gpu(xyz, axes, opacity, v, z)
        os.environ['PNFSURF_RUN_GRAPH_FUSED'] = '1'
        right = solver._undirected_visibility_graph_gpu(xyz, axes, opacity, v, z)
        for index, (l, r) in enumerate(zip(left, right)):
            if index == 2: torch.testing.assert_close(r, l, rtol=3.e-6, atol=1.e-7)
            else: assert torch.equal(l, r), (index, fallback, empty, use_depth)
    report.update(source_sha256={name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                  for name in ('pnf_graph_acceleration.py', 'pnf_graph_acceleration.cu', 'projective_field.py')},
                  passed=True, discrete_gates_exact=True, full_graph_edges_exact=True,
                  preserved_rng=True, seconds=time.perf_counter()-started)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__': main()
