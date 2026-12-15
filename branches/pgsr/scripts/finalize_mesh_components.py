#!/usr/bin/env python3
"""Postprocess an evaluator-aligned PNFSurf mesh and write a separate final report."""
import argparse
import copy
import json
from pathlib import Path
import subprocess
import tempfile
import sys

import evaluate_surface_lowmem as evaluation

sys.path.append(str(Path(__file__).resolve().parents[3]))
from indoor_backend.suite.repaired_metrics import indoor_component_limit

def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False))
    temp.replace(path)

def postprocess(source, output):
    """Compile the checked-in low-memory backend; publish only verified output."""
    source = source.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    assert source != output.resolve(), 'Never overwrite aligned input'
    limit = indoor_component_limit()
    backend = Path(__file__).with_name('mesh_components_lowmem.cpp')
    with tempfile.TemporaryDirectory(prefix='components_stage_', dir=output.parent) as tmp:
        tmp = Path(tmp)
        binary = tmp / 'mesh_components'
        subprocess.run(['g++', '-O3', '-std=c++17', str(backend), '-o', str(binary)], check=True)
        candidate = tmp / 'post.ply'
        subprocess.run([str(binary), str(source), str(candidate), str(tmp / 'edges'), str(limit)], check=True)
        info = json.loads(Path(str(candidate) + '.json').read_text())
        assert info['status'] == 'verified'
        assert info['retained_components'] == min(limit, info['input_components'])
        candidate.replace(output)
    return info

def finalize(mesh, gt, base_report, report, output):
    mesh, gt = mesh.resolve(), gt.resolve()
    base = json.loads(base_report.read_text())
    assert base['surface'].get('mesh_replaced_in_place'), 'Input report must confirm alignment'
    fingerprint = dict(policy=f'largest_{indoor_component_limit()}_edge_connected_components_v1', evaluated_mesh='postprocessed', source=str(mesh), source_sha256=evaluation.sha(mesh),
                       mesh_sample=evaluation.N, eval_seed=0, fscore_thresh_m=0.05,
                       gt=str(gt), gt_sha256=evaluation.sha(gt),
                       base_report_sha256=evaluation.sha(base_report),
                       backend_sha256=evaluation.sha(Path(__file__).with_name('mesh_components_lowmem.cpp')),
                       metric_code_sha256=evaluation.sha(Path(evaluation.__file__)))
    if report.exists() and output.exists():
        previous = json.loads(report.read_text())
        if (previous.get('postprocess', {}).get('inputs') == fingerprint and
                previous['postprocess']['output_sha256'] == evaluation.sha(output)):
            print(f'[mesh components] reuse verified result: {report}', flush=True)
            return previous
    info = postprocess(mesh, output)
    assert evaluation.sha(mesh) == fingerprint['source_sha256'], 'Input changed during processing'
    evaluation.OUT = output.parent
    random = evaluation.draws()
    gt_samples = evaluation.sample(gt, [random[1], random[3]])
    after = evaluation.metrics(evaluation.sample(output, [random[0], random[2]]), gt_samples)
    result = copy.deepcopy(base)
    result['surface'] = dict(after, recon_mesh=str(output.resolve()), corrected_mesh=str(output.resolve()),
                             source_mesh=str(mesh), gt_mesh=str(gt), mesh_sample=evaluation.N,
                             fscore_thresh_m=0.05, eval_seed=0, mesh_replaced_in_place=False,
                             coordinate_frame='already_aligned_GT_evaluation_frame')
    result['postprocess'] = dict(inputs=fingerprint, **info, output_sha256=evaluation.sha(output))
    atomic_json(report, result)
    print(f'[mesh components] completed: {report}', flush=True)
    return result

