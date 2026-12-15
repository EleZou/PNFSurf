#!/usr/bin/env python3
"""Use the bundled metric implementation with an explicit culling camera split."""
import json
import os
from pathlib import Path
import runpy
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
import evaluation_backend.cull_mesh as culling
original_reader = culling.readColmapSceneInfo
scope = os.environ.get('PNFSURF_RUN_INDOOR_CULL_VIEWS', 'train')
if scope not in ('train', 'reference'):
    raise ValueError('Unknown camera culling protocol')
split = json.loads(Path(os.environ['PNFSURF_RUN_INDOOR_SPLIT']).read_text())


def explicit_train_reader(path, eval=False):
    info = original_reader(path, False)
    selected = set(split['train'])
    def name(camera):
        value = camera.image_name
        return value[0] if isinstance(value, tuple) else Path(value).stem
    cameras = [camera for camera in info.train_cameras if name(camera) in selected]
    if {name(camera) for camera in cameras} != selected:
        raise RuntimeError('Surface culling cameras do not match the exact training split')
    return info._replace(train_cameras=cameras, test_cameras=[])


if scope == 'train':
    culling.readColmapSceneInfo = explicit_train_reader
print('Surface camera culling scope:', scope, flush=True)
sys.argv[0] = str(PROJECT / 'evaluate_quality.py')
runpy.run_path(str(PROJECT / 'evaluate_quality.py'), run_name='__main__')
