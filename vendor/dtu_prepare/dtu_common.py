"""Shared IO and explicit environment for the full-view DTU experiment."""
import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np

ROOT = Path(os.environ['PNFSURF_PREP_WORK'])
SOURCE = Path(os.environ['PNFSURF_BRANCH_SOURCE'])
RAW = Path(os.environ['PNFSURF_DTU_DATA'])
EVALUATION = Path(os.environ['PNFSURF_DTU_EVAL'])
SCANS = [24, 37, 40, 55, 63, 65, 69, 83, 97, 105, 106, 110, 114, 118, 122]
sys.path.insert(0, str(SOURCE))
spec = importlib.util.spec_from_file_location('dtu_colmap_reader', SOURCE / 'scene/colmap_loader.py')
colmap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(colmap)


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, path)


def load(path):
    return json.loads(Path(path).read_text())


def environment():
    return dict(os.environ)


def command(argv, log, env):
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('a') as out:
        out.write(json.dumps({'argv': list(map(str, argv))}) + '\n')
        out.flush()
        subprocess.run(list(map(str, argv)), env=env, cwd=SOURCE, stdout=out,
                       stderr=subprocess.STDOUT, check=True)


def sparse_model(scene):
    for path in (Path(scene) / 'sparse/0', Path(scene) / 'sparse'):
        if (path / 'cameras.bin').is_file():
            return (colmap.read_intrinsics_binary(path / 'cameras.bin'),
                    colmap.read_extrinsics_binary(path / 'images.bin'))
        if (path / 'cameras.txt').is_file():
            return (colmap.read_intrinsics_text(path / 'cameras.txt'),
                    colmap.read_extrinsics_text(path / 'images.txt'))
    raise FileNotFoundError('Expected the specified 2DGS DTU COLMAP model under ' + str(scene))


def camera_intrinsics(camera):
    values = np.asarray(camera.params, dtype=np.float64)
    if camera.model == 'PINHOLE':
        fx, fy, cx, cy = values
    elif camera.model == 'SIMPLE_PINHOLE':
        fx, cx, cy = values
        fy = fx
    else:
        raise ValueError('The specified 2DGS data must be undistorted: ' + camera.model)
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)


def write_cameras(path, cameras):
    with Path(path).open('wb') as out:
        out.write(struct.pack('<Q', len(cameras)))
        for key in sorted(cameras):
            camera = cameras[key]
            model = colmap.CAMERA_MODEL_NAMES[camera.model]
            out.write(struct.pack('<iiQQ', key, model.model_id, camera.width, camera.height))
            out.write(struct.pack('<' + 'd' * len(camera.params), *camera.params))


def write_images(path, images):
    with Path(path).open('wb') as out:
        out.write(struct.pack('<Q', len(images)))
        for key in sorted(images):
            image = images[key]
            out.write(struct.pack('<i7di', key, *image.qvec, *image.tvec, image.camera_id))
            out.write(image.name.encode('utf8') + b'\0')
            out.write(struct.pack('<Q', len(image.point3D_ids)))
            for xy, point in zip(image.xys, image.point3D_ids):
                out.write(struct.pack('<ddq', *xy, int(point)))


def read_points(path):
    records = []
    with Path(path).open('rb') as source:
        count = struct.unpack('<Q', source.read(8))[0]
        for _ in range(count):
            values = struct.unpack('<Q3d3Bd', source.read(43))
            length = struct.unpack('<Q', source.read(8))[0]
            track = np.frombuffer(source.read(8 * length), dtype='<i4').reshape(-1, 2).copy()
            records.append(dict(id=values[0], xyz=values[1:4], rgb=values[4:7],
                                error=values[7], track=track))
    return records


def write_ply(path, xyz, rgb):
    from plyfile import PlyData, PlyElement
    dtype = [(key, 'f4') for key in ('x', 'y', 'z', 'nx', 'ny', 'nz')]
    dtype += [(key, 'u1') for key in ('red', 'green', 'blue')]
    vertices = np.zeros(len(xyz), dtype=dtype)
    for index, key in enumerate(('x', 'y', 'z')):
        vertices[key] = xyz[:, index]
    for index, key in enumerate(('red', 'green', 'blue')):
        vertices[key] = rgb[:, index]
    temporary = Path(path).with_name(Path(path).name + '.partial')
    PlyData([PlyElement.describe(vertices, 'vertex')], text=False).write(temporary)
    temporary.replace(path)
