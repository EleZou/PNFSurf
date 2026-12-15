"""COLMAP IO for initialization, independent of training CUDA extensions."""
import hashlib
import importlib.util
import json
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('initialization_colmap', ROOT / 'scene/colmap_loader.py')
colmap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(colmap)


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.partial')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def sha(path):
    digest = hashlib.sha256()
    before = path.stat()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(block)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('Input changed during hashing: ' + path.name)
    return digest.hexdigest()


def sparse_directory(scene):
    for folder in [scene / 'sparse', scene / 'sparse/0']:
        for ext in ['bin', 'txt']:
            if all((folder / (name + '.' + ext)).is_file() for name in ['cameras', 'images', 'points3D']):
                return folder, ext
    raise FileNotFoundError('Expected complete COLMAP cameras/images/points3D in sparse/ or sparse/0/')


def read_model(scene):
    folder, ext = sparse_directory(scene)
    if ext == 'bin':
        cameras = colmap.read_intrinsics_binary(str(folder / 'cameras.bin'))
        images = colmap.read_extrinsics_binary(str(folder / 'images.bin'))
        points = []
        with (folder / 'points3D.bin').open('rb') as stream:
            count = struct.unpack('<Q', stream.read(8))[0]
            for _ in range(count):
                row = struct.unpack('<Q3d3Bd', stream.read(43))
                length = struct.unpack('<Q', stream.read(8))[0]
                track = np.frombuffer(stream.read(length * 8), dtype='<i4').reshape(-1, 2).copy()
                points.append(dict(id=row[0], xyz=row[1:4], rgb=row[4:7], error=row[7], track=track))
    else:
        cameras = colmap.read_intrinsics_text(str(folder / 'cameras.txt'))
        images = colmap.read_extrinsics_text(str(folder / 'images.txt'))
        points = []
        for line in (folder / 'points3D.txt').read_text().splitlines():
            if not line.strip() or line.lstrip().startswith('#'):
                continue
            values = line.split()
            points.append(dict(id=int(values[0]), xyz=tuple(map(float, values[1:4])),
                rgb=tuple(map(int, values[4:7])), error=float(values[7]),
                track=np.asarray(list(map(int, values[8:])), dtype=np.int32).reshape(-1, 2)))
    return cameras, images, points


def intrinsics(camera):
    if camera.model == 'PINHOLE':
        fx, fy, cx, cy = camera.params
    elif camera.model in ('SIMPLE_PINHOLE', 'SIMPLE_RADIAL'):
        fx, cx, cy = camera.params[:3]
        fy = fx
    else:
        raise ValueError('Use undistorted PINHOLE/SIMPLE_PINHOLE input; run COLMAP image_undistorter first')
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)


def write_model(folder, cameras, images, points):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'cameras.bin').open('wb') as stream:
        stream.write(struct.pack('<Q', len(cameras)))
        for key, camera in cameras.items():
            stream.write(struct.pack('<iiQQ', key, colmap.CAMERA_MODEL_NAMES[camera.model].model_id, camera.width, camera.height))
            stream.write(np.asarray(camera.params, dtype='<f8').tobytes())
    with (folder / 'images.bin').open('wb') as stream:
        stream.write(struct.pack('<Q', len(images)))
        for key, image in images.items():
            stream.write(struct.pack('<i7di', key, *image.qvec, *image.tvec, image.camera_id))
            stream.write(image.name.encode('utf-8') + b'\0')
            stream.write(struct.pack('<Q', len(image.point3D_ids)))
            for xy, point in zip(image.xys, image.point3D_ids):
                stream.write(struct.pack('<ddq', *xy, int(point)))
    with (folder / 'points3D.bin').open('wb') as stream:
        stream.write(struct.pack('<Q', len(points)))
        for point in points:
            stream.write(struct.pack('<Q3d3BdQ', point['id'], *point['xyz'], *point['rgb'], point['error'], len(point['track'])))
            stream.write(np.asarray(point['track'], dtype='<i4').tobytes())


def write_ply(path, xyz, rgb):
    from plyfile import PlyData, PlyElement
    vertices = np.zeros(len(xyz), dtype=[(key, 'f4') for key in ['x', 'y', 'z', 'nx', 'ny', 'nz']]
                        + [(key, 'u1') for key in ['red', 'green', 'blue']])
    for i, key in enumerate(['x', 'y', 'z']):
        vertices[key] = xyz[:, i]
    for i, key in enumerate(['red', 'green', 'blue']):
        vertices[key] = rgb[:, i]
    temporary = path.with_name(path.name + '.partial')
    PlyData([PlyElement.describe(vertices, 'vertex')], text=False).write(str(temporary))
    temporary.replace(path)
