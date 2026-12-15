"""Read-only validation and owned staging for prepared COLMAP/prior datasets."""
import importlib.util
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import os
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def load_colmap():
    # Avoid importing scene/__init__.py and CUDA extensions during CPU preflight.
    spec = importlib.util.spec_from_file_location('pnfsurf_colmap_reader', ROOT / 'scene/colmap_loader.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_config(path):
    path = Path(path).resolve()
    data = json.loads(path.read_text())
    if set(data) - {'schema', 'output_root', 'scenes'} or data.get('schema') != 1:
        raise ValueError('Expected schema=1 and only output_root/scenes keys')
    if not isinstance(data.get('scenes'), list) or not data['scenes']:
        raise ValueError('At least one scene is required')
    def resolved(value):
        p = Path(value).expanduser()
        return (path.parent / p).resolve() if not p.is_absolute() else p.resolve()
    output = resolved(data['output_root'])
    if output == ROOT or output in ROOT.parents:
        raise ValueError('Output must not be the source package or one of its parents')
    allowed = {'dataset', 'name', 'source', 'seed_ply', 'prior_depth_scale', 'gt_mesh', 'alignment'}
    scenes, seen = [], set()
    for row in data['scenes']:
        if set(row) != allowed:
            raise ValueError('Scene fields must be exactly: ' + ', '.join(sorted(allowed)))
        if row['dataset'] not in ('replica', 'scannetpp', 'mushroom'):
            raise ValueError('Unsupported dataset name')
        if not re.fullmatch(r'[A-Za-z0-9_-]+', row['name']):
            raise ValueError('Scene name must be a simple filename')
        key = row['dataset'] + '/' + row['name']
        if key in seen:
            raise ValueError('Duplicate scene: ' + key)
        seen.add(key)
        if row['prior_depth_scale'] == 'auto':
            initialization = resolved(row['source']) / 'initialization.json'
            if initialization.exists():
                scale = float(json.loads(initialization.read_text())['prior_depth_scale'])
            else:
                # Plan parsing is allowed before initialization; data validation
                # below requires the actual calibration metadata.
                scale = None
        else:
            scale = float(row['prior_depth_scale'])
        if scale is not None and (not math.isfinite(scale) or scale <= 0):
            raise ValueError('prior_depth_scale must be a known positive calibration scale')
        entry = dict(row, key=key)
        for field in ('source', 'seed_ply', 'gt_mesh', 'alignment'):
            entry[field] = resolved(row[field])
        source = entry['source']
        if source == output or source in output.parents or output in source.parents:
            raise ValueError('Input data and output directory must be disjoint')
        for field in ('seed_ply','gt_mesh','alignment'):
            if entry[field] == output or output in entry[field].parents:
                raise ValueError('Input assets must not be inside the output directory: '+field)
        entry['prior_depth_scale'] = scale
        if row['prior_depth_scale'] == 'auto':
            entry['automatic_initialization_scale'] = True
        scenes.append(entry)
    return output, scenes


def sparse_directory(source):
    for sparse in (source / 'sparse', source / 'sparse/0'):
        if (sparse / 'cameras.bin').is_file() or (sparse / 'cameras.txt').is_file():
            return sparse
    raise FileNotFoundError('Expected sparse/{cameras,images,points3D}.{bin,txt} or sparse/0/')


def validate_scene(scene):
    import numpy as np
    from PIL import Image
    from plyfile import PlyData
    source = scene['source']
    if scene.get('automatic_initialization_scale'):
        path = source / 'initialization.json'
        if not path.is_file() or scene['prior_depth_scale'] is None:
            raise ValueError('Run initialize.sh first: missing calibrated initialization.json')
    sparse = sparse_directory(source)
    colmap = load_colmap()
    if (sparse / 'cameras.bin').is_file() and (sparse / 'images.bin').is_file():
        cameras = colmap.read_intrinsics_binary(str(sparse / 'cameras.bin'))
        images = colmap.read_extrinsics_binary(str(sparse / 'images.bin'))
    else:
        cameras = colmap.read_intrinsics_text(str(sparse / 'cameras.txt'))
        images = colmap.read_extrinsics_text(str(sparse / 'images.txt'))
    if not cameras or len(images) < 4:
        raise ValueError('A scene requires cameras and at least four registered images')
    names, stems = [], []
    for cam in cameras.values():
        if cam.model not in ('PINHOLE', 'SIMPLE_PINHOLE', 'SIMPLE_RADIAL'):
            raise ValueError('Undistort unsupported camera model first: ' + cam.model)
        if min(cam.width, cam.height) < 4 or not np.isfinite(cam.params).all() or cam.params[0] <= 0:
            raise ValueError('Invalid camera intrinsics')
        if cam.model == 'SIMPLE_RADIAL' and abs(cam.params[-1]) > 1e-3:
            raise ValueError('Non-negligible radial distortion: undistort before training')
    for image in images.values():
        if image.camera_id not in cameras or not np.isfinite(image.qvec).all() or not np.isfinite(image.tvec).all():
            raise ValueError('Invalid camera pose')
        if abs(np.linalg.norm(image.qvec) - 1) > 1e-3:
            raise ValueError('Camera quaternion must be normalized')
        name = Path(image.name).name
        if name != image.name or len(name.split('.')) != 2:
            raise ValueError('Use flat image filenames with one extension; COLMAP and priors must match')
        with Image.open(source / 'images' / name) as im:
            if min(im.size) < 4:
                raise ValueError('Image dimensions too small: ' + name)
            if im.mode not in ('RGB','RGBA'):
                raise ValueError('Convert images to RGB or RGBA before training: '+name)
            im.verify()
        names.append(name)
        stems.append(Path(name).stem)
    if len(set(stems)) != len(stems):
        raise ValueError('Image stems must be unique')
    ordered = sorted(stems)
    split_path = source / 'split.json'
    if split_path.is_file():
        split = json.loads(split_path.read_text())
        train, test = split['train'], split['test']
        if not all(isinstance(x, str) for x in train + test):
            raise ValueError('split.json must list extension-free image names')
        if set(train) & set(test) or set(train + test) != set(ordered) or len(train + test) != len(ordered):
            raise ValueError('Split must be disjoint, unique and cover every COLMAP image')
    else:
        test = ordered[::8]
        train = [s for i, s in enumerate(ordered) if i % 8]
    if len(train) < 3 or not test:
        raise ValueError('Need at least three training views and one test view')
    required_prior_names = [name for name in names if Path(name).stem in train]
    for name in required_prior_names:
        # All priors are checked before training, but only train priors are used for optimization.
        d = np.load(source / 'estimated_depths' / (name + '.npy'), mmap_mode='r', allow_pickle=False).squeeze()
        c = np.load(source / 'estimated_confs' / (name + '.npy'), mmap_mode='r', allow_pickle=False).squeeze()
        if d.ndim != 2 or c.shape != d.shape or min(d.shape) < 4:
            raise ValueError('Mismatched depth/confidence shape: ' + name)
        if not np.isfinite(d).all() or not np.isfinite(c).all() or not (d > 0).any() or (c < 0).any():
            raise ValueError('Nonfinite/invalid prior: ' + name)
    seed = PlyData.read(str(scene['seed_ply']), mmap='r')['vertex'].data
    if not len(seed) or not all(k in seed.dtype.names for k in ('x', 'y', 'z', 'red', 'green', 'blue')):
        raise ValueError('Seed must be a colored PLY with xyz and RGB vertices')
    if not all(np.isfinite(seed[k]).all() for k in ('x', 'y', 'z')):
        raise ValueError('Nonfinite seed positions')
    if not all(np.isfinite(seed[k]).all() and (seed[k]>=0).all() and (seed[k]<=255).all()
               for k in ('red','green','blue')):
        raise ValueError('Seed RGB channels must be finite and in [0,255]')
    if (sparse / 'points3D.bin').is_file():
        xyz, _, _ = colmap.read_points3D_binary(str(sparse / 'points3D.bin'))
    else:
        xyz, _, _ = colmap.read_points3D_text(str(sparse / 'points3D.txt'))
    if not len(xyz) or len(seed) < len(xyz):
        raise ValueError('Merged seed must contain the filtered COLMAP prefix')
    prefix = np.stack([seed[k][:len(xyz)] for k in ('x','y','z')], axis=1)
    if not np.allclose(prefix, xyz, atol=1e-5, rtol=1e-5):
        raise ValueError('Merged seed COLMAP prefix/order mismatch; do not fabricate prior-support labels')
    with np.load(scene['alignment'], allow_pickle=False) as alignment:
        for key in ('align_transform', 'icp_transform'):
            matrix = alignment[key]
            if matrix.shape != (4,4) or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix[:3,:3])) < 1e-8:
                raise ValueError('Invalid alignment transform: ' + key)
        scale = float(np.asarray(alignment['align_scale']).squeeze())
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError('Invalid alignment scale')
    if not scene['gt_mesh'].is_file() or scene['gt_mesh'].stat().st_size < 100:
        raise ValueError('Missing/empty evaluation GT mesh')
    inputs = [scene['seed_ply'], scene['gt_mesh'], scene['alignment']]
    inputs.extend(p for p in sparse.iterdir() if p.suffix in ('.bin','.txt') and p.is_file())
    if split_path.is_file():
        inputs.append(split_path)
    for name in sorted(names):
        inputs.append(source/'images'/name)
        for folder in ('estimated_depths', 'estimated_confs'):
            path = source/folder/(name+'.npy')
            if path.is_file():
                inputs.append(path)
    if (source/'initialization.json').is_file():
        inputs.append(source/'initialization.json')
    fingerprints = {}
    for path in sorted(set(inputs)):
        digest = hashlib.sha256()
        before = path.stat()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024*1024), b''):
                digest.update(block)
        after = path.stat()
        if (before.st_size,before.st_mtime_ns) != (after.st_size,after.st_mtime_ns):
            raise ValueError('Input changed during preflight: ' + str(path))
        fingerprints[str(path)] = digest.hexdigest()
    return dict(scene=scene['key'], train_views=sorted(train), test_views=sorted(test),
                seed_points=len(seed), sparse=str(sparse), file_and_shape_validation=True,
                input_files_sha256=fingerprints,
                calibration_scale_is_user_supplied=not scene.get('automatic_initialization_scale', False),
                heldout_prior_provenance_not_inferred=not (source/'initialization.json').is_file())


def stage_scene(scene, checked, target):
    """Write only into the pipeline-owned staging directory, never the source."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    source, sparse = scene['source'], Path(checked['sparse'])
    links = {name:source/name for name in ('images','estimated_depths','estimated_confs')}
    links['seed.ply'] = scene['seed_ply']
    for path in sparse.iterdir():
        if path.is_file() and path.name != 'points3D.ply':
            links['sparse/'+path.name] = path.resolve()
    split = dict(train=checked['train_views'], test=checked['test_views'])
    marker = dict(links={k:str(v) for k,v in links.items()}, split=split)
    if target.exists():
        if not (target/'staging.json').is_file() or json.loads((target/'staging.json').read_text()) != marker:
            raise ValueError('Existing staging is incomplete or inconsistent; do not overwrite it')
        for name, path in links.items():
            if not (target/name).is_symlink() or (target/name).resolve() != path.resolve():
                raise ValueError('Staged input link changed: '+name)
        if json.loads((target/'split.json').read_text()) != split:
            raise ValueError('Staged split changed')
        return target
    with tempfile.TemporaryDirectory(prefix='.'+target.name+'_',dir=str(target.parent)) as tmp:
        staging = Path(tmp)
        (staging/'sparse').mkdir()
        for name,path in links.items():
            (staging/name).symlink_to(path, target_is_directory=path.is_dir())
        (staging/'split.json').write_text(json.dumps(split,indent=2))
        (staging/'staging.json').write_text(json.dumps(marker,indent=2))
        os.rename(staging,target)
    return target
