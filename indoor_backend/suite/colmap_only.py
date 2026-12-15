"""COLMAP-only preparation: no depth model, merged cloud or prior directory.

The binary SfM model is copied without changing points, poses or intrinsics.
RGB files are read from the original directory. Both backbones reuse this input.
"""
import json
from pathlib import Path
import shutil
import numpy as np

from scripts.initialization import choose_split
from scripts.initialization_io import read_model, save, sha, sparse_directory, write_ply


def prepare_colmap_only(source, output):
    source, output = Path(source).resolve(), Path(output).absolute()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError('COLMAP source and output must be separate directories')
    folder, extension = sparse_directory(source)
    if extension != 'bin':
        raise ValueError('Official Mip360 preparation expects the original binary COLMAP model')
    input_hashes = {name: sha(folder / (name + '.bin'))
                    for name in ('cameras', 'images', 'points3D')}
    identity = dict(seed_mode='colmap_only', source=str(source), input_hashes=input_hashes,
                    colmap_point_filter='none', append_DA3_points=False,
                    depth_prior_generation=False, split='sorted_image_name_every_8th')
    marker = output / '.initialization/complete.json'
    if marker.is_file():
        if json.loads((output / '.initialization/identity.json').read_text()) != identity:
            raise ValueError('COLMAP input changed; use a new preparation directory')
        for name, digest in json.loads(marker.read_text())['files_sha256'].items():
            if Path(name).is_absolute() or '..' in Path(name).parts or sha(output / name) != digest:
                raise ValueError('Completed COLMAP input changed: ' + name)
        return json.loads((output / 'initialization.json').read_text())
    if output.is_symlink() or (output.exists() and any(output.iterdir())):
        raise ValueError('Refusing to overwrite a nonempty preparation directory')
    cameras, images, points = read_model(source)
    if not points:
        raise ValueError('Original COLMAP point cloud is empty')
    if any(c.model not in ('PINHOLE', 'SIMPLE_PINHOLE') for c in cameras.values()):
        raise ValueError('Official undistorted cameras are required')
    xyz = np.asarray([p['xyz'] for p in points], dtype=np.float64)
    colors = np.asarray([p['rgb'] for p in points], dtype=np.uint8)
    if not np.isfinite(xyz).all():
        raise ValueError('Nonfinite original COLMAP points; do not silently remove them')
    split = choose_split(images, source, 'llff8')
    output.mkdir(parents=True, exist_ok=True)
    (output / 'sparse').mkdir()
    for name in input_hashes:
        shutil.copy2(folder / (name + '.bin'), output / 'sparse' / (name + '.bin'))
    (output / 'images').symlink_to(source / 'images', target_is_directory=True)
    save(output / 'split.json', split)
    write_ply(output / 'seed.ply', xyz, colors)
    metadata = dict(seed_mode='colmap_only', colmap_point_filter='none',
                    base_points=len(points), prior_points=0, seed_points=len(points),
                    seed_sha256=sha(output / 'seed.ply'), prior_depth_scale=1.0,
                    depth_priors_present=False, DA3_used=False,
                    original_colmap_sha256=input_hashes,
                    prior_support_COLMAP=0.0, coordinate_frame='unchanged_original_COLMAP')
    save(output / 'initialization.json', metadata)
    save(output / '.initialization/identity.json', identity)
    artifacts = [output / 'seed.ply', output / 'split.json', output / 'initialization.json']
    artifacts += [output / 'sparse' / (name + '.bin') for name in input_hashes]
    save(marker, dict(files_sha256={str(p.relative_to(output)): sha(p) for p in artifacts},
                      initialization='colmap_only', DA3_used=False))
    return metadata
