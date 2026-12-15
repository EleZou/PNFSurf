"""Prepare all-view COLMAP/DA3 initialization with ObsMask-only seed filtering from the required 2DGS DTU data."""
import argparse
import os
from pathlib import Path
import shutil
import sqlite3
import sys

import cv2
import numpy as np
from PIL import Image

from dtu_common import (RAW, ROOT, SCANS, camera_intrinsics, colmap, command, environment,
                        load, save, sparse_model, write_cameras, write_images)


def similarity(source, target):
    """Fit camera-center correspondences; no GT surface points are accessed."""
    x, y = np.asarray(source), np.asarray(target)
    xc, yc = x - x.mean(0), y - y.mean(0)
    u, singular, vt = np.linalg.svd(yc.T @ xc / len(x))
    sign = np.ones(3)
    sign[-1] = np.sign(np.linalg.det(u @ vt))
    rotation = (u * sign) @ vt
    scale = np.sum(singular * sign) / np.mean(np.sum(xc * xc, axis=1))
    result = np.eye(4)
    result[:3, :3] = scale * rotation
    result[:3, 3] = y.mean(0) - scale * rotation @ x.mean(0)
    fitted = x @ result[:3, :3].T + result[:3, 3]
    rms = float(np.sqrt(np.mean(np.sum((fitted - y) ** 2, axis=1))))
    if not np.isfinite(result).all() or scale <= 0:
        raise ValueError('Invalid calibration transform')
    return result, rms


def prepare(scan):
    raw = RAW / f'scan{scan}'
    stage = ROOT / 'data/prepared' / raw.name
    done = stage / 'prepared.complete.json'
    if done.exists():
        return load(done)
    stage.mkdir(parents=True, exist_ok=True)
    identity = dict(input_sha256=os.environ['PNFSURF_RAW_IDENTITY'], raw_scene=str(raw))
    identity_file = stage / 'input.identity.json'
    if identity_file.exists() and load(identity_file) != identity:
        raise RuntimeError('Prepared scene belongs to a different input package')
    save(identity_file, identity)
    logroot = ROOT / 'logs/prepare' / raw.name
    logroot.mkdir(parents=True, exist_ok=True)
    env = environment()
    executable = os.environ.get('PNFSURF_COLMAP', 'colmap')
    cameras, original = sparse_model(raw)
    images = sorted(original.values(), key=lambda v: v.name)
    if any(Path(v.name).name != v.name for v in images):
        raise ValueError('Expected flat 2DGS image filenames')
    train = images
    test = []
    split = dict(train=[Path(v.name).stem for v in train],
                 test=[Path(v.name).stem for v in test])
    if not set(split['train']).isdisjoint(split['test']):
        raise ValueError('Overlapping split')
    save(stage / 'split.json', split)
    adjusted = {}
    shifted = []
    (stage / 'images').mkdir(exist_ok=True)
    for image in images:
        camera = cameras[image.camera_id]
        intrinsics = camera_intrinsics(camera)
        source_image = raw / 'images' / image.name
        with Image.open(source_image) as handle:
            if handle.size != (camera.width, camera.height):
                raise ValueError('Image/COLMAP dimensions differ: ' + image.name)
        new = intrinsics.copy()
        new[0, 2], new[1, 2] = camera.width / 2, camera.height / 2
        adjusted[camera.id] = camera._replace(model='PINHOLE',
            params=np.array([new[0, 0], new[1, 1], new[0, 2], new[1, 2]]))
        target = stage / 'images' / image.name
        needs_shift = np.max(np.abs(new - intrinsics)) >= 1e-4
        if needs_shift:
            shifted.append(dict(image=image.name, principal_point_shift=(new[:2, 2] - intrinsics[:2, 2]).tolist()))
        if target.exists():
            continue
        if not needs_shift:
            target.symlink_to(source_image)
        else:
            # The unchanged PNFSurf camera uses centered principal points.
            # Rectify only the input image/calibration, preserving the full size.
            with Image.open(source_image) as handle:
                rgba = np.asarray(handle.convert('RGBA'))
            mapping = cv2.initUndistortRectifyMap(intrinsics, np.zeros(5), np.eye(3), new,
                        (camera.width, camera.height), cv2.CV_32FC1)
            rectified = cv2.remap(rgba, *mapping, cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT)
            Image.fromarray(rectified).save(target)
    (stage / 'train_images.txt').write_text('\n'.join(v.name for v in train) + '\n')
    input_model = stage / 'triangulation_input'
    input_model.mkdir(exist_ok=True)
    with (input_model / 'cameras.txt').open('w') as stream:
        for key, camera in sorted(adjusted.items()):
            stream.write('%d PINHOLE %d %d %s\n' %
                         (key, camera.width, camera.height, ' '.join(map(str, camera.params))))
    with (input_model / 'images.txt').open('w') as stream:
        for image in train:
            stream.write('%d %s %s %d %s\n\n' % (image.id,
                         ' '.join(map(str, image.qvec)), ' '.join(map(str, image.tvec)),
                         image.camera_id, image.name))
    (input_model / 'points3D.txt').write_text('')
    database = stage / 'train_colmap.db'
    if not database.exists():
        command([executable, 'database_creator', '--database_path', database],
                logroot / 'database.log', env)
        with sqlite3.connect(database) as db:
            for key, camera in adjusted.items():
                db.execute('INSERT INTO cameras(camera_id,model,width,height,params,prior_focal_length) VALUES(?,?,?,?,?,?)',
                           (key, 1, camera.width, camera.height, camera.params.astype('<f8').tobytes(), 1))
            for image in train:
                db.execute('INSERT INTO images(image_id,name,camera_id) VALUES(?,?,?)',
                           (image.id, image.name, image.camera_id))
    if not (stage / 'features.done').exists():
        command([executable, 'feature_extractor', '--database_path', database,
                 '--image_path', stage / 'images', '--image_list_path', stage / 'train_images.txt',
                 '--ImageReader.camera_model', 'PINHOLE', '--SiftExtraction.use_gpu', '1',
                 '--SiftExtraction.gpu_index', '0', '--SiftExtraction.num_threads', '8'], logroot / 'features.log', env)
        (stage / 'features.done').touch()
    if not (stage / 'matching.done').exists():
        command([executable, 'exhaustive_matcher', '--database_path', database,
                 '--SiftMatching.use_gpu', '1', '--SiftMatching.gpu_index', '0'], logroot / 'matching.log', env)
        (stage / 'matching.done').touch()
    with sqlite3.connect(database) as db:
        names = {row[0] for row in db.execute('SELECT name FROM images')}
        assert names == {v.name for v in train}, 'Test image leaked into COLMAP database'
    sparse = stage / 'sparse'
    sparse.mkdir(exist_ok=True)
    if not (stage / 'triangulation.done').exists():
        command([executable, 'point_triangulator', '--database_path', database,
                 '--image_path', stage / 'images', '--input_path', input_model,
                 '--output_path', sparse, '--refine_intrinsics', '0',
                 '--Mapper.fix_existing_images', '1', '--Mapper.ba_refine_focal_length', '0',
                 '--Mapper.ba_refine_principal_point', '0', '--Mapper.ba_refine_extra_params', '0'],
                logroot / 'triangulation.log', env)
        shutil.copyfile(sparse / 'images.bin', stage / 'triangulation_images.bin')
        (stage / 'triangulation.done').touch()
    triangulated = colmap.read_extrinsics_binary(stage / 'triangulation_images.bin')
    if set(v.name for v in triangulated.values()) != {v.name for v in train}:
        raise RuntimeError('Train-only triangulation has incomplete registered views')
    for image in test:
        triangulated[image.id] = image._replace(xys=np.empty((0, 2)), point3D_ids=np.empty(0, dtype=np.int64))
    write_images(sparse / 'images.bin', triangulated)
    write_cameras(sparse / 'cameras.bin', adjusted)
    calibration = np.load(raw / 'cameras.npz')
    all_raw_names = sorted(p.name for p in (raw / 'images').iterdir()
                           if p.suffix.lower() in ('.png', '.jpg', '.jpeg'))
    calibration_index = {name: index for index, name in enumerate(all_raw_names)}
    source_centers, gt_centers = [], []
    for index, image in enumerate(images):
        rotation = colmap.qvec2rotmat(image.qvec)
        source_centers.append(-rotation.T @ image.tvec)
        projection = calibration['world_mat_%d' % calibration_index[image.name]][:3, :4]
        _, _, center, *_ = cv2.decomposeProjectionMatrix(projection)
        gt_centers.append((center[:3] / center[3]).ravel())
    transform, error_mm = similarity(source_centers, gt_centers)
    save(stage / 'calibration.json', dict(scene_to_gt_mm=transform.tolist(),
         train_camera_fit_rms_mm=error_mm, calibration_only=True, gt_surface_used=False,
         raw_scene=str(raw), centered_image_rectifications=shifted))
    initial_points = stage / 'triangulation_points3D.bin'
    if initial_points.exists():
        shutil.copyfile(initial_points, sparse / 'points3D.bin')
    else:
        shutil.copyfile(sparse / 'points3D.bin', initial_points)
    da3_env = dict(env, PYTHONPATH=os.environ['PNFSURF_DA3_PATH'])
    command([os.environ['PNFSURF_DA3_PYTHON'], Path(__file__).with_name('prepare_priors.py'),
             '--scene', stage], logroot / 'priors.log', da3_env)
    result = dict(scan=scan, source=str(stage), raw_scene=str(raw), split=split,
                  prior_depth_scale=load(stage / 'initialization.json')['prior_depth_scale'],
                  input_sha256=os.environ['PNFSURF_RAW_IDENTITY'],
                  all_views=True, initialization_obsmask_only=True, masked_training_losses=False)
    save(done, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scans', nargs='+', type=int, default=SCANS)
    args = parser.parse_args()
    for scan in args.scans:
        prepare(scan)
