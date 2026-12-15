"""Complete PNFSurf initialization; calibration uses RGB/SfM evidence, no GT."""
import fcntl
import importlib
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from scripts.initialization_io import (ROOT, colmap, intrinsics, read_model, save,
                                       sha, sparse_directory, write_model, write_ply)


def check_environment(device='cuda'):
    sys.path.insert(0, str(ROOT.parent / 'branches/ambisur/third_party/depth_anything_3/src'))
    import torch
    for name in ['cv2', 'PIL', 'plyfile', 'huggingface_hub', 'safetensors', 'omegaconf', 'einops']:
        importlib.import_module(name)
    from depth_anything_3.api import DepthAnything3
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('Initialization requires an accessible CUDA GPU; use --device cpu explicitly for CPU inference')
    return dict(torch=torch.__version__, device=device, CUDA_available=torch.cuda.is_available(),
                DA3_imported=DepthAnything3 is not None, model_weights_loaded=False)


def choose_split(images, source, mode):
    names = sorted(Path(image.name).stem for image in images.values())
    if len(names) != len(set(names)):
        raise ValueError('Image stems must be unique')
    if mode == 'all':
        split = dict(train=names, test=[])
    elif mode == 'input' and (source / 'split.json').is_file():
        split = json.loads((source / 'split.json').read_text())
        if set(split) != {'train', 'test'}:
            raise ValueError('split.json must have train and test fields only')
    else:
        split = dict(train=[name for i, name in enumerate(names) if i % 8], test=names[::8])
    train, test = split['train'], split['test']
    if (not all(isinstance(name, str) for name in train + test) or len(train) < 3
            or set(train) & set(test) or len(train + test) != len(names) or set(train + test) != set(names)):
        raise ValueError('Split must cover each camera once, with at least three training views')
    return dict(train=sorted(train), test=sorted(test))


def reconstruct(source, output, executable):
    """Optional COLMAP path from uncalibrated RGB; never writes to source."""
    workspace = output / '.initialization/colmap'
    workspace.mkdir(parents=True, exist_ok=True)
    commands = [
        ('features', [executable, 'feature_extractor', '--database_path', workspace / 'database.db',
                      '--image_path', source / 'images', '--ImageReader.single_camera', '1',
                      '--SiftExtraction.use_gpu', '1']),
        ('matching', [executable, 'exhaustive_matcher', '--database_path', workspace / 'database.db', '--SiftMatching.use_gpu', '1']),
        ('mapping', [executable, 'mapper', '--database_path', workspace / 'database.db',
                     '--image_path', source / 'images', '--output_path', workspace / 'sparse']),
    ]
    (workspace / 'sparse').mkdir(exist_ok=True)
    for name, command in commands:
        done = workspace / (name + '.done.json')
        if done.exists():
            continue
        with (workspace / (name + '.log')).open('a') as log:
            subprocess.run(list(map(str, command)), stdout=log, stderr=subprocess.STDOUT, check=True)
        save(done, dict(stage=name))
    models = sorted((workspace / 'sparse').glob('*/images.bin'))
    if len(models) != 1:
        raise ValueError('COLMAP must produce exactly one connected model; inspect .initialization/colmap before proceeding')
    target = workspace / 'undistorted'
    if not (workspace / 'undistort.done.json').exists():
        with (workspace / 'undistort.log').open('a') as log:
            subprocess.run(list(map(str, [executable, 'image_undistorter', '--image_path', source / 'images',
                '--input_path', models[0].parent, '--output_path', target, '--output_type', 'COLMAP'])),
                stdout=log, stderr=subprocess.STDOUT, check=True)
        save(workspace / 'undistort.done.json', dict(stage='undistort'))
    if (source / 'split.json').exists():
        shutil.copy2(source / 'split.json', target / 'split.json')
    return target


def stage_geometry(source, output, split, point_filter='quality', preserve_input_pixels=False):
    """Keep every quality sparse point supported by >=3 training images."""
    import cv2
    from PIL import Image
    cameras, images, original = read_model(source)
    train_ids = {image.id for image in images.values() if Path(image.name).stem in split['train']}
    points = []
    for original_point in original:
        point = dict(original_point)
        track = point['track']
        track = track[np.isin(track[:, 0], list(train_ids))]
        finite = np.isfinite(np.asarray(point['xyz'], dtype=np.float32)).all()
        if not finite or not all(0 <= c <= 255 for c in point['rgb']):
            raise ValueError('Invalid original COLMAP point; refusing to silently discard it')
        if point_filter == 'quality' and (not math.isfinite(point['error']) or point['error'] > 2 or len(track) < 3):
            continue
        point.update(track=track, xyz=np.asarray(point['xyz'], dtype=np.float32).tolist())
        points.append(point)
    if len(points) < 50:
        raise ValueError('Need at least 50 finite COLMAP points with error <=2 and tracks in >=3 training views')
    keep_ids = np.asarray([point['id'] for point in points])
    adjusted, shifts = {}, {}
    for key, camera in cameras.items():
        matrix = intrinsics(camera)
        if not np.isfinite(matrix).all() or min(matrix[0, 0], matrix[1, 1]) <= 0:
            raise ValueError('Invalid camera intrinsics')
        centered = matrix.copy()
        if preserve_input_pixels:
            if camera.model not in ('PINHOLE','SIMPLE_PINHOLE'):
                raise ValueError('Official Mip360 pixel preservation requires undistorted input')
        else:
            centered[0, 2], centered[1, 2] = camera.width / 2, camera.height / 2
        shifts[key] = centered[:2, 2] - matrix[:2, 2]
        adjusted[key] = camera._replace(model='PINHOLE', params=np.array(
            [centered[0, 0], centered[1, 1], centered[0, 2], centered[1, 2]]))
    (output / 'images').mkdir(exist_ok=True)
    staged_images = {}
    for key, image in images.items():
        if Path(image.name).name != image.name or image.name.count('.') != 1:
            raise ValueError('Use flat image names with one extension')
        if not np.isfinite(image.qvec).all() or abs(np.linalg.norm(image.qvec) - 1) > 1e-3 or not np.isfinite(image.tvec).all():
            raise ValueError('Invalid COLMAP camera pose')
        camera = cameras[image.camera_id]
        with Image.open(source / 'images' / image.name) as frame:
            if frame.size != (camera.width, camera.height):
                raise ValueError('RGB and camera dimensions differ: ' + image.name)
            if frame.mode != 'RGB':
                # Deliberately discard alpha; no input mask is used for initialization/training.
                pixels = np.asarray(frame.convert('RGB'))
            else:
                pixels = np.asarray(frame)
        shifted = np.max(np.abs(shifts[image.camera_id])) >= 1e-4
        distortion = np.zeros(5)
        if camera.model == 'SIMPLE_RADIAL':
            distortion[0] = camera.params[3]
        warped = shifted or bool(np.any(distortion))
        if warped:
            matrix = intrinsics(camera)
            new_matrix = intrinsics(adjusted[image.camera_id])
            maps = cv2.initUndistortRectifyMap(matrix, distortion, np.eye(3), new_matrix,
                (camera.width, camera.height), cv2.CV_32FC1)
            pixels = cv2.remap(pixels, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        # Re-encode only when centering or dropping alpha is necessary.
        with Image.open(source / 'images' / image.name) as frame:
            copy_exact = not warped and frame.mode == 'RGB'
        if copy_exact:
            shutil.copy2(source / 'images' / image.name, output / 'images' / image.name)
        else:
            Image.fromarray(pixels).save(output / 'images' / image.name)
        ids = np.where(np.isin(image.point3D_ids, keep_ids), image.point3D_ids, -1)
        if key not in train_ids:
            ids = np.full_like(ids, -1)
        xys = image.xys + shifts[image.camera_id]
        if np.any(distortion) and len(image.xys):
            xys = cv2.undistortPointsIter(image.xys.reshape(-1, 1, 2), intrinsics(camera),
                distortion, np.eye(3), intrinsics(adjusted[image.camera_id]),
                (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-12)).reshape(-1, 2)
        staged_images[key] = image._replace(xys=xys, point3D_ids=ids)
    write_model(output / 'sparse', adjusted, staged_images, points)
    save(output / 'split.json', split)
    return adjusted, staged_images, points, len(original)


def calibrate_and_sample(output, training, cameras, points, prior_intrinsics, options, original_count):
    """Calibration and globally deterministic sampling from all training pixels."""
    base_xyz = np.asarray([point['xyz'] for point in points], dtype=np.float32)
    base_rgb = np.asarray([point['rgb'] for point in points], dtype=np.uint8)
    observed = {image.id: [] for image in training}
    for index, point in enumerate(points):
        for image_id in np.unique(point['track'][:, 0]):
            if image_id in observed:
                observed[image_id].append(index)
    ratios, confidences = [], []
    depth_dir, conf_dir = output / 'estimated_depths', output / 'estimated_confs'
    for image in training:
        depth = np.load(depth_dir / (image.name + '.npy'), allow_pickle=False)
        confidence = np.load(conf_dir / (image.name + '.npy'), allow_pickle=False)
        valid_pixels = np.isfinite(depth) & (depth > 1e-8) & np.isfinite(confidence)
        confidences.append(confidence[valid_pixels])
        camera_points = base_xyz[observed[image.id]] @ colmap.qvec2rotmat(image.qvec).T + image.tvec
        projected = camera_points @ np.asarray(prior_intrinsics[image.name]).T
        with np.errstate(divide='ignore', invalid='ignore'):
            uv_float = projected[:, :2] / projected[:, 2:3]
        finite = np.isfinite(uv_float).all(-1)
        uv = np.rint(np.where(finite[:, None], uv_float, 0)).astype(np.int64)
        keep = (finite & (camera_points[:, 2] > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < depth.shape[1])
                & (uv[:, 1] >= 0) & (uv[:, 1] < depth.shape[0]))
        uv, z = uv[keep], camera_points[keep, 2]
        estimated, conf = depth[uv[:, 1], uv[:, 0]], confidence[uv[:, 1], uv[:, 0]]
        good = (estimated > 1e-8) & np.isfinite(estimated) & (conf >= np.percentile(confidence, options.confidence_percentile))
        ratios.extend((z[good] / estimated[good]).tolist())
    ratios = np.asarray(ratios)
    ratios = ratios[np.isfinite(ratios) & (ratios > 0)]
    if len(ratios) < 50:
        raise ValueError('Insufficient valid sparse observations to calibrate DA3 depth')
    scale = float(np.median(ratios))
    if not confidences or not sum(map(len, confidences)):
        raise ValueError('DA3 produced no finite depth candidates')
    threshold = float(np.percentile(np.concatenate(confidences), options.confidence_percentile))
    del confidences
    counts = []
    for image in training:
        d = np.load(depth_dir / (image.name + '.npy'))
        c = np.load(conf_dir / (image.name + '.npy'))
        counts.append(int((np.isfinite(d) & (d > 1e-8) & np.isfinite(c) & (c >= threshold)).sum()))
    eligible = sum(counts)
    if not eligible:
        raise ValueError('Confidence filtering removed every DA3 candidate')
    count = min(options.max_points, eligible)
    chosen = np.random.RandomState(options.seed).choice(eligible, count, replace=False) if eligible > count else np.arange(eligible)
    order = np.argsort(chosen)
    sorted_chosen = chosen[order]
    xyz = np.empty((count, 3), dtype=np.float32)
    rgb = np.empty((count, 3), dtype=np.uint8)
    offset = 0
    for image, size in zip(training, counts):
        first = np.searchsorted(sorted_chosen, offset)
        last = np.searchsorted(sorted_chosen, offset + size)
        if first != last:
            unscaled = np.load(depth_dir / (image.name + '.npy'))
            depth = unscaled * scale
            confidence = np.load(conf_dir / (image.name + '.npy'))
            valid = np.isfinite(unscaled) & (unscaled > 1e-8) & np.isfinite(confidence) & (confidence >= threshold)
            y, x = np.nonzero(valid)
            indices = sorted_chosen[first:last] - offset
            x, y = x[indices], y[indices]
            rays = np.column_stack([x, y, np.ones(len(x))]) @ np.linalg.inv(prior_intrinsics[image.name]).T
            camera_points = rays * depth[y, x, None]
            world = (camera_points - image.tvec) @ colmap.qvec2rotmat(image.qvec)
            xyz[order[first:last]] = world.astype(np.float32)
            rgb[order[first:last]] = np.load(output / '.initialization/rgb' / (image.name + '.npy'))[y, x]
        offset += size
    seed_mode = getattr(options, 'seed_mode', 'merged')
    da3_only = seed_mode == 'da3_only'
    merged_xyz = xyz if da3_only else np.concatenate([base_xyz, xyz])
    merged_rgb = rgb if da3_only else np.concatenate([base_rgb, rgb])
    if not np.isfinite(merged_xyz).all():
        raise ValueError('Initialization contains nonfinite points')
    write_ply(output / 'seed.ply', merged_xyz, merged_rgb)
    point_filter = getattr(options, 'colmap_point_filter', 'quality')
    reader = colmap.read_points3D_binary_all if point_filter == 'none' else colmap.read_points3D_binary
    expected, _, _ = reader(str(output / 'sparse/points3D.bin'))
    if len(expected) != len(base_xyz):
        raise ValueError('COLMAP prefix count differs from staged initialization')
    if not da3_only:
        np.testing.assert_array_equal(merged_xyz[:len(expected)], expected)
    init = dict(schema=2, model=options.model_repo,
        model_revision=options.model_revision if options.model_path is None else None,
        requested_model_revision=options.model_revision,
        model_source='local_directory_content_hashes' if options.model_path is not None else 'public_repository_fixed_revision',
        COLMAP_camera_conditioned=True, train_images=[image.name for image in training],
        prior_depth_scale=scale, calibration_samples=len(ratios),
        calibration_method='median training COLMAP camera-Z / camera-conditioned DA3 depth',
        confidence_percentile=options.confidence_percentile, confidence_threshold=threshold,
        confidence_scope='all finite training pixels', random_seed=options.seed, chunk_size=options.chunk_size,
        original_colmap_points=original_count, base_points=0 if da3_only else len(base_xyz),
        calibration_colmap_points=len(base_xyz), colmap_points_initialized=0 if da3_only else len(base_xyz),
        colmap_point_filter=point_filter, eligible_da3_points=eligible,
        prior_points=count, da3_max_points=options.max_points, seed_points=len(merged_xyz),
        prior_intrinsics=prior_intrinsics, seed_mode=seed_mode, da3_only=da3_only,
        full_concatenation=not da3_only, initialization_mask=False,
        masked_training_losses=False, GT_surface_access=False, test_RGB_used_by_DA3=False,
        calibrated_sparse_input_may_have_used_all_views=True,
        seed_sha256=sha(output / 'seed.ply'))
    save(output / 'initialization.json', init)
    save(output / 'prepared_scene.json', dict(source='.', seed_ply='seed.ply', prior_depth_scale=scale,
        initialization='initialization.json', train_views=len(training)))
    return init


def input_fingerprint(source, run_colmap):
    paths = sorted(p for p in (source / 'images').iterdir() if p.suffix.lower() in ['.png', '.jpg', '.jpeg'])
    if not paths:
        raise ValueError('No RGB files under source/images/')
    if not run_colmap:
        folder, ext = sparse_directory(source)
        paths += [folder / (name + '.' + ext) for name in ['cameras', 'images', 'points3D']]
    if (source / 'split.json').exists():
        paths.append(source / 'split.json')
    return {str(path.relative_to(source)): sha(path) for path in paths}


def prepare(options, predictor=None):
    """predictor is injectable for numerical tests; the CLI always loads real DA3."""
    options.seed_mode = getattr(options, 'seed_mode', 'merged')
    if options.seed_mode not in ('da3_only','merged'):
        raise ValueError('Unknown initialization seed mode')
    if options.output.is_symlink():
        raise ValueError('Output must not be a symlink')
    source, output = options.source.resolve(), options.output.resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError('Source and output must be disjoint directories')
    if output == ROOT or output in ROOT.parents:
        raise ValueError('Output cannot replace the source package')
    if options.max_points < 1 or options.chunk_size < 1 or not 0 <= options.confidence_percentile < 100:
        raise ValueError('Invalid point count, chunk size or confidence percentile')
    if options.model_path is not None:
        model_dir = options.model_path.resolve()
        weights = {name: sha(model_dir / name) for name in ['config.json', 'model.safetensors']}
    else:
        model_dir = None
        weights = dict(repo=options.model_repo, revision=options.model_revision)
    parameters = {key: str(value) if isinstance(value, Path) else value for key, value in vars(options).items()
                  if key not in ['resume', 'plan', 'check', 'source', 'output']}
    identity = dict(schema=1, parameters=parameters, weights=weights,
        input_files_sha256=input_fingerprint(source, options.run_colmap),
        implementation_sha256={name: sha(ROOT / name) for name in ['scripts/initialization.py', 'scripts/initialization_io.py']})
    if output.is_symlink():
        raise ValueError('Output must not be a symlink')
    if output.exists() and any(output.iterdir()):
        marker = output / '.initialization/identity.json'
        if not options.resume or not marker.is_file() or json.loads(marker.read_text()) != identity:
            raise ValueError('Existing initialization output requires --resume with identical inputs/model/options')
    output.mkdir(parents=True, exist_ok=True)
    work = output / '.initialization'
    work.mkdir(exist_ok=True)
    with (work / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        save(work / 'identity.json', identity)
        done = work / 'complete.json'
        if done.exists():
            receipt = json.loads(done.read_text())
            for name, digest in receipt['files_sha256'].items():
                if sha(output / name) != digest:
                    raise ValueError('Prepared output changed after completion: ' + name)
            return json.loads((output / 'initialization.json').read_text())
        try:
            effective_source = reconstruct(source, output, options.colmap_command) if options.run_colmap else source
            _, original_images, _ = read_model(effective_source)
            split = choose_split(original_images, effective_source, options.split)
            cameras, images, points, original_count = stage_geometry(effective_source, output, split,
                getattr(options, 'colmap_point_filter', 'quality'),getattr(options, 'preserve_input_pixels',False))
            training = sorted([image for image in images.values() if Path(image.name).stem in split['train']], key=lambda im: im.name)
            for folder in ['estimated_depths', 'estimated_confs', '.initialization/rgb']:
                (output / folder).mkdir(parents=True, exist_ok=True)
            if predictor is None:
                check_environment(options.device)
                import torch
                from depth_anything_3.api import DepthAnything3
                torch.set_num_threads(8)
                torch.manual_seed(options.seed)
                np.random.seed(options.seed)
                if model_dir is None:
                    from huggingface_hub import snapshot_download
                    model_dir = Path(snapshot_download(repo_id=options.model_repo, revision=options.model_revision,
                                                       allow_patterns=['config.json', 'model.safetensors']))
                model = DepthAnything3.from_pretrained(str(model_dir)).to(options.device).eval()
                def predictor(paths, extrinsics, camera_intrinsics):
                    with torch.inference_mode():
                        return model.inference(paths, extrinsics=extrinsics, intrinsics=camera_intrinsics,
                            align_to_input_ext_scale=True, process_res=504, process_res_method='upper_bound_resize')
            prior_intrinsics = {}
            for begin in range(0, len(training), options.chunk_size):
                block = work / ('block_%06d.json' % begin)
                if block.exists():
                    cached = json.loads(block.read_text())
                    if all((output / name).is_file() and sha(output / name) == digest for name, digest in cached['files_sha256'].items()):
                        prior_intrinsics.update(cached['intrinsics'])
                        print('Reused verified DA3 block', begin, flush=True)
                        continue
                subset = [training[0]] + training[begin:begin + options.chunk_size]
                extrinsics = np.repeat(np.eye(4, dtype=np.float32)[None], len(subset), axis=0)
                matrices, paths = [], []
                for index, image in enumerate(subset):
                    extrinsics[index, :3, :3] = colmap.qvec2rotmat(image.qvec)
                    extrinsics[index, :3, 3] = image.tvec
                    matrices.append(intrinsics(cameras[image.camera_id]))
                    paths.append(str(output / 'images' / image.name))
                save(output / 'initialization_status.json', dict(state='DA3', training_views=len(training), processed_views=begin))
                prediction = predictor(paths, extrinsics, np.asarray(matrices, dtype=np.float32))
                files, matrices = {}, {}
                for index, image in enumerate(subset[1:], 1):
                    depth = np.asarray(prediction.depth[index], dtype=np.float32)
                    confidence = np.asarray(prediction.conf[index], dtype=np.float32)
                    matrix = np.asarray(prediction.intrinsics[index], dtype=np.float64)
                    rgb = np.asarray(prediction.processed_images[index])
                    if (depth.ndim != 2 or confidence.shape != depth.shape or rgb.shape != depth.shape + (3,)
                            or not np.isfinite(depth).all() or not np.isfinite(confidence).all()
                            or not (depth > 0).any() or (confidence < 0).any()
                            or matrix.shape != (3, 3) or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-12):
                        raise ValueError('Invalid DA3 prediction: ' + image.name)
                    for folder, array in [('estimated_depths', depth), ('estimated_confs', confidence), ('.initialization/rgb', rgb)]:
                        path = output / folder / (image.name + '.npy')
                        temporary = path.with_name(path.name + '.partial')
                        with temporary.open('wb') as stream:
                            np.save(stream, array, allow_pickle=False)
                        temporary.replace(path)
                        files[str(path.relative_to(output))] = sha(path)
                    matrices[image.name] = matrix.tolist()
                prior_intrinsics.update(matrices)
                save(block, dict(intrinsics=matrices, files_sha256=files))
                del prediction
                if 'model' in locals() and options.device == 'cuda':
                    torch.cuda.empty_cache()
                print('DA3 views complete:', min(begin + options.chunk_size, len(training)), '/', len(training), flush=True)
            if 'model' in locals():
                del model
                if options.device == 'cuda':
                    torch.cuda.empty_cache()
            save(output / 'initialization_status.json', dict(state='calibrating_and_sampling'))
            init = calibrate_and_sample(output, training, cameras, points, prior_intrinsics, options, original_count)
            outputs = [output / name for name in ['seed.ply', 'split.json', 'initialization.json', 'prepared_scene.json']]
            outputs += list((output / 'sparse').glob('*.bin'))
            outputs += list((output / 'images').iterdir())
            outputs += list((output / 'estimated_depths').glob('*.npy')) + list((output / 'estimated_confs').glob('*.npy'))
            save(done, dict(status='complete', files_sha256={str(p.relative_to(output)): sha(p) for p in outputs}))
            save(output / 'initialization_status.json', dict(state='complete', base_points=init['base_points'],
                 DA3_points=init['prior_points'], seed_points=init['seed_points'], prior_depth_scale=init['prior_depth_scale']))
            return init
        except BaseException as error:
            save(output / 'initialization_status.json', dict(state='failed_or_interrupted', error=str(error),
                 recovery='Rerun the same initialization command with --resume'))
            raise
