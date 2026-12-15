"""All-view, COLMAP-conditioned DA3; ObsMask filters seeds, never training losses."""
import argparse
import os
from pathlib import Path
import struct
import sys

import numpy as np
import torch

from dtu_common import (SOURCE, camera_intrinsics, colmap, load, read_points,
                        save, sparse_model, write_images, write_ply)
from obsmask import ObservationRegion
sys.path.insert(0, str(SOURCE / 'third_party/depth_anything_3/src'))
from depth_anything_3.api import DepthAnything3


def write_points(path, records):
    temporary = path.with_suffix('.partial')
    with temporary.open('wb') as out:
        out.write(struct.pack('<Q', len(records)))
        for point in records:
            out.write(struct.pack('<Q3d3BdQ', point['id'], *point['xyz'], *point['rgb'],
                                  point['error'], len(point['track'])))
            out.write(np.asarray(point['track'], dtype='<i4').tobytes())
    temporary.replace(path)


def prepare(scene, chunk_size=64):
    scene = Path(scene).resolve()
    scan = int(scene.name[4:])
    split = load(scene / 'split.json')
    cameras, images = sparse_model(scene)
    training = sorted(images.values(), key=lambda image: image.name)
    assert not split['test'] and {Path(v.name).stem for v in training} == set(split['train'])
    region = ObservationRegion(scan)
    original_points = read_points(scene / 'sparse/points3D.bin')
    points = [p for p in original_points if p['error'] <= 2 and len(p['track']) >= 3]
    quality_points = len(points)
    xyz = np.asarray([p['xyz'] for p in points], dtype=np.float32)
    points = [p for p, keep in zip(points, region.contains(xyz)) if keep]
    if len(points) < 50:
        raise RuntimeError('Too few valid COLMAP seed/calibration points in official ObsMask')
    for point in points:
        point['xyz'] = np.asarray(point['xyz'], dtype=np.float32).tolist()
    kept_ids = np.array([p['id'] for p in points], dtype=np.int64)
    # The existing loader marks the full filtered COLMAP cloud as the seed prefix.
    write_points(scene / 'sparse/points3D.bin', points)
    cleaned = {key: image._replace(point3D_ids=np.where(
        np.isin(image.point3D_ids, kept_ids), image.point3D_ids, -1)) for key, image in images.items()}
    write_images(scene / 'sparse/images.bin', cleaned)
    base_xyz = np.asarray([p['xyz'] for p in points], dtype=np.float32)
    base_rgb = np.asarray([p['rgb'] for p in points], dtype=np.uint8)
    depth_dir, conf_dir, rgb_dir = (scene / n for n in ['estimated_depths', 'estimated_confs', 'prior_rgb'])
    for path in [depth_dir, conf_dir, rgb_dir]:
        path.mkdir(exist_ok=True)
    torch.set_num_threads(8)
    torch.manual_seed(42)
    np.random.seed(42)
    model = DepthAnything3.from_pretrained(os.environ['PNFSURF_DA3_MODEL']).cuda().eval()
    output_intrinsics = {}
    for start in range(0, len(training), chunk_size):
        subset = [training[0]] + training[start:start + chunk_size]
        extrinsics = np.repeat(np.eye(4, dtype=np.float32)[None], len(subset), axis=0)
        intrinsics, paths = [], []
        for i, image in enumerate(subset):
            extrinsics[i, :3, :3] = colmap.qvec2rotmat(image.qvec)
            extrinsics[i, :3, 3] = image.tvec
            intrinsics.append(camera_intrinsics(cameras[image.camera_id]))
            paths.append(str(scene / 'images' / image.name))
        with torch.inference_mode():
            prediction = model.inference(paths, extrinsics=extrinsics,
                intrinsics=np.asarray(intrinsics, dtype=np.float32),
                align_to_input_ext_scale=True, process_res=504,
                process_res_method='upper_bound_resize')
        for i, image in enumerate(subset[1:], 1):
            depth = np.asarray(prediction.depth[i], dtype=np.float32)
            confidence = np.asarray(prediction.conf[i], dtype=np.float32)
            if not np.isfinite(depth).all() or not np.isfinite(confidence).all() or not (depth > 0).any():
                raise RuntimeError('Invalid DA3 output for ' + image.name)
            np.save(depth_dir / (image.name + '.npy'), depth)
            np.save(conf_dir / (image.name + '.npy'), confidence)
            np.save(rgb_dir / (image.name + '.npy'), prediction.processed_images[i])
            output_intrinsics[image.name] = prediction.intrinsics[i].tolist()
        del prediction
        torch.cuda.empty_cache()
    del model
    torch.cuda.empty_cache()
    ratios = []
    for image in training:
        depth = np.load(depth_dir / (image.name + '.npy'))
        confidence = np.load(conf_dir / (image.name + '.npy'))
        observed = [i for i, point in enumerate(points) if image.id in point['track'][:, 0]]
        camera_points = base_xyz[observed] @ colmap.qvec2rotmat(image.qvec).T + image.tvec
        projected = camera_points @ np.asarray(output_intrinsics[image.name]).T
        uv = np.rint(projected[:, :2] / projected[:, 2:3]).astype(np.int64)
        good = ((camera_points[:, 2] > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < depth.shape[1]) &
                (uv[:, 1] >= 0) & (uv[:, 1] < depth.shape[0]))
        uv, z = uv[good], camera_points[good, 2]
        estimated = depth[uv[:, 1], uv[:, 0]]
        conf = confidence[uv[:, 1], uv[:, 0]]
        valid = (estimated > 1e-8) & np.isfinite(estimated) & (conf >= np.percentile(confidence, 20))
        ratios.extend((z[valid] / estimated[valid]).tolist())
    ratios = np.asarray(ratios)
    ratios = ratios[np.isfinite(ratios) & (ratios > 0)]
    if len(ratios) < 50:
        raise RuntimeError('Too few ObsMask-filtered COLMAP observations to calibrate depth')
    depth_scale = float(np.median(ratios))
    candidates_xyz, candidates_rgb, candidate_conf = [], [], []
    pixel_audit = []
    for image in training:
        depth = np.load(depth_dir / (image.name + '.npy')) * depth_scale
        conf = np.load(conf_dir / (image.name + '.npy'))
        valid = np.isfinite(depth) & (depth > 1e-8) & np.isfinite(conf)
        y, x = np.nonzero(valid)
        rays = np.stack([x, y, np.ones_like(x)], axis=1) @ np.linalg.inv(output_intrinsics[image.name]).T
        camera_points = rays * depth[y, x, None]
        world = ((camera_points - image.tvec) @ colmap.qvec2rotmat(image.qvec)).astype(np.float32)
        keep = region.contains(world)
        candidates_xyz.append(world[keep])
        candidates_rgb.append(np.load(rgb_dir / (image.name + '.npy'))[y[keep], x[keep]])
        candidate_conf.append(conf[y[keep], x[keep]])
        pixel_audit.append(dict(image=image.name,finite_candidates=len(world),inside_obsmask=int(keep.sum())))
    xyz, rgb, confidence = np.concatenate(candidates_xyz), np.concatenate(candidates_rgb), np.concatenate(candidate_conf)
    if not len(xyz):
        raise RuntimeError('No DA3 candidate is inside ObsMask')
    threshold = float(np.percentile(confidence, 20))
    quality = confidence >= threshold
    xyz, rgb = xyz[quality], rgb[quality]
    eligible_da3 = len(xyz)
    if len(xyz) > 50000:
        selected = np.random.RandomState(42).choice(len(xyz), 50000, replace=False)
        xyz, rgb = xyz[selected], rgb[selected]
    merged_xyz = np.concatenate([base_xyz, xyz])
    merged_rgb = np.concatenate([base_rgb, rgb])
    assert np.isfinite(merged_xyz).all() and region.contains(merged_xyz).all()
    write_ply(scene / 'seed.ply', merged_xyz, merged_rgb)
    expected, expected_rgb, _ = colmap.read_points3D_binary(scene / 'sparse/points3D.bin')
    np.testing.assert_array_equal(merged_xyz[:len(expected)], expected)
    np.testing.assert_array_equal(merged_rgb[:len(expected)], expected_rgb)
    assert len(xyz) == min(50000, eligible_da3)
    save(scene / 'initialization.json', dict(model='DA3NESTED-GIANT-LARGE',
        model_revision='8615eefb62f2db4f8d6ebaa59160086981672829',
        all_views=True, train_images=[v.name for v in training], test_views=0,
        prior_depth_scale=depth_scale, calibration_samples=len(ratios),
        calibration_method='median ObsMask-valid COLMAP camera-Z / predicted depth',
        confidence_percentile=20, confidence_threshold=threshold, confidence_scope='ObsMask-valid DA3 candidates',
        random_seed=42, chunk_size=chunk_size, original_colmap_points=len(original_points),
        quality_colmap_points=quality_points, base_points=len(base_xyz),
        eligible_da3_points=eligible_da3, prior_points=len(xyz), da3_max_points=50000,
        seed_points=len(merged_xyz), prior_intrinsics=output_intrinsics,
        official_ObsMask_used_for_initialization=True, masked_training_losses=False,
        scanner_GT_surface_or_depth_used=False, full_concatenation=True, pixel_audit=pixel_audit))
    print('INITIALIZATION COMPLETE',scan,'COLMAP',len(base_xyz),'DA3',len(xyz),'TOTAL',len(merged_xyz),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', required=True, type=Path)
    parser.add_argument('--chunk-size', type=int, default=64)
    args = parser.parse_args()
    prepare(args.scene, args.chunk_size)
