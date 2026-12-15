"""Initialization geometry, held-out isolation, resume and real IO contracts."""
import argparse
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image
from plyfile import PlyData

from scripts.initialization import prepare
from scripts.initialization_io import colmap, read_model, sha, write_model


def toy_scene(root, shift=0.):
    (root / 'images').mkdir(parents=True)
    camera = colmap.Camera(1, 'PINHOLE', 20, 20, np.array([10., 10., 10. + shift, 10.]))
    pixels = np.array([(x, y) for y in range(2, 12) for x in range(2, 12)], dtype=np.float64)
    xyz = np.column_stack([(pixels[:, 0] - 10. - shift) * .4, (pixels[:, 1] - 10.) * .4, np.full(100, 4.)])
    images = {}
    for index in range(4):
        name = '%03d.png' % index
        Image.fromarray(np.full((20, 20, 3), 30 + index, dtype=np.uint8)).save(root / 'images' / name)
        images[index + 1] = colmap.Image(index + 1, np.array([1., 0., 0., 0.]), np.zeros(3), 1,
                                      name, pixels.copy(), np.arange(1, 101, dtype=np.int64))
    points = [dict(id=i + 1, xyz=p, rgb=[100, 150, 200], error=.2,
                   track=np.array([[j, i] for j in images], dtype=np.int32)) for i, p in enumerate(xyz)]
    # Rejected outlier exercises quality gating and track synchronization.
    points.append(dict(id=101, xyz=[0., 0., 9.], rgb=[1, 2, 3], error=3., track=np.array([[1, 0], [2, 0], [3, 0]])))
    write_model(root / 'sparse', {1: camera}, images, points)
    return root


def options(source, output, **changes):
    values = dict(source=source, output=output, split='all', max_points=73, chunk_size=2, seed=42,
        confidence_percentile=20., model_path=None, model_repo='public/model', model_revision='fixed',
        device='cpu', run_colmap=False, colmap_command='colmap', resume=False, plan=False, check=False)
    values.update(changes)
    return argparse.Namespace(**values)


def prediction(paths, extrinsics, intrinsics):
    assert extrinsics.shape == (len(paths), 4, 4)
    assert intrinsics.shape == (len(paths), 3, 3)
    return SimpleNamespace(depth=np.full((len(paths), 20, 20), 2., dtype=np.float32),
        conf=np.ones((len(paths), 20, 20), dtype=np.float32), intrinsics=intrinsics,
        processed_images=np.full((len(paths), 20, 20, 3), 128, dtype=np.uint8))


class InitializationTests(unittest.TestCase):
    def test_scale_world_coordinates_prefix_and_readonly_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = toy_scene(root / 'source')
            before = {str(p.relative_to(source)): sha(p) for p in source.rglob('*') if p.is_file()}
            init = prepare(options(source, root / 'prepared'), predictor=prediction)
            self.assertAlmostEqual(init['prior_depth_scale'], 2., places=6)
            self.assertEqual((init['base_points'], init['prior_points'], init['seed_points']), (100, 73, 173))
            self.assertFalse(init['initialization_mask'])
            self.assertEqual(before, {str(p.relative_to(source)): sha(p) for p in source.rglob('*') if p.is_file()})
            data = PlyData.read(str(root / 'prepared/seed.ply'))['vertex'].data
            _, _, points = read_model(root / 'prepared')
            np.testing.assert_array_equal(np.column_stack([data[key][:100] for key in ['x', 'y', 'z']]),
                                          np.array([point['xyz'] for point in points]))
            np.testing.assert_allclose(data['z'][100:], 4., atol=1e-6)
            self.assertEqual(len(list((root / 'prepared/estimated_depths').glob('*.npy'))), 4)

    def test_holdout_never_enters_DA3_calibration_or_sampling(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = toy_scene(root / 'source')
            (source / 'split.json').write_text(json.dumps(dict(train=['000', '001', '002'], test=['003'])))
            calls = []
            def infer(paths, *args):
                calls.extend(Path(p).stem for p in paths)
                return prediction(paths, *args)
            init = prepare(options(source, root / 'prepared', split='input'), predictor=infer)
            self.assertNotIn('003', calls)
            self.assertEqual(len(init['train_images']), 3)
            self.assertFalse((root / 'prepared/estimated_depths/003.png.npy').exists())
            self.assertFalse(init['test_RGB_used_by_DA3'])
            _, images, points = read_model(root / 'prepared')
            self.assertTrue(all((point['track'][:, 0] != 4).all() for point in points))
            self.assertTrue((images[4].point3D_ids == -1).all())

    def test_resume_integrity_and_deterministic_sampling(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = toy_scene(root / 'source')
            args = options(source, root / 'one')
            prepare(args, predictor=prediction)
            prepare(options(source, root / 'two'), predictor=prediction)
            self.assertEqual((root / 'one/seed.ply').read_bytes(), (root / 'two/seed.ply').read_bytes())
            args.resume = True
            prepare(args, predictor=lambda *a: self.fail('Complete output must not rerun DA3'))
            with (root / 'one/seed.ply').open('ab') as stream:
                stream.write(b'corruption')
            with self.assertRaisesRegex(ValueError, 'changed after completion'):
                prepare(args, predictor=prediction)

    def test_partial_resume_reuses_verified_blocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = toy_scene(root / 'source')
            calls = []
            def interrupted(paths, *args):
                calls.append(paths)
                if len(calls) == 2:
                    raise RuntimeError('interrupted')
                return prediction(paths, *args)
            args = options(source, root / 'prepared')
            with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                prepare(args, predictor=interrupted)
            args.resume = True
            remaining = []
            def infer(paths, *values):
                remaining.append(paths)
                return prediction(paths, *values)
            init = prepare(args, predictor=infer)
            self.assertEqual(len(remaining), 1)
            self.assertEqual(init['seed_points'], 173)
            args.max_points = 74
            with self.assertRaisesRegex(ValueError, 'identical inputs'):
                prepare(args, predictor=prediction)

    def test_changed_input_and_overwrite_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = toy_scene(root / 'source')
            args = options(source, root / 'prepared')
            prepare(args, predictor=prediction)
            with self.assertRaisesRegex(ValueError, '--resume'):
                prepare(args, predictor=prediction)
            Image.fromarray(np.zeros((20, 20, 3), dtype=np.uint8)).save(source / 'images/000.png')
            args.resume = True
            with self.assertRaisesRegex(ValueError, 'identical inputs'):
                prepare(args, predictor=prediction)

    def test_centered_camera_and_distorted_camera_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = toy_scene(root / 'source', shift=1.)
            prepare(options(source, root / 'prepared'), predictor=prediction)
            cameras, images, _ = read_model(root / 'prepared')
            self.assertEqual(cameras[1].params[2], 10.)
            np.testing.assert_allclose(images[1].xys[0], [1., 2.])
            (source / 'split.json').write_text(json.dumps(dict(train=['000'], test=['001', '002', '003'])))
            with self.assertRaisesRegex(ValueError, 'three training views'):
                prepare(options(source, root / 'other', split='input'), predictor=prediction)

    def test_invalid_prediction_fails_explicitly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = toy_scene(root / 'source')
            def invalid(*args):
                result = prediction(*args)
                result.depth[1, 1, 1] = np.nan
                return result
            with self.assertRaisesRegex(ValueError, 'Invalid DA3 prediction'):
                prepare(options(source, root / 'prepared'), predictor=invalid)
            self.assertFalse((root / 'prepared/.initialization/complete.json').exists())

    def test_generated_scene_loads_auto_scale_without_heldout_priors(self):
        from scripts.data_checks import load_config, validate_scene
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = toy_scene(root / 'source')
            (source / 'split.json').write_text(json.dumps(dict(train=['000', '001', '002'], test=['003'])))
            prepare(options(source, root / 'prepared', split='input'), predictor=prediction)
            (root / 'gt.ply').write_bytes(b'GT asset placeholder\n' * 10)
            np.savez(root / 'alignment.npz', align_transform=np.eye(4), icp_transform=np.eye(4), align_scale=1.)
            configuration = dict(schema=1, output_root='training', scenes=[dict(dataset='replica', name='toy',
                source='prepared', seed_ply='prepared/seed.ply', prior_depth_scale='auto',
                gt_mesh='gt.ply', alignment='alignment.npz')])
            path = root / 'scenes.json'
            path.write_text(json.dumps(configuration))
            _, scenes = load_config(path)
            self.assertEqual(scenes[0]['prior_depth_scale'], 2.)
            checked = validate_scene(scenes[0])
            self.assertEqual(len(checked['train_views']), 3)
            self.assertEqual(checked['test_views'], ['003'])
            self.assertFalse(checked['calibration_scale_is_user_supplied'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
