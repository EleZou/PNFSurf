#!/usr/bin/env python3
"""One-command PNFSurf: preflight -> train from scratch -> render -> mesh -> metrics."""
import argparse
import fcntl
import hashlib
import json
import math
import pickle
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
RELEASE = ROOT.parents[1]
INDOOR_BACKEND = RELEASE / 'indoor_backend'
PROTOCOL = RELEASE / 'configs/indoor_protocol.json'
sys.path.insert(0, str(ROOT / 'scripts'))
FIELDS = ('PSNR', 'SSIM', 'LPIPS', 'CD_cm', 'Fscore_percent', 'NC_percent')


def load(p):
    return json.loads(Path(p).read_text())


def save(p, value):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.partial')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, p)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def environment():
    method = load(ROOT / 'configs/method.json')
    env = dict(os.environ)
    env.update(method['runtime_environment'])
    env.update(PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1',
               PYTHONPATH=os.pathsep.join(map(str, (ROOT, ROOT / 'scripts', RELEASE))),
               PATH=str(Path(sys.executable).parent) + os.pathsep + env.get('PATH',''),
               OMP_NUM_THREADS='8', MKL_NUM_THREADS='8', OPENBLAS_NUM_THREADS='8')
    # Replica's thread-pool defaults are kept; there is no CPU affinity/core quota.
    env.pop('PNFSURF_RUN_RUNTIME_PROBE_STOP', None)
    return env


def run_stage(name, argv, state_dir, env, min_free_gib=1):
    from pnfsurf_host_resources import memory_snapshot, terminate_owned_stage
    if shutil.disk_usage(state_dir).free < min_free_gib * 2**30:
        raise RuntimeError('Insufficient disk headroom before ' + name + '; free space and rerun with --resume')
    if memory_snapshot().get('exceeded', False):
        raise RuntimeError('Host memory guard is already exceeded; no stage launched')
    log = state_dir / (name + '.log')
    print('[PNFSurf] ' + name + ' (log: ' + str(log) + ')', flush=True)
    with log.open('a') as stream:
        child = subprocess.Popen(list(map(str, argv)), cwd=ROOT, env=env,
                                 stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while child.poll() is None:
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    if shutil.disk_usage(state_dir).free < 2**30:
                        terminate_owned_stage(child)
                        raise RuntimeError('Disk guard stopped '+name+'; free space before --resume')
                    if memory_snapshot().get('exceeded', False):
                        terminate_owned_stage(child)
                        raise RuntimeError('Host-memory guard stopped ' + name + '; the last saved checkpoint is retained')
            if child.returncode:
                raise RuntimeError(name + ' failed; inspect ' + str(log))
        except BaseException:
            terminate_owned_stage(child)
            raise


def train_command(scene, stage, model, checkpoint=None):
    if scene['prior_depth_scale'] is None:
        raise ValueError('Generate initialization.json with initialize.sh before training')
    argv = [sys.executable, ROOT / 'train.py', '--method_config', ROOT / 'configs/method.json',
            '-s', stage, '-m', model, '--ambi_prior', '--ambi_prior_seed', '--ambi_prior_full_seed',
            '--ambi_prior_ply', stage / 'seed.ply', '--ambi_prior_scale', str(scene['prior_depth_scale']),
            '--eval', '--resolution', '1', '--test_iterations', '30000', '--save_iterations', '30000',
            '--checkpoint_iterations', '30000']
    if checkpoint:
        argv += ['--start_checkpoint', checkpoint]
    return list(map(str, argv))


def validate_checkpoint(path):
    import torch
    payload = torch.load(path, map_location='cpu')
    if not isinstance(payload, dict) or not {'gaussians','app_model','iteration'} <= set(payload):
        raise ValueError('Not a supported PNFSurf checkpoint')
    iteration = int(payload['iteration'])
    if not 1 <= iteration <= 30000:
        raise ValueError('Invalid checkpoint iteration')
    state = payload['gaussians']
    if not isinstance(state,(tuple,list)) or len(state) not in (16,17):
        raise ValueError('Unsupported Gaussian checkpoint layout')
    if not torch.is_tensor(state[1]) or state[1].ndim != 2 or state[1].shape[1] != 3:
        raise ValueError('Invalid checkpoint positions')
    n = state[1].shape[0]
    if n == 0:
        raise ValueError('Empty Gaussian checkpoint')
    for index,tail in ((3,(1,3)),(4,(15,3)),(5,(3,)),(6,(4,)),(7,(1,))):
        if not torch.is_tensor(state[index]) or tuple(state[index].shape) != (n,)+tail:
            raise ValueError('Checkpoint attribute shape mismatch')
    if not isinstance(state[14],dict) or not isinstance(payload['app_model'],dict):
        raise ValueError('Missing optimizer/appearance state')
    if not {'state_dict','optimizer'} <= set(payload['app_model']):
        raise ValueError('Missing appearance/optimizer payload')
    for value in state:
        if torch.is_tensor(value) and value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError('Checkpoint contains nonfinite Gaussian tensors')
    return iteration


def retire_temporary_meshes(owned):
    model = owned/'model'
    retired = []
    for path in (model/'mesh/tsdf_fusion.ply', model/'mesh/tsdf_fusion_post.ply',
                 model/'mesh'/load(PROTOCOL)['mesh_postprocess']['final_mesh']):
        if path.is_file() and not path.is_symlink():
            retired.append(dict(path=str(path.relative_to(owned)),bytes=path.stat().st_size))
            path.unlink()
    if retired:
        save(owned/'.internal/retired_meshes.json',retired)


def scene_run(scene, checked, output, env, resume):
    from scripts.data_checks import stage_scene
    owned = output / scene['dataset'] / scene['name']
    if owned.is_symlink():
        raise RuntimeError('Output scene directory must not be a symlink')
    if owned.exists() and any(owned.iterdir()) and not (owned/'.internal/identity.json').is_file():
        raise RuntimeError('Refusing to adopt a nonempty output directory without a run identity')
    owned.mkdir(parents=True, exist_ok=True)
    internal = owned / '.internal'
    internal.mkdir(exist_ok=True)
    model, stage = owned / 'model', internal / 'input'
    model.mkdir(exist_ok=True)
    identity = dict(scene={k:str(v) if isinstance(v, Path) else v for k,v in scene.items()},
                    method_sha256=sha(ROOT / 'configs/method.json'), input_check=checked,
                    seed_sha256=sha(scene['seed_ply']), alignment_sha256=sha(scene['alignment']))
    identity['indoor_protocol_sha256'] = sha(PROTOCOL)
    if (ROOT/'MANIFEST.json').is_file():
        identity['source_manifest_sha256'] = sha(ROOT/'MANIFEST.json')
    identity_path = internal / 'identity.json'
    if identity_path.exists():
        if not resume:
            raise RuntimeError('Existing run; explicitly pass --resume: ' + scene['key'])
        if load(identity_path) != identity:
            raise RuntimeError('Config/data identity changed; use a NEW output directory')
    else:
        save(identity_path, identity)
    stage_scene(scene, checked, stage)
    done = internal / 'complete.json'
    final_cp = model / 'chkpnt30000.pth'
    if done.exists():
        receipt = load(done)
        if sha(owned / 'mesh.ply') != receipt['mesh_sha256'] or sha(owned / 'metrics.json') != receipt['metrics_sha256']:
            raise RuntimeError('Previously published files changed')
        if sha(final_cp) != receipt['checkpoint_sha256']:
            raise RuntimeError('Final checkpoint changed after completion')
        retire_temporary_meshes(owned)
        return load(owned / 'metrics.json')
    trained = internal / 'train.done.json'
    ply = model / 'point_cloud/iteration_30000/point_cloud.ply'
    if not trained.exists():
        checkpoint = None
        if resume:
            candidates = sorted((p for p in model.glob('chkpnt*.pth') if p.stem[6:].isdigit()),
                                key=lambda p:int(p.stem[6:]), reverse=True)
            for candidate in candidates:
                try:
                    iteration = validate_checkpoint(candidate)
                    if iteration == 30000 and ply.exists():
                        save(trained, dict(checkpoint_sha256=sha(candidate), iteration=iteration))
                        break
                    if iteration < 30000:
                        checkpoint = candidate
                        break
                except (ValueError, RuntimeError, EOFError, pickle.UnpicklingError):
                    continue
            if candidates and checkpoint is None and not trained.exists():
                raise RuntimeError('No complete resumable checkpoint; refusing to overwrite a partial training run')
        if not trained.exists():
            run_stage('train', train_command(scene, stage, model, checkpoint), internal, env, 8)
            if validate_checkpoint(final_cp) != 30000 or not ply.is_file():
                raise RuntimeError('Training did not persist a complete 30000-step model')
            save(trained, dict(checkpoint_sha256=sha(final_cp), iteration=30000,
                              resume_is_not_bitwise_continuation=bool(checkpoint)))
    elif sha(final_cp) != load(trained)['checkpoint_sha256']:
        raise RuntimeError('Final checkpoint changed after validation')
    rendered = internal / 'render.done.json'
    protocol = load(PROTOCOL)
    native = model / 'mesh' / protocol['mesh_postprocess']['final_mesh']
    if not rendered.exists():
        tsdf = protocol['TSDF']
        run_stage('render_and_mesh', [sys.executable, INDOOR_BACKEND/'runtime.py', 'render', '-m', model,
                  '--iteration', '30000', '--eval', '--max_depth', str(tsdf['max_depth_reconstruction_units']),
                  '--voxel_size', str(tsdf['voxel_size_reconstruction_units']),
                  '--num_cluster', str(protocol['mesh_postprocess']['keep_clusters'])], internal, env, 8)
        render_dir = model / 'test/ours_30000/renders'
        if sorted(p.stem for p in render_dir.glob('*.png')) != checked['test_views']:
            raise RuntimeError('Test renders do not match the held-out split')
        if not native.is_file() or native.stat().st_size < 100:
            raise RuntimeError('Repaired mesh is missing or empty')
        save(rendered, dict(repaired_sha256=sha(native), test_views=len(checked['test_views'])))
    elif sha(native) != load(rendered)['repaired_sha256']:
        raise RuntimeError('Repaired mesh changed after extraction')

    run_stage('repaired_metrics', [sys.executable, ROOT/'scripts/finalize_scene.py', '--model', model], internal, env, 4)
    from scripts.finalize_scene import assemble_metrics
    result = assemble_metrics(scene['key'], load(model/'quality_metrics_repaired.json'), checked['test_views'])
    public_mesh = owned / 'mesh.ply'
    if not public_mesh.exists():
        os.link(native, public_mesh)
    if sha(public_mesh) != load(rendered)['repaired_sha256']:
        raise RuntimeError('Published mesh differs from the evaluated repaired mesh')
    save(owned / 'metrics.json', result)
    save(done, dict(mesh_sha256=sha(public_mesh), metrics_sha256=sha(owned/'metrics.json'),
                    checkpoint_sha256=sha(final_cp), status='complete'))
    # Only owned temporary meshes are removed, after publication is verified.
    retire_temporary_meshes(owned)
    print('[PNFSurf] Complete: ' + scene['key'] + '; temporary meshes retired; final mesh/checkpoint/renders retained.', flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--plan', action='store_true', help='Print paths and stages without installing or training')
    mode.add_argument('--check', action='store_true', help='Check environment and CUDA kernels; optionally validate configured data')
    mode.add_argument('--cpu-check', action='store_true', help='Run CPU tests; explicitly does NOT validate CUDA/training')
    parser.add_argument('--resume', action='store_true', help='Resume only the same output/config/data identity')
    args = parser.parse_args()
    os.environ.update(environment())
    if args.cpu_check:
        from scripts.validate_package import validate
        print(json.dumps(validate(), indent=2))
        return
    from scripts.data_checks import load_config, validate_scene
    if args.config:
        output, scenes = load_config(args.config)
    elif not args.check:
        parser.error('--config is required (see configs/scenes.example.json)')
    if args.plan:
        limit = load(PROTOCOL)['mesh_postprocess']['keep_clusters']
        print(json.dumps(dict(output=str(output), scenes=[s['key'] for s in scenes],
              stages=['environment_and_data_checks','train_from_zero_30000','all_test_render_and_TSDF',
                      f'repair_top{limit}','evaluate_published_mesh','publish'],
              added_densification=False, hole_insertion=False, explicit_plane_constraints=False,
              bootstrap_density_control=True, no_existing_checkpoint_required=True), indent=2))
        return
    from scripts.validate_package import source_checks
    source_checks()
    from scripts.preflight import check_environment
    print('[PNFSurf] Checking environment and executing CUDA kernel self-tests...', flush=True)
    print(json.dumps(check_environment(), indent=2))
    if not args.config:
        return
    checked = [validate_scene(s) for s in scenes]
    if args.check:
        print(json.dumps(dict(data_checks=checked), indent=2))
        return
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another pipeline owns this output directory')
        try:
            results = []
            for scene, info in zip(scenes, checked):
                save(output/'status.json', dict(state='running', scene=scene['key'], completed=len(results), total=len(scenes)))
                results.append(scene_run(scene, info, output, environment(), args.resume))
            means = {}
            for dataset in sorted({s['dataset'] for s in scenes}):
                group = [r for r in results if r['scene'].startswith(dataset+'/')]
                means[dataset] = {f:math.fsum(r['combined'][f]['value'] for r in group)/len(group) for f in FIELDS}
            save(output/'metrics.json', dict(status='complete', scene_count=len(results), scenes=results,
                                            dataset_means=means, cross_experiment_selection=False))
            save(output/'status.json', dict(state='complete', completed=len(results), total=len(scenes)))
        except BaseException as exc:
            save(output/'status.json', dict(state='failed_or_interrupted', error=str(exc),
                                            recovery='Inspect logs, fix the reported issue, then rerun the same command with --resume'))
            raise


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, ValueError, FileNotFoundError) as error:
        print('PNFSurf stopped: ' + str(error), file=sys.stderr)
        sys.exit(2)
