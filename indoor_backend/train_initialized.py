#!/usr/bin/env python3
"""Train PNFSurf directly from a scene produced by initialize.py."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--method-config', type=Path, default=ROOT / 'configs/method.json')
    parser.add_argument('--resolution', type=int, default=2)
    parser.add_argument('--ncc-scale', type=float, default=.5)
    parser.add_argument('--data-device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--plan', action='store_true')
    args = parser.parse_args()
    scene, output = args.scene.resolve(), args.output.resolve()
    if scene == output or scene in output.parents or output in scene.parents:
        parser.error('Scene and training output must be disjoint')
    metadata = json.loads((scene / 'initialization.json').read_text())
    from scripts.initialization_io import sha
    receipt_path = scene / '.initialization/complete.json'
    if not receipt_path.is_file():
        parser.error('Initialization has no completion receipt; finish initialization first')
    receipt = json.loads(receipt_path.read_text())
    for name, digest in receipt['files_sha256'].items():
        if Path(name).is_absolute() or '..' in Path(name).parts or sha(scene / name) != digest:
            parser.error('Prepared initialization changed: ' + name)
    if sha(scene / 'seed.ply') != metadata['seed_sha256']:
        parser.error('Initialization point cloud changed')
    command = [sys.executable, str(ROOT / 'train.py'), '--method_config', str(args.method_config.resolve()),
        '-s', str(scene), '-m', str(output), '--resolution', str(args.resolution), '--ncc_scale', str(args.ncc_scale),
        '--data_device', args.data_device, '--ambi_prior', '--ambi_prior_seed', '--ambi_prior_full_seed',
        '--ambi_prior_ply', str(scene / 'seed.ply'), '--ambi_prior_scale', str(metadata['prior_depth_scale']),
        '--test_iterations', '30000', '--save_iterations', '30000', '--checkpoint_iterations', '30000']
    if metadata.get('seed_mode') == 'da3_only' or metadata.get('da3_only', False):
        if metadata['base_points'] != 0 or metadata['seed_points'] != metadata['prior_points']:
            parser.error('DA3-only seed metadata contains COLMAP initialization points')
        command.append('--ambi_prior_da3_only')
    if args.checkpoint:
        command.extend(['--start_checkpoint', str(args.checkpoint.resolve())])
    if args.plan:
        print(json.dumps(dict(argv=command, initialization_points=metadata['seed_points']), indent=2))
        return
    if output.exists() and any(output.iterdir()) and not args.checkpoint:
        parser.error('Output is nonempty; use a new output or an explicit trusted --checkpoint')
    env = dict(os.environ)
    env.update(json.loads(args.method_config.read_text())['runtime_environment'])
    env.update(PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1',
               PYTHONPATH=str(ROOT), PATH=str(Path(sys.executable).parent) + os.pathsep + env.get('PATH', ''))
    env.pop('PNFSURF_RUN_RUNTIME_PROBE_STOP', None)
    env.pop('PNFSURF_RUN_MEMORY_PROBE_STEPS', None)
    subprocess.run(command, cwd=ROOT, env=env, check=True)


if __name__ == '__main__':
    main()
