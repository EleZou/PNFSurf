"""CPU regression suite and privacy/source checks, with explicit GPU coverage."""
import ast
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def source_checks():
    manifest = ROOT / 'MANIFEST.json'
    inventory = json.loads(manifest.read_text())['files_sha256'] if manifest.is_file() else None
    release = ROOT.parents[1]
    release_manifest = release / 'SHA256SUMS'
    if inventory is None and release_manifest.is_file():
        prefix = ROOT.relative_to(release).as_posix() + '/'
        entries = (line.split('  ', 1) for line in release_manifest.read_text().splitlines())
        inventory = {name[len(prefix):]: value for value, name in entries if name.startswith(prefix)}
    if inventory is not None:
        for name in inventory:
            if Path(name).is_absolute() or '..' in Path(name).parts:
                raise AssertionError('Unsafe manifest path')
        paths = [ROOT/name for name in inventory] + ([manifest] if manifest.is_file() else [])
    else:
        paths = [p for p in ROOT.rglob('*') if p.is_file() and not any(
            part in ('.venv','.cache','__pycache__','outputs','.pytest_cache','.git','build')
            for part in p.relative_to(ROOT).parts)]
    files = sorted(p for p in paths if p.suffix=='.py')
    required_cuda = ['pnf_graph_acceleration.cu', 'pnf_knn_gpu.cu', 'pnf_observation_ops.cu',
                     'pnf_refresh_fused.cu', 'pnf_render_batch.cu', 'pnf_render_cached.cu',
                     'pnf_render_fused.cu', 'pnf_render_ops.cu', 'pnfsurf_radiance_acceleration.cu']
    included = {str(path.relative_to(ROOT)) for path in paths}
    for name in required_cuda:
        if not (ROOT/name).is_file() or name not in included:
            raise AssertionError('Required CUDA source missing from distribution: ' + name)
    for path in files:
        ast.parse(path.read_text(), filename=str(path.relative_to(ROOT)))
    for name in ('train.py','projective_field.py','arguments/__init__.py','scene/gaussian_model.py','pnf_acceleration.py'):
        text = (ROOT / name).read_text()
        for forbidden in ('pnfsurf_growth', 'pnfsurf_surface_repair', 'pnfsurf_plane_', 'SurfaceRepair', 'GrowthController'):
            if forbidden in text:
                raise AssertionError('Removed method branch remains: ' + name + ': ' + forbidden)
    for name in ('pnfsurf_growth.py','pnfsurf_surface_repair.py','pnfsurf_surface_evidence.py'):
        if (ROOT / name).exists():
            raise AssertionError('Removed module remains: ' + name)
    recipe = json.loads((ROOT / 'configs/method.json').read_text())
    from argparse import ArgumentParser
    from arguments import OptimizationParams
    parser = ArgumentParser()
    OptimizationParams(parser)
    unsupported = set(recipe['training']) - {action.dest for action in parser._actions}
    if unsupported:
        raise AssertionError('Unsupported recipe settings: ' + repr(unsupported))
    for name in ('run.sh','setup.sh','initialize.sh','setup_initialization.sh'):
        subprocess.run(['bash','-n',str(ROOT/name)],check=True)
    # Preserve third-party copyright/contact notices required by licenses, but
    # reject workstation paths, private endpoint URLs and credentials.
    patterns = [r'/(?:root|home|Users)/', r'/DATA\w*/', r'https?://[^/\s]+:[^/@\s]+@',
                r'[?&]_xsrf=', r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----']
    checked = 0
    for path in paths:
        content = path.read_bytes()
        if b'\0' in content:
            raise AssertionError('Unexpected binary in source distribution: '+str(path.relative_to(ROOT)))
        text = content.decode('utf-8',errors='replace')
        for pattern in patterns:
            if re.search(pattern, text):
                raise AssertionError('Privacy/portability check failed: ' + str(path.relative_to(ROOT)))
        checked += 1
    verified = 0
    if inventory is not None:
        for name, digest in inventory.items():
            if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != digest:
                raise AssertionError('Distribution integrity mismatch: ' + name)
            verified += 1
    return dict(python_files_parsed=len(files), privacy_scanned_files=checked,
                removed_branches_absent=True, recipe_parameters_valid=True,
                shell_syntax=True, manifest_files_verified=verified,
                upstream_license_notices_intentionally_preserved=True)


def validate():
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / 'tests'))
    import torch
    torch.set_num_threads(8)
    records = [dict(name='source_and_privacy', **source_checks())]
    from test_pnf_rendering import unit_tests
    records.append(dict(name='field_objective_cpu_float64', result=unit_tests('cpu',torch.float64)))
    for module in ('test_pnf_image_temporal','test_pnf_image_certified',
                   'test_pnf_local_preconditioned','test_pnf_exact_local_preconditioned'):
        records.append(dict(name=module, result=importlib.import_module(module).check('cpu')))
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(name)
                               for name in ['test_distribution', 'test_initialization', 'test_ambisur_integration'])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise RuntimeError('Distribution regression tests failed')
    return dict(cpu_validation_passed=True, gpu_available=torch.cuda.is_available(),
                gpu_validation='NOT_RUN: use --check with an NVIDIA GPU',
                full_30000_step_training='NOT_RUN', tests_run=result.testsRun,
                numerical_checks=records)


if __name__ == '__main__':
    print(json.dumps(validate(),indent=2))
