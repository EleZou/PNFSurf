"""Fail early on unavailable tools, CUDA, missing kernels or bad metric weights."""
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]


def check_environment(gpu=True, image_metrics=True):
    if sys.platform != 'linux' or not ((3,8) <= sys.version_info[:2] <= (3,10)):
        raise RuntimeError('Supported reference environment: Linux x86-64 and Python 3.8-3.10')
    import torch
    result = dict(python='.'.join(map(str, sys.version_info[:3])), torch=torch.__version__,
                  cuda_runtime=torch.version.cuda, gpu_available=torch.cuda.is_available())
    required = ('numpy', 'scipy', 'PIL', 'plyfile', 'trimesh', 'cv2', 'open3d', 'torchvision', 'triton')
    for name in required:
        importlib.import_module(name)
    if not shutil.which('g++'):
        raise RuntimeError('g++ is required for mesh extraction postprocessing')
    if gpu and not shutil.which('ninja'):
        raise RuntimeError('ninja must be on PATH for CUDA JIT; use run.sh/setup.sh with the configured interpreter')
    if gpu:
        if not torch.cuda.is_available():
            raise RuntimeError('No accessible NVIDIA CUDA GPU. CPU validation is not a training/GPU validation.')
        if torch.version.cuda != '11.8' or torch.__version__.split('+')[0] != '2.0.0':
            raise RuntimeError('Use the pinned torch 2.0.0+cu118 environment from setup.sh')
        nvcc = shutil.which('nvcc')
        if not nvcc and os.environ.get('CUDA_HOME'):
            nvcc = str(Path(os.environ['CUDA_HOME']) / 'bin/nvcc')
        if not nvcc:
            raise RuntimeError('Missing nvcc: runtime/JIT acceleration needs the full CUDA 11.8 toolkit')
        version = subprocess.check_output([nvcc, '--version'], text=True)
        if 'release 11.8' not in version:
            raise RuntimeError('CUDA toolkit/runtime mismatch: expected nvcc 11.8')
        for name in ('diff_plane_rasterization._C', 'simple_knn._C'):
            importlib.import_module(name)
        from scripts.gpu_smoke import check as raster_check
        result['actual_rasterizer_smoke'] = raster_check()
        from projective_field import ProjectiveSurfaceField
        from pnf_acceleration import require_verified_acceleration
        method = json.loads((ROOT / 'configs/method.json').read_text())
        with tempfile.TemporaryDirectory(prefix='pnfsurf_gpu_check_') as tmp:
            report = require_verified_acceleration(ProjectiveSurfaceField(SimpleNamespace(**method['training'])), tmp)
            result['gpu_operators_passed'] = report['preflight_passed']
        # Exercise the fused radiance and replay image-gradient kernels as well.
        sys.path.insert(0, str(ROOT / 'tests'))
        from test_pnf_image_gpu import exact_tests
        result['exact_image_kernel_checks'] = exact_tests()
        if image_metrics:
            from scripts.download_weights import main as download_weights
            download_weights()
            from evaluate_quality import _build_lpips_vgg
            metric = _build_lpips_vgg(torch.device('cuda'))
            del metric
            torch.cuda.empty_cache()
            result['metric_weights_loaded'] = True
    else:
        result['gpu_validation'] = 'NOT_RUN'
    return result
