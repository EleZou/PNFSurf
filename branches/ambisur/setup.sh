#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ ${1:-} == --help ]]; then
  echo 'Usage: [PNFSURF_PYTHON=python3.10] [CUDA_HOME=/path/to/cuda-11.8] bash setup.sh'
  echo 'Creates a local .venv using Python 3.10, CUDA 11.8, a C++ compiler, and an NVIDIA GPU.'
  exit 0
fi
bootstrap_python=${PNFSURF_PYTHON:-python3.10}
"$bootstrap_python" -c 'import sys; assert sys.version_info[:2] == (3,10), "Use Python 3.10"'
command -v g++ >/dev/null || { echo 'Missing g++ (Ubuntu: sudo apt-get install build-essential)' >&2; exit 2; }
command -v ninja >/dev/null || { echo 'Install Ninja (Ubuntu package: ninja-build).' >&2; exit 2; }
if [[ -z ${CUDA_HOME:-} && -x /usr/local/cuda-11.8/bin/nvcc ]]; then
  export CUDA_HOME=/usr/local/cuda-11.8
fi
if [[ -n ${CUDA_HOME:-} ]]; then
  export PATH="$CUDA_HOME/bin:$PATH"
fi
command -v nvcc >/dev/null || { echo 'Install CUDA Toolkit 11.8 and set CUDA_HOME.' >&2; exit 2; }
nvcc --version | grep -q 'release 11.8' || { echo 'This pinned build requires CUDA toolkit 11.8.' >&2; exit 2; }
if [[ ! -x .venv/bin/python ]]; then "$bootstrap_python" -m venv .venv; fi
package_python="$PWD/.venv/bin/python"
export PATH="$PWD/.venv/bin:$PATH"
"$package_python" -m pip install 'pip==24.2' 'setuptools==75.1.0' 'wheel==0.44.0'
"$package_python" -m pip install 'torch==2.0.0+cu118' 'torchvision==0.15.1+cu118' --index-url https://download.pytorch.org/whl/cu118
"$package_python" -m pip install -r requirements.txt
"$package_python" -c 'import torch; assert torch.cuda.is_available(), "NVIDIA GPU is not accessible; check driver/container GPU passthrough"'
export MAX_JOBS=${MAX_JOBS:-1}
export CFLAGS="${CFLAGS:-} -g0 -O1"
"$package_python" -m pip install --no-build-isolation --no-deps ./submodules/diff-plane-rasterization ./submodules/simple-knn ./submodules/diff-plane-rasterization-pnfsurf-ambisur
"$package_python" -m pip check
"$package_python" -c 'from scripts.preflight import check_environment; check_environment(image_metrics=False)'
touch .venv/.pnfsurf_ready
echo 'PNFSurf environment and GPU operator checks completed.'
