#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ ${1:-} == --help ]]; then
  echo 'Usage: [PNFSURF_INIT_BOOTSTRAP_PYTHON=python3.10] bash setup_initialization.sh'
  echo 'Creates an isolated .da3_venv for DA3 inference; preserves the training environment.'
  exit 0
fi
initializer_bootstrap=${PNFSURF_INIT_BOOTSTRAP_PYTHON:-${PNFSURF_PYTHON:-python3.10}}
"$initializer_bootstrap" -c 'import sys; assert sys.version_info[:2] == (3,10), "Use Python 3.10 for the pinned initialization environment"'
if [[ ! -x .da3_venv/bin/python ]]; then "$initializer_bootstrap" -m venv .da3_venv; fi
initializer_python="$PWD/.da3_venv/bin/python"
"$initializer_python" -m pip install 'pip==24.2' 'setuptools==75.1.0' 'wheel==0.44.0'
"$initializer_python" -m pip install 'torch==2.7.1+cu118' 'torchvision==0.22.1+cu118' --index-url https://download.pytorch.org/whl/cu118
"$initializer_python" -m pip install -r requirements-initialization.txt
"$initializer_python" -m pip check
"$initializer_python" initialize.py --source . --output ../prepared_placeholder --check
touch .da3_venv/.pnfsurf_init_ready
echo 'DA3 initialization environment ready. The PNFSurf runner acquires model weights when needed.'
