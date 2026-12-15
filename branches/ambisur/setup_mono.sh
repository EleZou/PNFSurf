#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
mono_bootstrap=${PNFSURF_PYTHON:-python3.10}
"$mono_bootstrap" -c 'import sys; assert sys.version_info[:2] == (3, 10), "Use Python 3.10 for the DA2 environment"'
if [[ ! -x .mono_venv/bin/python ]]; then
  "$mono_bootstrap" -m venv .mono_venv
fi
mono_python="$PWD/.mono_venv/bin/python"
"$mono_python" -m pip install 'pip==24.2' 'setuptools==75.1.0' 'wheel==0.44.0'
"$mono_python" -m pip install 'torch==2.7.1+cu118' 'torchvision==0.22.1+cu118' --index-url https://download.pytorch.org/whl/cu118
"$mono_python" -m pip install -r requirements-mono.txt
"$mono_python" -m pip check
