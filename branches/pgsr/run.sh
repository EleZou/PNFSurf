#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ -n ${PNFSURF_PYTHON:-} ]]; then
  package_python=$PNFSURF_PYTHON
elif [[ -x .venv/bin/python && -f .venv/.pnfsurf_ready ]]; then
  package_python="$PWD/.venv/bin/python"
elif [[ " $* " == *' --help '* || " $* " == *' --plan '* || " $* " == *' --cpu-check '* ]]; then
  package_python=python3
else
  bash setup.sh
  package_python="$PWD/.venv/bin/python"
fi
if [[ -x /usr/local/cuda-11.8/bin/nvcc ]]; then
  export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-11.8}
  export PATH="$CUDA_HOME/bin:$PATH"
fi
export PYTHONDONTWRITEBYTECODE=1
exec "$package_python" run.py "$@"
