#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ -n ${PNFSURF_INIT_PYTHON:-} ]]; then
  initializer_python=$PNFSURF_INIT_PYTHON
elif [[ " $* " == *' --help '* || " $* " == *' --plan '* ]]; then
  initializer_python=python3
elif [[ -x .da3_venv/bin/python && -f .da3_venv/.pnfsurf_init_ready ]]; then
  initializer_python="$PWD/.da3_venv/bin/python"
else
  bash setup_initialization.sh
  initializer_python="$PWD/.da3_venv/bin/python"
fi
export PYTHONDONTWRITEBYTECODE=1
exec "$initializer_python" initialize.py "$@"
