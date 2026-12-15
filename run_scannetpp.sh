#!/usr/bin/env bash
set -euo pipefail
bundle_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONDONTWRITEBYTECODE=1
exec "${PNFSURF_PYTHON:-python3}" "$bundle_dir/run.py" --dataset scannetpp "$@"
