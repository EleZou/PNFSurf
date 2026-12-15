#!/usr/bin/env bash
set -euo pipefail
bundle_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${PNFSURF_PYTHON:-python3}" "$bundle_dir/run.py" --dataset nerf_synthetic "$@"
