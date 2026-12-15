#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo 'Usage: bash scripts/setup_colmap.sh <install-dir> [CUDA architectures, e.g. 86 or "86;89"]' >&2
  exit 2
fi

prefix=$(realpath -m -- "$1")
cuda_dir=${CUDA_HOME:-/usr/local/cuda-11.8}
architectures=${2:-}
if [[ -z "$architectures" ]]; then
  architectures=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | tr -d '. ' | sort -u | paste -sd ';')
fi
if [[ ! "$architectures" =~ ^[0-9]+(\;[0-9]+)*$ ]]; then
  echo 'Supply the CUDA architecture for your GPU, such as 86 for an RTX 3090.' >&2
  exit 2
fi
if ! "$cuda_dir/bin/nvcc" --version | grep -q 'release 11.8'; then
  echo 'Set CUDA_HOME to a CUDA 11.8 Toolkit installation.' >&2
  exit 2
fi

revision=3c39e6a411ddf365ac30df4bda87e9e8bc451436
source_sha256=a3d787094af69655f4f3413fc70029e43f6bcf9717bc6d9b668c8ea2f7599b30
build_dir=$(mktemp -d)
trap 'rm -rf -- "$build_dir"' EXIT
curl --fail --location --retry 2 --output "$build_dir/source.tar.gz" \
  "https://codeload.github.com/colmap/colmap/tar.gz/$revision"
printf '%s  %s\n' "$source_sha256" "$build_dir/source.tar.gz" | sha256sum -c -
mkdir "$build_dir/source"
tar -xzf "$build_dir/source.tar.gz" -C "$build_dir/source" --strip-components=1

cmake -S "$build_dir/source" -B "$build_dir/build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix" \
  -DCMAKE_CUDA_COMPILER="$cuda_dir/bin/nvcc" -DCUDAToolkit_ROOT="$cuda_dir" \
  -DCMAKE_CUDA_ARCHITECTURES="$architectures" -DCUDA_ENABLED=ON \
  -DGUI_ENABLED=OFF -DOPENGL_ENABLED=OFF -DCGAL_ENABLED=OFF -DIPO_ENABLED=OFF
cmake --build "$build_dir/build" --parallel "${PNFSURF_BUILD_JOBS:-4}"
cmake --install "$build_dir/build"
export LD_LIBRARY_PATH="$cuda_dir/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$prefix/bin/colmap" -h | sed -n '1,4p'
