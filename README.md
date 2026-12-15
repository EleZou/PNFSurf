# PNFSurf

Run the commands from the extracted `PNFSurf` directory.

## Setup

Use Linux x86-64, Python 3.10, CUDA Toolkit 11.8 and an NVIDIA GPU with at least 24 GB of memory. On Ubuntu 22.04, install the dependencies and build both backbones.

```bash
sudo apt-get update
sudo apt-get install -y python3.10-dev python3.10-venv build-essential ninja-build \
  curl ca-certificates xz-utils libgl1 libglib2.0-0 libgomp1 libc++1 \
  libx11-6 libxi6 libxxf86vm1 libxfixes3 libxrender1
export PNFSURF_PYTHON=python3.10
bash branches/pgsr/setup.sh
bash branches/ambisur/setup.sh
bash branches/ambisur/setup_initialization.sh
```

For DTU and NeRF-Synthetic, put CUDA-enabled COLMAP 3.9 on `PATH`. Run the extra setup commands for the datasets you use.

```bash
# DTU evaluation
python3.10 -m venv .dtu_eval_venv
.dtu_eval_venv/bin/python -m pip install -r requirements-dtu-eval.txt

# Mip-NeRF 360 with AmbiSuR
bash branches/ambisur/setup_mono.sh
```

## Prepare the data

```bash
export PNFSURF_DATA_DIR="$PWD/pnfsurf_cache"
```

- Replica, ScanNet++, MuSHRoom and DTU download their inputs on the first run.
- NeRF-Synthetic downloads the images and camera poses. Run `bash run_nerf_synthetic.sh --prepare-gt` to fetch public sources and verify all eight evaluation meshes. The first run needs internet access and downloads about 752 MB. Later runs reuse the verified meshes. [Mesh files and sources](DATASETS.md#nerf-synthetic-reference-meshes)
- Place the calibrated Tanks and Temples scenes in `$PNFSURF_DATA_DIR/datasets/tnt/` and the Mip-NeRF 360 scenes in `$PNFSURF_DATA_DIR/datasets/mip360/`. See `DATASETS.md` for data sources and directory layouts.

## Training settings

The dataset scripts train for 30,000 iterations. Starting at iteration 15,000, both backbones update the field at every step with 16 candidate neighbors. The axis and tangent weights increase linearly to 0.05 and 0.01 over 5,000 updates. The depth-normal and cross-view weights stay at 0.10 and 0.05.

For the original release settings, see commit `312180d`. The revised recipes retain the original stopping criterion and data preparation, including COLMAP initialization and the AmbiSuR DA2 depth branch on Mip-NeRF 360.

## Run a dataset

Choose one command. Each runs both backbones on all configured scenes, exports the meshes and computes the metrics. Add `--plan` to preview the run.

```bash
bash run_replica.sh
bash run_scannetpp.sh
bash run_mushroom.sh
bash run_dtu.sh --output ./runs --paper-metrics
bash run_nerf_synthetic.sh --output ./runs --paper-metrics
bash run_tnt.sh
bash run_mip360.sh
```

Each scene writes `mesh.ply` and `metrics.json` to `runs/<dataset>/PNFSurf/<backbone>/<scene>/`. The two commands with `--paper-metrics` also write `paper_metrics.json` in each scene's output directory.

DTU reports CD (mm), mean training-view PSNR (dB), and elapsed training time (h). `Time_h` is null for an externally supplied model. NeRF-Synthetic reports L1 CD × 100, normal consistency (%), and mean held-out test-view PSNR (dB). Both PSNR values use the 30,000-iteration model.
