# Dataset acquisition

Run the commands below from the extracted `PNFSurf` directory with Python 3 and
`curl` installed. Follow the upstream terms for each dataset and model.
See the Setup section of `README.md` for training environment instructions.

## Automatic download

Use the same cache for all runs. Each command verifies the assets it downloads
and reuses a completed cache. For the indoor suite, DTU, and NeRF-Synthetic,
`--download-only` prepares the selected dataset inputs and fetches DA3 weights.
For TnT and Mip360, it checks the scenes you supplied and fetches the required
weights.

```bash
bash run_indoor.sh --download-only --data-dir ./pnfsurf_cache
bash run_indoor.sh --check-data --data-dir ./pnfsurf_cache
bash run_dtu.sh --download-only --data-dir ./pnfsurf_cache
bash run_nerf_synthetic.sh --download-only --data-dir ./pnfsurf_cache
```

To fetch one dataset or scene instead of the full indoor suite:

```bash
python3 run.py --dataset mushroom --scene coffee_room --download-only \
  --data-dir ./pnfsurf_cache
```

`--hf-endpoint` or `HF_ENDPOINT` can select a Hugging Face mirror. The runner
verifies downloads against the pinned sizes and SHA-256 hashes. To stage the
inputs offline, download them on a connected machine and transfer the cache intact.
Point `--data-dir` at that copy when running the reproduction. A fully offline
run also needs preinstalled dependencies and locally cached metric weights
(e.g., VGG16 and LPIPS-VGG for indoor evaluation). Use the manual overrides below
to reuse matching inputs already available on disk.

## Indoor: Replica, ScanNet++, and MuSHRoom

Use the PlanarGS preprocessed dataset and alignment release. The command below
selects the pinned revision. The runner takes RGB and registered COLMAP files
from `PlanarGS_dataset/` and the paired GT meshes and alignment from `align_info/`.
The 17 scenes require about 3.68 GB for these inputs, excluding DA3 and run files.

| Dataset selector | Included scenes |
| --- | --- |
| `replica` | `office0`–`office4`, `room0`–`room2` |
| `scannetpp` | `66c98f4a9b`, `88cf747085`, `8b5caf3398`, `b20a261fdf` |
| `mushroom` | `classroom`, `coffee_room`, `honka`, `kokko`, `vr_room` |

With the Hugging Face CLI (`hf`) installed, the public inputs can also be fetched
directly, independently of the reproduction runner:

```bash
hf download Isabellaxr/PlanarGS_dataset --repo-type dataset \
  --revision 0940b3ed938f3983088887d8b769df597eefc416 \
  --include 'PlanarGS_dataset/*/images/*' 'PlanarGS_dataset/*/sparse/*.bin' \
            'align_info/*/*/mesh.ply' 'align_info/*/*/align_params.npz' \
  --local-dir ./indoor_inputs
```

For manually downloaded files, keep the same relative paths, without renaming
images or changing the capitalization of their extensions:

```text
indoor_inputs/
  PlanarGS_dataset/<dataset>/<scene>/images/
  PlanarGS_dataset/<dataset>/<scene>/sparse/{cameras,images,points3D}.bin
  align_info/<dataset>/<scene>/{mesh.ply,align_params.npz}
```

Verify the local copy before using the same flags for training:

```bash
bash run_indoor.sh --check-data \
  --indoor-data ./indoor_inputs/PlanarGS_dataset \
  --indoor-gt ./indoor_inputs/align_info
```

This checks the file sizes, SHA-256 hashes, registered RGB views, and the
train/test split using `configs/indoor_assets.json` and
`configs/indoor_scenes.json`. Automatic downloads store the same relative trees
under `pnfsurf_cache/datasets/planargs_indoor/`. Neither pretrained Gaussians nor
precomputed depth priors are required; the runner constructs the initialization.

Use `run_replica.sh`, `run_scannetpp.sh`, or `run_mushroom.sh` to acquire or
verify just that dataset with the same options.

## DTU

Use the 2DGS-preprocessed DTU training archive specified by AmbiSuR. For
evaluation, use the official DTU `SampleSet.zip` and `Points.zip` archives.

The runner selects scans 24, 37, 40, 55, 63, 65, 69, 83, 97, 105, 106, 110,
114, 118 and 122. It normally retrieves only the required evaluation ZIP
members via HTTP byte ranges.

Pass a local copy of the original training archive with `--dtu-archive`.
If byte-range access to the evaluation server is unavailable, place the two
official evaluation ZIP files in `pnfsurf_cache/downloads/`.

```bash
bash run_dtu.sh --download-only --data-dir ./pnfsurf_cache \
  --dtu-archive ./dtu.tar.gz
```

For already extracted inputs, use `--dtu-data ./DTU` (the directory containing
`scan24/`, etc.) and `--dtu-eval ./DTU_eval` (the directory containing
`ObsMask/` and `Points/stl/`). The pinned training archive and per-file
evaluation checksums are in `configs/assets.json`.

## NeRF-Synthetic

The image and camera archive is `nerf_synthetic.zip` from the Hugging Face
dataset `XayahHina/nerf_synthetic` at revision
`b7e3565dc1c788adb81624aff73b4a989e88b1f1`. The eight scenes are `chair`,
`drums`, `ficus`, `hotdog`, `lego`, `materials`, `mic`, and `ship`.
Pass a local copy of the archive with `--synthetic-zip`.

```bash
bash run_nerf_synthetic.sh --download-only --data-dir ./pnfsurf_cache \
  --synthetic-zip ./nerf_synthetic.zip
```

### NeRF-Synthetic reference meshes

From the extracted `PNFSurf` directory, this command downloads the public source files, converts them in their evaluation coordinates and verifies the eight meshes. It runs on a Linux x86-64 CPU with Python 3.10, curl, tar, xz-utils and the shared libraries in the README setup command.

```bash
bash run_nerf_synthetic.sh --prepare-gt --data-dir ./pnfsurf_cache
```

- Chair, ficus, lego, materials, mic and ship use the six OBJ exports shared by the HFS maintainers. The importer groups faces by material, follows the reference triangulation order and drops triangles with zero area. [HFS OBJ folder](https://drive.google.com/drive/folders/1hgbsUmtkjKbw8exLXF-DtcRWoVp6GQ_Y) · [HFS source note](https://github.com/yiqun-wang/HFS/issues/3#issuecomment-1382755757)
- Drums and hotdog use the NeRF Blender scenes in the public `blend_files_fixed.zip` archive. The runner fetches the official Blender 2.82a Linux x86-64 build, evaluates mesh instances and modifiers, and writes world-space triangle meshes. The export runs headlessly with embedded scene scripts disabled. The original model credits are bryanajones (drums, CC BY) and erickfree (hotdog, CC0). [Scene archive](https://drive.google.com/file/d/1NQu8ULQJzcilaiAR8WrNXmvg-lReABjI/view) · [Scene archive source](https://github.com/bmild/nerf/issues/198) · [Blender release and checksums](https://download.blender.org/release/Blender2.82/) · [Credits for all eight models](assets/nerf_synthetic_GT/ATTRIBUTION.txt)

The first full reference download is 751,602,762 bytes (about 752 MB). Add `--scene chair` or another scene name to prepare a subset. Source files and the Blender archive are cached in `downloads/nerf_synthetic_references/` under the selected data directory. For an offline run, copy the prepared `nerf_synthetic_GT/` tree to the other machine's data directory.

The source sizes and SHA-256 hashes are pinned in `configs/assets.json`. Each output must match the original PLY hash or the hash of its ordered float32 triangle corners. The latter permits different vertex indices for identical triangles. The command prints the SHA-256 of each installed `nerf_synthetic_GT/<scene>/mesh.ply` under `verified` and the matching hash type under `verification`. A verified cache is reused. The full run and `--download-only` also prepare the selected references.

```bash
bash run_nerf_synthetic.sh --data-dir ./pnfsurf_cache --output ./runs --paper-metrics
```

To use a local PLY directory, pass `--synthetic-gt /path/to/nerf_synthetic_GT` with one `<scene>/mesh.ply` per selected scene. To import local OBJ files, pass `--synthetic-obj` with a ZIP or directory containing one `<scene>.obj` or `<scene>/mesh.obj` per selected scene. Both overrides use the same reference checks.

## Model weights

The DA3 model is `depth-anything/DA3NESTED-GIANT-LARGE` at revision
`8615eefb62f2db4f8d6ebaa59160086981672829`. Place `config.json` and
`model.safetensors` (about 6.76 GB together) in one directory and pass
`--da3-model ./DA3NESTED-GIANT-LARGE`. The runner checks both files against
`configs/assets.json`.

Mip360 AmbiSuR uses `depth-anything/Depth-Anything-V2-Large-hf` at revision
`7581137eff8d4e94f6e796d3baea0e9fa79b22d2`. Place `config.json`,
`preprocessor_config.json`, and `model.safetensors` in one directory and pass
`--da2-model ./Depth-Anything-V2-Large-hf`. The runner checks these files
against `configs/da2_model.json`.

## Tanks and Temples and Mip-NeRF 360

For Barn, Caterpillar, Courthouse, Ignatius, Meetingroom, and Truck, obtain the
scene images, COLMAP camera logs, GT point clouds, crop files, and alignment
files from the official Tanks and Temples release. Follow AmbiSuR's
`scripts/preprocess/convert_tnt.py` workflow to obtain the processed images,
binary COLMAP files, and `transforms.json`.
Use the preprocessed Courthouse calibration listed in the AmbiSuR instructions.

For Mip360, download the original dataset and the extra-scenes archive and
combine their scene directories. The selected scenes are bicycle, bonsai,
counter, flowers, garden, kitchen, room, stump, and treehill. Keep the original
`images/` and `sparse/` directories. The runner selects the train and test views
and applies the documented resize.

Under the shared cache (`--data-dir` or `PNFSURF_DATA_DIR`), use this layout.

```text
datasets/tnt/<Scene>/images/
datasets/tnt/<Scene>/sparse/{cameras,images,points3D}.bin
datasets/tnt/<Scene>/transforms.json
datasets/tnt/<Scene>/<Scene>{.ply,.json,_trans.txt,_COLMAP_SfM.log}
datasets/mip360/<scene>/images/
datasets/mip360/<scene>/sparse/0/{cameras,images,points3D}.bin
```

Both loaders accept a binary model directly in `sparse/` or in `sparse/0/`.
They also find `data/tnt_outdoor` and `data/360_v2` beside the extracted
project directory.
Existing copies can be supplied directly.

```bash
bash run_tnt.sh --check-data --tnt-data /path/to/tnt
bash run_mip360.sh --check-data --mip360-data /path/to/360_v2
```

The runners obtain pinned DA3 weights for TnT and pinned DA2 weights for
Mip360 AmbiSuR. To reuse local weights, pass `--da3-model` or `--da2-model`.
With data in place, `--download-only` verifies the input layout and fetches
any required model weights.
