# Third-party software in PNFSurf

Paths are relative to the release root. This index identifies the terms for incorporated code and the sources used to prepare NeRF-Synthetic evaluation meshes. Separately downloaded datasets, pretrained weights and libraries carry their distributors' terms.

## Training, rendering and evaluation

| Component and files | Source, scope and license |
| --- | --- |
| PGSR training and camera code in `branches/pgsr/`, `branches/ambisur/` and `indoor_backend/` | `zju3dv/PGSR`. The Zhejiang University 3D Vision Group research and non-commercial license is in `branches/pgsr/LICENSE.md`. Gaussian Splatting-derived files retain Inria notices. The Gaussian Splatting license is in `branches/pgsr/submodules/diff-plane-rasterization/LICENSE.md`. |
| AmbiSuR training, rendering, metric priors and Mono integration | `Fictionarry/AmbiSuR`, revision `88d64054f53e0eba9ce49198282edf4a67fc8ca8`. Covers the corresponding code in `branches/ambisur/`, `indoor_backend/` and the three pinned reference files in `indoor_backend/suite/reference_mip360/`. See `branches/ambisur/licenses/AmbiSuR_LICENSE.md` and `indoor_backend/suite/reference_mip360_hashes.json`. |
| Rasterization, simple-knn and GLM | Both branch `submodules/` trees carry Gaussian Splatting license texts. The AmbiSuR extension has its own `branches/ambisur/submodules/diff-plane-rasterization-pnfsurf-ambisur/LICENSE.md`. The compact indoor observation rasterizer carries `indoor_backend/submodules/pnfsurf-observation-compact/LICENSE.md`. GLM headers are covered by `third_party/glm/copying.txt` in each standard rasterizer. |
| Depth Anything 3 and included DINOv2 code | Both `branches/*/third_party/depth_anything_3/` directories contain the Apache-2.0 text in `LICENSE` and a source and file inventory in `ORIGIN.json`. DINOv2 files retain their Meta notices. Depth Anything V2 Mono inference uses a separately installed dependency and separately acquired weights. |
| LPIPS-PyTorch | `branches/*/lpipsPyTorch/` and `indoor_backend/lpipsPyTorch/`. Sou Uchida's BSD-2-Clause text is in `branches/pgsr/licenses/LPIPS-PyTorch-LICENSE.txt`. The evaluator adds local loading and caching for metric weights. |
| SSIM utilities | Evan Su's MIT license, the four applicable files and source revisions are documented below. |
| Indoor surface evaluation | The three `evaluation_backend/` trees use PlanarGS evaluation and camera culling. The PlanarGS MIT license is in `branches/pgsr/licenses/PlanarGS_LICENSE`. The NICE-SLAM ancestry of `eval_recon.py` is documented below. |
| Tanks and Temples | `mesh_pipeline/vendor/tnt/` contains the AmbiSuR port of the evaluation toolkit by Arno Knapitsch, Jaesik Park, Qian-Yi Zhou and Vladlen Koltun. The MIT text is retained in `mesh_pipeline/vendor/tnt/evaluation.py`. The cluster filtering in `mesh_pipeline/vendor/tnt_clusters.py` comes from the AmbiSuR mesh extractor and retains its source header. See `mesh_pipeline/vendor/README.md`. |
| DTU | `vendor/dtu/` includes AmbiSuR extraction and evaluation code, the 2D Gaussian Splatting DTU protocol and DTUeval-python-derived evaluation. See `vendor/dtu/LICENSE.md`, `licenses/2DGS-LICENSE.md`, `licenses/DTUeval-python-MIT.txt` (Jingyang Zhang, 2021) and `vendor/dtu/DTU_EVAL_NOTICE.md`. The DTUeval-python license was verified at revision `45b4fecbe02e8333f6653c6b655c3160eb8404a4`. `vendor/dtu_prepare/` supplies the camera, observation-mask and input adapters. |
| NeRF-Synthetic | `vendor/synthetic/references/occupancy_networks_eval.py` is the Occupancy Networks reference evaluator. Its MIT notice is in `vendor/synthetic/references/occupancy_networks_LICENSE.md`. `vendor/synthetic/` calls the evaluation functions and implements surface sampling. `vendor/synthetic_prepare/` prepares posed images, sparse inputs and depth priors. |

## NeRF-Synthetic evaluation meshes

The runner downloads six HFS OBJ exports, two NeRF Blender scenes and the official Blender 2.82a conversion tool. The scene assets retain their original model terms, including CC BY for drums, CC BY-NC for lego and CC BY-SA for ship. Each model's artist and original source are recorded in the included credit file. [Model credits](assets/nerf_synthetic_GT/ATTRIBUTION.txt) · [Source archives and verification](DATASETS.md#nerf-synthetic-reference-meshes) · [NeRF-Synthetic dataset credits](https://huggingface.co/datasets/pablovela5620/nerf-synthetic-mirror/blob/23e7eaa65ff836405329c7b6b4a34afaeb3a70e2/README.txt)

## Evan Su's pytorch-ssim

The scoped functions are `gaussian`, `create_window`, `ssim` and `_ssim`. The spatial SSIM variants in these files also use the same local statistics. The copyright notice and full MIT terms are in `licenses/pytorch-ssim-MIT.txt`.

| Files | Direct source |
| --- | --- |
| `branches/pgsr/utils/loss_utils.py`, `branches/ambisur/utils/loss_utils.py`, `indoor_backend/utils/loss_utils.py` | Each complete file matches `zju3dv/PGSR` at `de24f1a38b350387e8d8fe381b2cd70c1ae946e7`, path `utils/loss_utils.py`. |
| `indoor_backend/suite/reference_mip360/utils/loss_utils.py` | The complete file matches `Fictionarry/AmbiSuR` at `88d64054f53e0eba9ce49198282edf4a67fc8ca8`, path `utils/loss_utils.py`. |

The matching upstream implementation is `Po-Hsun-Su/pytorch-ssim`, file `pytorch_ssim/__init__.py` at its last code change `881d210fba3fc9af9d67787db11ae29b8f118268`. The Gaussian, window and internal SSIM functions match its Python syntax trees. The wrapper uses `img1.size(-3)` for channel lookup. The package vendors this implementation through the two direct sources. The exact historical checkout used by their authors is undocumented. Upstream's `LICENSE.txt` states MIT. The copyright line “Evan Su, 2017” is recorded in the upstream-derived Gaussian Splatting notices. The supplied license combines that attribution with the full standard MIT terms.

## NICE-SLAM and PlanarGS

`cvg/nice-slam` provides the sampling-distance functions in `src/tools/eval_recon.py`. The file at revision `7af15cc33729aa5a8ca052908d96f495e34ab34c` matches the file at its original release commit `645b53af3dc95b4b348de70e759943f7228a61ca`. PlanarGS's `eval_recon.py` explicitly attributes this source. The reference PlanarGS file was checked at `SJTU-ViSYS-team/PlanarGS` revision `c9dd1f5e4797f0804e35ff2651a051a3f247e476`.

The adaptation covers `branches/pgsr/evaluation_backend/eval_recon.py`, `branches/ambisur/evaluation_backend/eval_recon.py` and `indoor_backend/evaluation_backend/eval_recon.py`. The resulting evaluator uses nearest-neighbor accuracy, completion and threshold coverage with scene alignment, camera-frustum and region cropping. Local changes include an explicit input mesh, seeded sampling and control of metric and aligned-mesh outputs. Each adapted file carries a modification notice.

`licenses/NICE-SLAM-Apache-2.0.txt` is the complete upstream license, including the named 2022 copyright holders. The inspected NICE-SLAM revision provides its attribution in that file and has no separate NOTICE file. PlanarGS's own MIT terms are included alongside the branch licenses above.
