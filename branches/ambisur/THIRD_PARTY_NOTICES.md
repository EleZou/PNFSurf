# Third-party notices

The package-wide component inventory is in `../../THIRD_PARTY_NOTICES.md`. It maps the SSIM implementation to the Evan Su MIT notice and the PlanarGS evaluation code to its NICE-SLAM ancestry.

- PGSR-derived training, camera and rendering infrastructure: `LICENSE.md` and
  the original notices retained in source files; research/non-commercial restrictions apply.
- Gaussian-splatting / Inria / MPII rasterization and nearest-neighbor components:
  `submodules/diff-plane-rasterization/LICENSE.md` and `submodules/simple-knn/LICENSE.md`.
- GLM headers: `submodules/diff-plane-rasterization/third_party/glm/copying.txt`.
- PlanarGS-derived evaluation support: `licenses/PlanarGS_LICENSE`.
- LPIPS-PyTorch helper implementation: `licenses/LPIPS-PyTorch-LICENSE.txt`.
  Network initialization and metric weight loading have portability/cache changes.

- Depth Anything 3 inference source: `third_party/depth_anything_3/LICENSE`
  (Apache-2.0); upstream attribution, source notices and the content inventory
  are retained in that directory. The public model weights are downloaded
  separately and remain subject to the model distributor's terms.

GPU frameworks, PyTorch, torchvision, Triton, Open3D and other installed dependencies
remain under their respective licenses; their binaries are installed separately.
Dataset files, trained checkpoints and third-party model weights are not bundled.
This distribution does not grant commercial rights beyond what upstream licenses allow.
# AmbiSuR integration

This branch incorporates non-initialization rendering and regularization components
from AmbiSuR, official commit `88d64054f53e0eba9ce49198282edf4a67fc8ca8`:
<https://github.com/Fictionarry/AmbiSuR>. Its license is preserved at
`licenses/AmbiSuR_LICENSE.md`. Rasterizer changes relative to upstream comprise a
distinct Python/CUDA module name and 13 channels for PNFSurf tensors. The tensor dispatch wrapper builds as C++ and the device kernels build with NVCC.
AMR parameter isolation follows the paper explicitly rather than upstream's
per-slice `requires_grad_` assignments. Initialization remains PNFSurf's.
