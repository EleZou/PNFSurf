#!/usr/bin/env python3
"""Evaluate rendered-image and reconstructed-mesh quality for a PGSR run.

The image metrics are computed against the rendered ground-truth images and
the mesh metrics reuse PlanarGS' ``eval_recon.py`` implementation.  The
script intentionally does not modify the dataset: when the GT mesh and
alignment file are outside the scene directory, a temporary symlinked scene
is created for the PlanarGS evaluator.

Example:
    python evaluate_quality.py \
        -s data/PlanarGS_dataset/replica/room0 \
        -m output/replica_room0 \
        --render_split test \
        --planargs_root evaluation_backend
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import urllib.request
from collections import OrderedDict
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _sorted_images(directory: Path) -> Dict[str, Path]:
    if not directory.is_dir():
        return {}
    return {
        path.name: path
        for path in sorted(directory.iterdir())
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    }


def _resolve_render_dirs(
    model_path: Path,
    source_path: Path,
    split: str,
    method: Optional[str],
) -> Tuple[Path, Path, str]:
    """Find a non-empty render/GT pair, preferring test over train in auto."""
    split_candidates = [split] if split != "auto" else ["test", "train"]
    for split_name in split_candidates:
        split_dir = model_path / split_name
        if not split_dir.is_dir():
            continue
        method_dirs = [split_dir / method] if method else sorted(
            path for path in split_dir.iterdir() if path.is_dir()
        )
        for method_dir in method_dirs:
            if not method_dir.is_dir():
                continue
            render_dir = method_dir / "renders"
            if not render_dir.is_dir() or not _sorted_images(render_dir):
                continue
            gt_dir = method_dir / "gt"
            if not _sorted_images(gt_dir):
                # A manually copied render directory can still be evaluated
                # directly against the source images.
                gt_dir = source_path / "images"
            if _sorted_images(gt_dir):
                return render_dir, gt_dir, f"{split_name}/{method_dir.name}"
    raise FileNotFoundError(
        f"No non-empty render/GT pair found below {model_path}. "
        "Run render.py first or pass a directory containing renders and gt."
    )


def _to_tensor(path: Path, device: torch.device) -> torch.Tensor:
    image = Image.open(path).convert("RGB")
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous().unsqueeze(0).to(device)


def _build_lpips_vgg(device: torch.device) -> torch.nn.Module:
    """Build LPIPS VGG from a local cache or a bounded network download.

    The original helper uses ``torch.hub.load_state_dict_from_url`` without a
    request timeout.  A transient GitHub outage would otherwise leave the
    whole quality evaluation blocked indefinitely.
    """
    from lpipsPyTorch.modules.networks import LinLayers, get_network

    network = get_network("vgg")
    cache_path = (
        Path(torch.hub.get_dir()) / "checkpoints" / "lpips-vgg-v0.1.pth"
    )
    state_bytes = cache_path.read_bytes() if cache_path.is_file() else None
    urls = ["https://raw.githubusercontent.com/richzhang/PerceptualSimilarity/master/lpips/weights/v0.1/vgg.pth"]
    errors = []
    if state_bytes is None:
        for url in urls:
            try:
                request = urllib.request.Request(
                    url, headers={"User-Agent": "PNFSurf-evaluator/1.0"}
                )
                with urllib.request.urlopen(request, timeout=30) as response:
                    candidate = response.read()
                if len(candidate) < 1000:
                    raise RuntimeError(
                        f"downloaded file is unexpectedly small ({len(candidate)} bytes)"
                    )
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_bytes(candidate)
                state_bytes = candidate
                break
            except Exception as exc:
                errors.append(f"{url}: {type(exc).__name__}: {exc}")
    if state_bytes is None:
        raise RuntimeError("LPIPS weights download failed: " + " | ".join(errors))
    old_state = torch.load(BytesIO(state_bytes), map_location="cpu")
    state = OrderedDict()
    for key, value in old_state.items():
        state[key.replace("lin", "").replace("model.", "")] = value

    linear = LinLayers(network.n_channels_list)
    linear.load_state_dict(state)

    class _LPIPS(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = network
            self.lin = linear

        def forward(self, x, y):
            feat_x, feat_y = self.net(x), self.net(y)
            diff = [(fx - fy) ** 2 for fx, fy in zip(feat_x, feat_y)]
            values = [layer(d).mean((2, 3), True) for d, layer in zip(diff, self.lin)]
            return torch.sum(torch.cat(values, 0), 0, True)

    return _LPIPS().to(device).eval()


def evaluate_render_quality(
    render_dir: Path,
    gt_dir: Path,
    device: torch.device,
    use_lpips: bool = True,
) -> Dict[str, object]:
    """Compute PSNR, SSIM and LPIPS for all matching rendered views."""
    from utils.image_utils import psnr
    from utils.loss_utils import ssim

    renders = _sorted_images(render_dir)
    gts = _sorted_images(gt_dir)
    names = sorted(set(renders) & set(gts))
    missing_gt = sorted(set(renders) - set(gts))
    missing_render = sorted(set(gts) - set(renders))
    if not names:
        raise RuntimeError(f"No matching image names between {render_dir} and {gt_dir}")
    if missing_gt or missing_render:
        print(
            f"Warning: evaluating {len(names)} matching views; "
            f"missing GT={len(missing_gt)}, missing renders={len(missing_render)}"
        )

    lpips_model = None
    lpips_error = None
    if use_lpips:
        try:
            lpips_model = _build_lpips_vgg(device)
        except Exception as exc:  # Keep PSNR/SSIM useful if weights are offline.
            lpips_error = f"{type(exc).__name__}: {exc}"
            print(f"Warning: LPIPS unavailable, continuing with PSNR/SSIM: {lpips_error}")

    psnr_values = []
    ssim_values = []
    lpips_values = []
    per_view = {}
    with torch.inference_mode():
        for name in tqdm(names, desc="Rendering quality"):
            render = _to_tensor(renders[name], device)
            gt = _to_tensor(gts[name], device)
            if render.shape != gt.shape:
                raise ValueError(
                    f"Image shape mismatch for {name}: render={tuple(render.shape)}, "
                    f"gt={tuple(gt.shape)}"
                )
            view_psnr = float(psnr(render, gt).mean().item())
            view_ssim = float(ssim(render, gt).item())
            psnr_values.append(view_psnr)
            ssim_values.append(view_ssim)
            view_metrics = {"PSNR": view_psnr, "SSIM": view_ssim}
            if lpips_model is not None:
                view_lpips = float(lpips_model(render, gt).mean().item())
                lpips_values.append(view_lpips)
                view_metrics["LPIPS"] = view_lpips
            per_view[name] = view_metrics

    metrics = {
        "split": str(render_dir.parent.parent.name),
        "method": str(render_dir.parent.name),
        "render_dir": str(render_dir),
        "gt_dir": str(gt_dir),
        "num_views": len(names),
        "PSNR": float(np.mean(psnr_values)),
        "SSIM": float(np.mean(ssim_values)),
        "LPIPS": float(np.mean(lpips_values)) if lpips_values else None,
        "per_view": per_view,
    }
    if lpips_error:
        metrics["LPIPS_error"] = lpips_error
    return metrics


def _default_gt_paths(source_path: Path) -> Tuple[Optional[Path], Optional[Path]]:
    """Resolve the bundled PlanarGS alignment assets when available."""
    script_root = Path(__file__).resolve().parent
    scene_name = source_path.name
    dataset_name = source_path.parent.name
    candidates = [
        source_path,
        script_root / "data" / "align_info" / dataset_name / scene_name,
    ]
    gt_mesh = next((path / "mesh.ply" for path in candidates if (path / "mesh.ply").is_file()), None)
    align = next(
        (path / "align_params.npz" for path in candidates if (path / "align_params.npz").is_file()),
        None,
    )
    return gt_mesh, align


def _stage_eval_scene(
    source_path: Path,
    gt_mesh: Path,
    align_params: Path,
) -> tempfile.TemporaryDirectory:
    """Create a symlink-only scene accepted by PlanarGS' eval_recon.py."""
    stage = tempfile.TemporaryDirectory(prefix="pgsr_eval_scene_")
    stage_path = Path(stage.name)
    for name in ("images", "sparse", "train_test_lists.json"):
        source = source_path / name
        if source.exists():
            os.symlink(source, stage_path / name)
    os.symlink(gt_mesh, stage_path / "mesh.ply")
    os.symlink(align_params, stage_path / "align_params.npz")
    return stage


def evaluate_surface_quality(
    source_path: Path,
    model_path: Path,
    gt_mesh: Path,
    align_params: Path,
    planargs_root: Path,
    mesh_sample: int,
    fscore_thresh: float,
    vis_dist: float,
    maskmesh_thresh: float,
    eval_seed: int,
    surface_mesh: Optional[Path] = None,
    save_surface_artifacts: bool = False,
    replace_surface_mesh: bool = True,
) -> Dict[str, object]:
    """Run the requested PlanarGS eval_recon.py implementation."""
    if not torch.cuda.is_available():
        raise RuntimeError("Surface evaluation requires CUDA because eval_recon.py culls meshes on GPU")
    recon_mesh = (surface_mesh or (model_path / "mesh" / "tsdf_fusion_repaired.ply")).resolve()
    if not recon_mesh.is_file():
        raise FileNotFoundError(f"Reconstructed mesh not found: {recon_mesh}")
    eval_recon_path = planargs_root / "eval_recon.py"
    if not eval_recon_path.is_file():
        raise FileNotFoundError(f"PlanarGS eval_recon.py not found: {eval_recon_path}")

    from evaluation_backend.eval_recon import evaluate_recon_metric
    from evaluation_backend.cull_mesh import PGSR_CORRECTED_CAMERA_CULL, PGSR_CAMERA_CULL_VERSION
    if not PGSR_CORRECTED_CAMERA_CULL:
        raise RuntimeError(
            "PlanarGS evaluator does not provide corrected camera culling "
            "(inverse alignment scale must be applied exactly once)."
        )

    stage = _stage_eval_scene(source_path, gt_mesh, align_params)
    # The default mesh stays in reconstruction coordinates for repeat evaluations.
    # The run scripts supply an explicit disposable copy for in-place alignment.
    corrected_mesh = recon_mesh if surface_mesh is not None else recon_mesh.with_name("tsdf_fusion_repaired_aligned.ply")
    corrected_tmp = corrected_mesh.with_name(
        # Keep a PLY suffix because Open3D selects its writer from the
        # filename extension. The leading dot still keeps this intermediate
        # artifact hidden from the normal mesh listing.
        f".{corrected_mesh.name}.corrected.{os.getpid()}.ply"
    )
    try:
        model = SimpleNamespace(
            source_path=str(Path(stage.name).resolve()),
            model_path=str(model_path.resolve()),
            eval=False,
        )
        prior = SimpleNamespace(
            maskmesh_thresh=maskmesh_thresh,
            mesh_sample=mesh_sample,
            fscore_thresh=fscore_thresh,
            vis_dist=vis_dist,
        )
        try:
            evaluate_recon_metric(
                model, prior,
                method="custom",
                custom_mesh_path=str(recon_mesh),
                random_seed=eval_seed,
                save_artifacts=save_surface_artifacts,
                corrected_mesh_path=str(corrected_tmp),
            )
        except BaseException:
            if corrected_tmp.exists():
                corrected_tmp.unlink()
            raise
        result_path = recon_mesh.parent / "mesh_eval" / "output.json"
    finally:
        stage.cleanup()

    if not result_path.is_file():
            if corrected_tmp.exists():
                corrected_tmp.unlink()
            raise RuntimeError(f"eval_recon.py did not produce {result_path}")
    if not corrected_tmp.is_file():
        raise RuntimeError(f"Corrected mesh was not saved: {corrected_tmp}")
    os.replace(corrected_tmp, corrected_mesh)
    with result_path.open() as handle:
        metrics = json.load(handle)
    metrics["recon_mesh"] = str(corrected_mesh.resolve())
    metrics["source_mesh"] = str(recon_mesh)
    metrics["gt_mesh"] = str(gt_mesh)
    metrics["align_params"] = str(align_params)
    metrics["mesh_sample"] = mesh_sample
    metrics["fscore_thresh_m"] = fscore_thresh
    metrics["eval_seed"] = int(eval_seed)
    metrics["camera_culling"] = PGSR_CAMERA_CULL_VERSION
    if not corrected_mesh.is_file():
        raise RuntimeError(f"Corrected mesh was not saved: {corrected_mesh}")
    metrics["corrected_mesh"] = str(corrected_mesh.resolve())
    metrics["mesh_replaced_in_place"] = corrected_mesh == recon_mesh
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-s", "--source_path", required=True, type=Path)
    parser.add_argument("-m", "--model_path", required=True, type=Path)
    parser.add_argument("--render_split", choices=("auto", "train", "test"), default="auto")
    parser.add_argument("--render_method", default=None)
    parser.add_argument("--gt_mesh", type=Path, default=None)
    parser.add_argument("--align_params", type=Path, default=None)
    parser.add_argument(
        "--planargs_root",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "PlanarGS",
        help="Directory containing the PlanarGS eval_recon.py",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--mesh_sample", type=int, default=200_000)
    parser.add_argument("--fscore_thresh", type=float, default=0.05)
    parser.add_argument("--vis_dist", type=float, default=0.05)
    parser.add_argument("--maskmesh_thresh", type=float, default=1.1)
    parser.add_argument("--eval_seed", type=int, default=0,
                        help="Deterministic seed for surface mesh sampling.")
    parser.add_argument("--surface_mesh", type=Path, default=None,
                        help="Explicit working mesh for in-place alignment. The default evaluates mesh/tsdf_fusion_repaired.ply.")
    parser.add_argument(
        "--replace_surface_mesh", action="store_true", default=True,
        help="Atomically replace the explicit input mesh with its corrected artifact (default).",
    )
    parser.add_argument("--output", type=Path, default=None,
                        help="Optional report path; defaults to model_path/quality_metrics.json.")
    parser.add_argument("--no_lpips", action="store_true", help="Skip LPIPS if weights are unavailable")
    parser.add_argument("--skip_render", action="store_true")
    parser.add_argument("--skip_surface", action="store_true")
    parser.add_argument(
        "--save_surface_artifacts", action="store_true",
        help="Persist aligned mask/GT/error meshes in addition to scalar metrics.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source_path = args.source_path.resolve()
    model_path = args.model_path.resolve()
    surface_mesh = args.surface_mesh.resolve() if args.surface_mesh is not None else None
    model_path.mkdir(parents=True, exist_ok=True)
    results: Dict[str, object] = {
        "source_path": str(source_path),
        "model_path": str(model_path),
    }
    errors = {}

    # A surface-only refresh must not discard render metrics that were already
    # computed for this experiment.  This keeps quality_metrics.json complete
    # while allowing mesh evaluation to be rerun with a corrected raw mesh.
    previous_report = model_path / "quality_metrics.json"
    if args.skip_render and previous_report.is_file():
        try:
            with previous_report.open() as handle:
                previous = json.load(handle)
            if isinstance(previous.get("render"), dict):
                results["render"] = previous["render"]
        except (OSError, json.JSONDecodeError) as exc:
            print(f"Warning: could not preserve previous render metrics: {exc}")

    if not args.skip_render:
        try:
            device = torch.device(args.device)
            render_dir, gt_dir, render_label = _resolve_render_dirs(
                model_path, source_path, args.render_split, args.render_method
            )
            render_metrics = evaluate_render_quality(
                render_dir, gt_dir, device, use_lpips=not args.no_lpips
            )
            render_metrics["label"] = render_label
            results["render"] = render_metrics
            print(
                "Rendering quality: "
                f"PSNR={render_metrics['PSNR']:.4f}, "
                f"SSIM={render_metrics['SSIM']:.4f}, "
                f"LPIPS={render_metrics['LPIPS']}"
            )
        except Exception as exc:
            errors["render"] = f"{type(exc).__name__}: {exc}"
            print(f"Rendering evaluation failed: {errors['render']}", file=sys.stderr)

    if not args.skip_surface:
        default_gt, default_align = _default_gt_paths(source_path)
        gt_mesh = (args.gt_mesh or default_gt).resolve() if (args.gt_mesh or default_gt) else None
        align_params = (
            (args.align_params or default_align).resolve()
            if (args.align_params or default_align)
            else None
        )
        if gt_mesh is None or align_params is None:
            errors["surface"] = (
                "GT mesh/alignment not found. Pass --gt_mesh and --align_params, "
                "or place them in the scene directory."
            )
            print(f"Surface evaluation failed: {errors['surface']}", file=sys.stderr)
        else:
            try:
                surface_metrics = evaluate_surface_quality(
                    source_path,
                    model_path,
                    gt_mesh,
                    align_params,
                    args.planargs_root.resolve(),
                    args.mesh_sample,
                    args.fscore_thresh,
                    args.vis_dist,
                    args.maskmesh_thresh,
                    args.eval_seed,
                    surface_mesh,
                    args.save_surface_artifacts,
                    args.replace_surface_mesh,
                )
                results["surface"] = surface_metrics
                print(
                    "Surface quality: "
                    f"Chamfer={surface_metrics['chamfer_distance']:.4f} cm, "
                    f"F-score={surface_metrics['fscore']:.4f}%, "
                    f"Normal={surface_metrics['normal_average']:.4f}%"
                )
            except Exception as exc:
                errors["surface"] = f"{type(exc).__name__}: {exc}"
                print(f"Surface evaluation failed: {errors['surface']}", file=sys.stderr)

    if errors:
        results["errors"] = errors
    output_path = args.output.resolve() if args.output is not None else model_path / "quality_metrics.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as handle:
        json.dump(results, handle, indent=2)
    print(f"Saved quality report: {output_path}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
