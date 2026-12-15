"""Process entry points for COLMAP preparation and official Mip360 RGB metrics."""
import argparse
from pathlib import Path
import runpy
import sys

from scripts.initialization_io import save, sha
from suite.colmap_only import prepare_colmap_only

ROOT = Path(__file__).resolve().parent


def mip_metrics(model, split):
    import json
    from runtime import render_mip360

    heldout = json.loads(split.read_text())["test"]
    render_mip360(model)
    renders = model / "test/ours_30000"
    for folder in ("gt", "renders"):
        if {p.stem for p in (renders / folder).glob("*.png")} != set(heldout):
            raise ValueError("The official Mip360 test images differ from the held-out split")
    evaluator = ROOT / "suite/reference_mip360/metrics.py"
    hashes = json.loads((ROOT / "suite/reference_mip360_hashes.json").read_text())
    if sha(evaluator) != hashes["metrics.py"]:
        raise ValueError("Modified official Mip360 evaluator")
    sys.argv = [str(evaluator), "-m", str(model)]
    runpy.run_path(str(evaluator), run_name="__main__")
    stats = json.loads((model / "results.json").read_text())["ours_30000"]
    if set(stats) != {"PSNR", "SSIM", "LPIPS"}:
        raise ValueError("Incomplete official Mip360 metrics")
    save(model / "final_rgb_metrics.json", stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("colmap", "mip_metrics"))
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.stage == "colmap":
        prepare_colmap_only(args.source, args.output)
    else:
        mip_metrics(args.source, args.output)


if __name__ == "__main__":
    main()
