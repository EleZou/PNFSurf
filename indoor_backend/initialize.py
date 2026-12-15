#!/usr/bin/env python3
"""Generate calibrated PNFSurf priors and COLMAP+DA3 initialization by default."""
import argparse
import json
from pathlib import Path


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--source', type=Path, required=True, help='COLMAP scene with images/ and sparse/ or sparse/0/')
    result.add_argument('--output', type=Path, required=True, help='New owned output directory; input stays read-only')
    result.add_argument('--split', choices=['input', 'all', 'holdout'], default='input',
                        help='input: use split.json or every eighth held out; all: train every view')
    result.add_argument('--max-points', type=int, default=500000, help='Maximum DA3 initialization points')
    result.add_argument('--seed-mode', choices=['da3_only','merged'], default='merged',
                        help='da3_only: initialize only DA3 Gaussians; merged: explicitly prepend COLMAP points')
    result.add_argument('--chunk-size', type=int, default=64, help='Training views per DA3 block, plus one common anchor')
    result.add_argument('--colmap-point-filter', choices=['quality', 'none'], default='quality',
                        help='quality: error<=2 and >=3 training observations; none: retain every finite COLMAP point')
    result.add_argument('--preserve-input-pixels', action='store_true',
                        help='Keep official Mip360 undistorted RGB and principal points unchanged')
    result.add_argument('--seed', type=int, default=42)
    result.add_argument('--confidence-percentile', type=float, default=20.)
    result.add_argument('--model-path', type=Path, help='Local directory containing config.json and model.safetensors')
    result.add_argument('--model-repo', default='depth-anything/DA3NESTED-GIANT-LARGE')
    result.add_argument('--model-revision', default='8615eefb62f2db4f8d6ebaa59160086981672829')
    result.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    result.add_argument('--run-colmap', action='store_true', help='Build calibration from source/images/ with COLMAP first')
    result.add_argument('--colmap-command', default='colmap')
    result.add_argument('--resume', action='store_true', help='Resume only unchanged inputs/options in owned output')
    result.add_argument('--plan', action='store_true', help='Print stages without importing inference dependencies')
    result.add_argument('--check', action='store_true', help='Check inference environment without processing data')
    return result


def main():
    args = parser().parse_args()
    if args.plan:
        print(json.dumps(dict(source=str(args.source), output=str(args.output), split=args.split,
            max_DA3_points=args.max_points, seed_mode=args.seed_mode, chunk_size=args.chunk_size, masks=False, GT_required=False,
            stages=(['COLMAP_features_matching_mapping_undistortion'] if args.run_colmap else []) + [
                'validate_and_stage_COLMAP', 'COLMAP_points_' + args.colmap_point_filter, 'COLMAP_conditioned_DA3',
                'calibrate_depth_from_training_sparse_observations', 'global_confidence_filter',
                'deterministic_DA3_sampling', 'export_DA3_only' if args.seed_mode=='da3_only' else 'concatenate_COLMAP_prefix_and_DA3', 'verify_and_export']), indent=2))
        return
    from scripts.initialization import check_environment, prepare
    if args.check:
        print(json.dumps(check_environment(args.device), indent=2))
    else:
        print(json.dumps(prepare(args), indent=2))


if __name__ == '__main__':
    main()
