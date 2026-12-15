"""Evaluate the repaired indoor mesh and the held-out RGB renders."""
import argparse
from pathlib import Path
import sys

RELEASE = Path(__file__).resolve().parents[3]
sys.path.append(str(RELEASE))
from indoor_backend.suite.repaired_metrics import (RENDER_FIELDS, evaluate_branch_model,
                                                  indoor_component_limit, scene_metrics)


def assemble_metrics(scene, report, test_views):
    values = scene_metrics(report, test_views)
    label = f'top{indoor_component_limit()}'
    combined = {key: dict(value=value, source='same_test_renders' if key in RENDER_FIELDS else f'repaired_{label}')
                for key, value in values.items()}
    return {
        'scene': scene,
        'method': 'PNFSurf_no_extra_growth_no_planes',
        'iteration': 30000,
        label: values,
        'combined': combined,
        'final_mesh': 'mesh.ply',
        'cross_experiment_selection': False,
        'ordinary_image_energy_is_approximated': True,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    evaluate_branch_model(parser.parse_args().model.resolve())
