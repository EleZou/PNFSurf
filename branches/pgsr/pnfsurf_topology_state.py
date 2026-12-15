"""Synchronize PNF caches after the existing non-finite Gaussian cleanup."""
import json
from pathlib import Path
import torch


@torch.no_grad()
def remove_nonfinite_with_state(gaussians, field, iteration, model_path):
    before = len(gaussians.get_xyz)
    removed = gaussians.remove_nonfinite()
    if not removed:
        return 0
    gaussians._pnfsurf_graph_stale = True
    field._temporal_image_state = None
    field.prediction_previous = None
    field._topology_decision_key = None
    if hasattr(gaussians, '_study_pending_observations'):
        del gaussians._study_pending_observations
    with (Path(model_path) / 'nonfinite_cleanup.jsonl').open('a') as stream:
        stream.write(json.dumps(dict(iteration=int(iteration), before=before,
            after=len(gaussians.get_xyz), removed=removed, caches_invalidated=True,
            pruning_rule_changed=False)) + '\n')
    return removed
