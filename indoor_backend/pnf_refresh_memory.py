"""Conservative cache/workspace planning; no observation or model reduction."""
import os
from pathlib import Path

MIB = 2 ** 20
GIB = 2 ** 30


def enabled():
    return os.environ.get('PNFSURF_RUN_LOWMEM_REFRESH', '0') == '1'


def workspace_plan(nodes, views, graph_k=16):
    if nodes < 0 or views < 0 or graph_k < 0:
        raise ValueError('Negative scene dimensions')
    # Full FP32 depth and boolean visibility; no quantization/bit packing.
    visibility_bytes = nodes * views * 5
    # Budget allows overlap with a consumer-owned previous table, graph
    # buffers, several field tensors and a2GiB raster/sort safety margin.
    # This is a resource heuristic, NOT a proof of a global memory bound.
    graph_field_bytes = nodes * (graph_k * 48 + 512)
    required = 2 * visibility_bytes + graph_field_bytes + 2 * GIB
    return dict(nodes=nodes, views=views, graph_k=graph_k,
                visibility_bytes=visibility_bytes,
                graph_and_field_workspace_bytes=graph_field_bytes,
                estimated_workspace_bytes=required,
                reserve_bytes=max(10 * GIB, required),
                resource_estimate_not_guaranteed_peak=True)


def cache_cap_mb():
    cap = int(os.environ.get('PNFSURF_RUN_IMAGE_CACHE_MAX_MB', '16384'))
    if cap < 0:
        raise ValueError('Image cache cap must be nonnegative')
    return min(20480, cap)


def cache_budget_mb(free_bytes, total_bytes, reusable_bytes, nodes, views, graph_k=16):
    plan = workspace_plan(nodes, views, graph_k)
    reserve = max(plan['reserve_bytes'], int(total_bytes * .25))
    return min(cache_cap_mb(), max(0, (free_bytes + max(0, reusable_bytes) - reserve) // MIB))


def checkpoint_due(iteration, explicit_iterations):
    if iteration in explicit_iterations:
        return True
    interval = int(os.environ.get('PNFSURF_RUN_RECOVERY_CHECKPOINT_EVERY', '0'))
    if interval < 0:
        raise ValueError('Checkpoint interval must be nonnegative')
    return bool(interval and iteration % interval == 0)


def retire_recovery_checkpoints(model_path, iteration, explicit_iterations):
    """Keep two most recent recovery files, plus explicitly requested checkpoints.

    Called only after a new checkpoint and its appearance weights were saved.
    Never traverse symlinks, remove directories or touch unrelated filenames.
    """
    root = Path(model_path)
    candidates = sorted((p for p in root.glob('chkpnt*.pth')
                         if p.stem[6:].isdigit() and not p.is_symlink()
                         and int(p.stem[6:]) <= iteration),
                        key=lambda p:int(p.stem[6:]),reverse=True)
    keep = set(explicit_iterations) | {int(p.stem[6:]) for p in candidates[:2]}
    removed = []
    for path in candidates:
        step = int(path.stem[6:])
        if step not in keep:
            path.unlink()
            removed.append(path.name)
            appearance = root/'app_model'/('iteration_'+str(step))/'app.pth'
            if appearance.is_file() and not appearance.is_symlink():
                appearance.unlink()
    return removed
