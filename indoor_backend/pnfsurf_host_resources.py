"""Exact single-load evidence and working-set protection; no CPU restrictions."""
import os
from pathlib import Path
import signal
import subprocess

GIB = 2 ** 30


def load_view_priors(data):
    # NpzFile.__getitem__ decompresses a WHOLE member on every call. Indexing
    # inside the loop retains a different full backing array for every view.
    # Materialize each member once; nonoverlapping row views keep exact dtype,
    # strides and values, with O(V*H*W), not O(V**2*H*W), retained storage.
    names = data['view_names']
    arrays = {key: data['view_' + name] for key, name in
              [('depth', 'depth'), ('valid', 'valid'), ('intrinsic', 'intrinsic'), ('w2c', 'w2c')]}
    if any(len(array) != len(names) for array in arrays.values()):
        raise ValueError('Evidence view arrays have mismatched lengths')
    if len(set(map(str, names))) != len(names):
        raise ValueError('Evidence view names are not unique')
    return {str(name): {key: array[i] for key, array in arrays.items()} for i, name in enumerate(names)}


def prior_storage_bytes(priors):
    roots = {}
    for prior in priors.values():
        for array in prior.values():
            while hasattr(getattr(array, 'base', None), 'nbytes'):
                array = array.base
            roots[id(array)] = array.nbytes
    return sum(roots.values())


def memory_snapshot(root=Path('/sys/fs/cgroup')):
    root = Path(root)
    try:
        raw = (root / 'memory.max').read_text().strip()
        if raw == 'max':
            return dict(available=False, reason='no_finite_cgroup_v2_limit')
        limit = int(raw)
        used = int((root / 'memory.current').read_text())
    except (FileNotFoundError, PermissionError, ValueError):
        return dict(available=False, reason='cgroup_v2_memory_unavailable')
    # Both active and inactive clean file cache are reclaimable. Sequential
    # checkpoint/input IO can leave tens of GiB on active_file after all Python
    # workers exit. Retain dirty/writeback, shared memory and mapped-file bytes
    # conservatively; only subtract the remaining clean unmapped cache.
    inactive_file = 0
    reclaimable_file = 0
    try:
        counters = dict(line.split() for line in (root / 'memory.stat').read_text().splitlines())
        inactive_file = min(used, max(0, int(counters.get('inactive_file', 0))))
        if 'file' in counters:
            protected=sum(max(0,int(counters.get(k,0))) for k in
                          ['shmem','file_dirty','file_writeback','file_mapped'])
            reclaimable_file=min(used,max(0,int(counters['file'])-protected))
        else:
            reclaimable_file=inactive_file
    except (FileNotFoundError, PermissionError, ValueError):
        pass  # Missing detail fails conservatively: count all charged memory.
    working_set = max(0, used - reclaimable_file)
    threshold = min(int(.80 * limit), max(int(.50 * limit), limit - 8 * GIB))
    return dict(available=True, used_bytes=used, limit_bytes=limit,
                inactive_file_bytes=inactive_file, reclaimable_clean_file_bytes=reclaimable_file,
                working_set_bytes=working_set,
                threshold_bytes=threshold, exceeded=working_set >= threshold,
                policy='cgroup_current_minus_clean_unmapped_file_v2')


def terminate_owned_stage(child, timeout=3):
    """Only terminate a stage launched as its own session by the queue."""
    if child.poll() is not None:
        return
    if os.getpgid(child.pid) != child.pid:
        raise RuntimeError('Refusing to signal a stage without an isolated process group')
    os.killpg(child.pid, signal.SIGTERM)
    try:
        child.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)
        child.wait(timeout=timeout)
