"""Storage-only adaptations of the pinned TnT extractor for large scenes.

Keep the reference depth/filter/TSDF/postprocessing expressions. Rendered
FP32 depths are losslessly spooled instead of retaining and stacking them.
"""
import ast
import atexit
import copy
import ctypes
import gc
import json
import os
from pathlib import Path
import tempfile


class DepthSpool:
    def __init__(self, model_path, name, iteration):
        self.directory = tempfile.TemporaryDirectory(
            prefix='.tsdf-depths-'+name+'-'+str(iteration)+'-', dir=model_path)
        self.root = Path(self.directory.name)
        self.count = 0
        self.signature = None
        atexit.register(self.close)

    def append(self, tensor):
        import numpy as np
        array = tensor.detach().cpu().numpy()
        signature = (array.shape, array.dtype.str)
        if self.signature is not None and signature != self.signature:
            raise ValueError('Reference depth stack requires matching shapes and dtypes')
        self.signature = signature
        path = self.root/(str(self.count)+'.npy')
        with path.open('wb') as stream:
            np.save(stream, array, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
            self._drop_cache(stream)
        self.count += 1

    @staticmethod
    def _drop_cache(stream):
        if hasattr(os, 'posix_fadvise'):
            os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)

    def __getitem__(self, index):
        import numpy as np
        import torch
        if not 0 <= index < self.count:
            raise IndexError(index)
        with (self.root/(str(index)+'.npy')).open('rb') as stream:
            array = np.load(stream, allow_pickle=False)
            self._drop_cache(stream)
        return torch.from_numpy(array)

    def __len__(self):
        return self.count

    def seal(self):
        return self

    def close(self):
        self.directory.cleanup()


def memory_record(path, phase, index=None):
    from pnfsurf_host_resources import memory_snapshot
    from datetime import datetime, timezone
    row = dict(time=datetime.now(timezone.utc).isoformat(), phase=phase,
               index=index, **memory_snapshot())
    try:
        row['rss_kib'] = next(int(line.split()[1]) for line in
            Path('/proc/self/status').read_text().splitlines() if line.startswith('VmRSS:'))
    except (OSError, StopIteration):
        pass
    with Path(path).open('a') as stream:
        stream.write(json.dumps(row)+'\n')


def release_inputs(scene, gaussians):
    """All render passes have ended; release unused inputs before mesh allocation."""
    import torch
    for cameras in [scene.getTrainCameras(), scene.getTestCameras()]:
        for camera in cameras:
            for name in ['original_image', 'original_image_gray', 'mask', 'prior_depth', 'prior_conf']:
                if hasattr(camera, name):
                    setattr(camera, name, None)
    # PLY parameters are no longer needed after the training-view integration.
    for name, value in list(vars(gaussians).items()):
        if torch.is_tensor(value):
            setattr(gaussians, name, None)
    collect_unused_memory()
    torch.cuda.empty_cache()


def collect_unused_memory():
    gc.collect()
    # Open3D's freed voxel blocks can otherwise remain in glibc's arenas.
    # Reclaim unused heap pages without changing live TSDF/mesh allocations.
    libc = ctypes.CDLL(None)
    if hasattr(libc, 'malloc_trim'):
        libc.malloc_trim(0)


def evict_readonly_input_cache(memory_log):
    """Drop clean task input pages before allocating a large native TSDF."""
    if not hasattr(os, 'posix_fadvise'):
        return
    root = Path(__file__).resolve().parents[1]
    paths = [root/'models']
    count = 0
    size = 0
    for directory in paths:
        for path in directory.rglob('*'):
            if path.is_file() and not path.is_symlink():
                with path.open('rb') as stream:
                    os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                count += 1
                size += path.stat().st_size
    with Path(memory_log).open('a') as stream:
        from datetime import datetime, timezone
        stream.write(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(),
            phase='readonly_cache_eviction', files=count,
            bytes_advised=size, content_modified=False))+'\n')


def extraction_tree(source, filename):
    """Change only depth storage/lifetime; fail closed if reference code changes."""
    tree = ast.parse(source, filename=filename)
    counts = dict(spool=0, stack=0, close=0, release_inputs=0, release_volume=0, observe=0,
                  inplace_postprocess=0)
    for function in tree.body:
        if not isinstance(function, ast.FunctionDef):
            continue
        if function.name == 'post_process_mesh':
            for node in ast.walk(function):
                if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
                        and ast.unparse(node.value) == 'copy.deepcopy(mesh)'):
                    node.value = ast.Name(id='mesh', ctx=ast.Load())
                    counts['inplace_postprocess'] += 1
                if isinstance(node, ast.Call) and ast.unparse(node) == 'len(mesh.vertices)':
                    node.func = ast.Name(id='_raw_vertex_count_value', ctx=ast.Load())
                    node.args = []
            # The raw mesh has already been written; only this local copy is used next.
            function.body[0:0] = ast.parse(
                '_raw_vertex_count = len(mesh.vertices)\n'
                '_raw_vertex_count_value = lambda: _raw_vertex_count').body
        if function.name == 'render_set':
            for node in ast.walk(function):
                if isinstance(node, ast.Assign) and len(node.targets) == 1:
                    target = node.targets[0]
                    if isinstance(target, ast.Name) and target.id == 'depths_tsdf_fusion':
                        if isinstance(node.value, ast.List) and not node.value.elts:
                            node.value = ast.parse('_DepthSpool(model_path, name, iteration)', mode='eval').body
                            counts['spool'] += 1
                        elif isinstance(node.value, ast.Call) and ast.unparse(node.value.func) == 'torch.stack':
                            node.value = ast.parse('depths_tsdf_fusion.seal()', mode='eval').body
                            counts['stack'] += 1
                if isinstance(node, ast.For) and isinstance(node.iter, ast.Call):
                    text = ast.unparse(node.iter)
                    if 'Rendering progress' in text or 'TSDF Fusion progress' in text:
                        phase = 'render' if 'Rendering progress' in text else 'fusion'
                        node.body.extend(ast.parse(
                            f"if idx % 100 == 0: _memory_record('{phase}', idx)").body)
                        counts['observe'] += 1
            function.body.extend(ast.parse('depths_tsdf_fusion.close()').body)
            counts['close'] += 1
        if function.name == 'render_sets':
            for node in ast.walk(function):
                if isinstance(node, ast.If) and ast.unparse(node.test) == 'not skip_train':
                    body = []
                    for statement in node.body:
                        if (isinstance(statement, ast.Assign) and isinstance(statement.value, ast.Call)
                                and ast.unparse(statement.value.func) == 'volume.extract_triangle_mesh'):
                            body.extend(ast.parse("_release_inputs(scene, gaussians)\n_memory_record('before_mesh')").body)
                            counts['release_inputs'] += 1
                            body.append(statement)
                            body.extend(ast.parse("del volume\n_collect_unused_memory()\n_memory_record('volume_released')").body)
                            counts['release_volume'] += 1
                        else:
                            body.append(statement)
                    node.body = body
    expected = dict(spool=1, stack=1, close=1, release_inputs=1, release_volume=1, observe=2,
                    inplace_postprocess=1)
    if counts != expected:
        raise RuntimeError('Pinned extractor layout changed: '+str(counts))
    return ast.fix_missing_locations(tree), counts


def run_bounded(script, model, record, allow_test_views=False):
    import hashlib
    import scene
    from scene.cameras import Camera
    namespace = dict(__name__='__main__', __file__=str(script),
        _DepthSpool=DepthSpool, _release_inputs=release_inputs,
        _collect_unused_memory=collect_unused_memory)
    memory_log = model.parent/'.internal/mesh_memory.jsonl'
    namespace['_memory_record'] = lambda phase, index=None: memory_record(memory_log, phase, index)
    native_scene = scene.Scene
    native_camera_init = Camera.__init__

    def inference_camera(self, *args, **kwargs):
        # These priors are unused by the upstream extractor's final-PLY renderer.
        kwargs.update(prior_depth_path='', prior_conf_path='')
        native_camera_init(self, *args, **kwargs)

    def lazy_scene(args, *positional, **kwargs):
        options = copy.copy(args)
        options.preload_img = False
        memory_record(memory_log, 'before_scene')
        result = native_scene(options, *positional, **kwargs)
        if result.getTestCameras() and not allow_test_views:
            raise RuntimeError('This memory adapter is scoped to all-view training with an empty test set')
        gc.collect()
        memory_record(memory_log, 'scene_loaded')
        return result

    tree, transformations = extraction_tree(script.read_text(), str(script))
    data = json.loads(record.read_text())
    adapter = Path(__file__).read_bytes()
    digest = hashlib.sha256(adapter).hexdigest()
    snapshot = record.parent/'extraction_adapters'/(digest+'.py')
    snapshot.parent.mkdir(exist_ok=True)
    snapshot.write_bytes(adapter)
    data.update(storage_adapter='bounded_extraction.py', transformations=transformations,
        storage_adapter_sha256=digest, storage_adapter_snapshot=str(snapshot),
        all_views_preserved=True, depth_precision='lossless original FP32 NPY',
        image_loading='native preprocessing on demand', unused_initialization_priors_loaded=False,
        extraction_parameters_changed=False, memory_log=str(memory_log))
    record.write_text(json.dumps(data, indent=2)+'\n')
    scene.Scene = lazy_scene
    Camera.__init__ = inference_camera
    try:
        evict_readonly_input_cache(memory_log)
        print('[PNFSurf memory] lossless depth spool, lazy RGB, early TSDF release; all views/settings retained', flush=True)
        exec(compile(tree, str(script), 'exec'), namespace)
        memory_record(memory_log, 'complete')
    finally:
        scene.Scene = native_scene
        Camera.__init__ = native_camera_init
