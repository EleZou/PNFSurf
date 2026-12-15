"""Bounded-memory, atomic Gaussian PLY serialization; no numerical changes."""
import os
from pathlib import Path
import sys
import tempfile

import numpy as np


def write_gaussian_ply(model, path, chunk_points=65536):
    """Write the legacy binary float32 schema without per-point Python objects.

    Slice tensors BEFORE any contiguous conversion/CPU transfer. Temporary host
    buffers scale with chunk_points, not the Gaussian count. As in the legacy
    GaussianModel.save_ply, all points are written and normals are zero.
    """
    if not isinstance(chunk_points, int) or chunk_points <= 0:
        raise ValueError('chunk_points must be a positive integer')
    path = Path(path)
    if path.is_symlink():
        raise ValueError('Refusing to replace a symlink')
    path.parent.mkdir(parents=True, exist_ok=True)
    names = model.construct_list_of_attributes()
    count = int(model._xyz.shape[0])
    tensors = (model._xyz, model._features_dc, model._features_rest,
               model._opacity, model._scaling, model._rotation)
    if any(int(tensor.shape[0]) != count for tensor in tensors):
        raise ValueError('Gaussian attribute lengths differ')
    if len(set(names)) != len(names) or any(not name or any(c.isspace() for c in name) for name in names):
        raise ValueError('Invalid PLY attribute schema')
    dtype = np.dtype([(name, 'f4') for name in names])
    header = ('ply\nformat binary_' + sys.byteorder + '_endian 1.0\n'
              'element vertex ' + str(count) + '\n' +
              ''.join('property float ' + name + '\n' for name in names) +
              'end_header\n').encode('ascii')
    descriptor, temporary_name = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=str(path.parent))
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(header)
            for start in range(0, count, chunk_points):
                stop = min(start + chunk_points, count)
                records = np.empty(stop - start, dtype=dtype)
                matrix = records.view(np.float32).reshape(stop - start, len(names))
                matrix[:, 3:6] = 0
                column = 0
                for index, tensor in enumerate(tensors):
                    block = tensor[start:stop].detach()
                    if index in (1, 2):
                        block = block.transpose(1, 2).flatten(start_dim=1)
                    values = block.contiguous().cpu().numpy()
                    width = int(values.shape[1])
                    if index == 1:
                        column = 6
                    matrix[:, column:column + width] = values
                    column += width
                    del block, values
                if column != len(names):
                    raise ValueError('Gaussian attribute schema width mismatch')
                records.tofile(stream)
                del records, matrix
            stream.flush()
            os.fsync(stream.fileno())
        if temporary.stat().st_size != len(header) + count * dtype.itemsize:
            raise IOError('Incomplete Gaussian PLY write')
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
