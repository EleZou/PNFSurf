"""Remove small edge-connected mesh fragments without changing retained records."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def clean_file(source, output, minimum_faces=50, scratch=None):
    source, output = Path(source).resolve(), Path(output).absolute()
    if source == output:
        raise ValueError('Source mesh must be preserved')
    if int(minimum_faces) < 1:
        raise ValueError('minimum_faces must be positive')
    output.parent.mkdir(parents=True, exist_ok=True)
    code = ROOT / 'mesh_remove_floaters.cpp'
    scratch = Path(scratch or output.parent / 'scratch')
    build = scratch / 'build'
    build.mkdir(parents=True, exist_ok=True)
    binary = build / ('remove_floaters_' + sha(code)[:16])
    if not binary.exists():
        temporary = binary.with_suffix('.partial')
        subprocess.run(['g++', '-O3', '-std=c++17', str(code), '-o', str(temporary)], check=True)
        temporary.replace(binary)
    identity = dict(source=str(source), source_sha256=sha(source),
                    minimum_faces=int(minimum_faces), implementation_sha256=sha(code))
    receipt = output.with_suffix('.cleanup.json')
    if receipt.exists() and output.exists():
        previous = json.loads(receipt.read_text())
        if previous['identity'] != identity or sha(output) != previous['output_sha256']:
            raise ValueError('Floater cleanup identity changed')
        return previous
    if output.exists():
        raise ValueError('Unverified cleanup output already exists: ' + str(output))
    scratch.mkdir(parents=True, exist_ok=True)
    # Three undirected edge records per triangle; temporary runs are retired
    # before writing the final PLY. Source files are always read-only.
    with source.open('rb') as stream:
        while True:
            line = stream.readline()
            if not line:
                raise ValueError('Incomplete PLY header')
            if line.startswith(b'element face '):
                faces = int(line.split()[2])
            if line.strip() == b'end_header':
                break
    if shutil.disk_usage(scratch).free < faces * 48 + 512 * 1024**2:
        raise RuntimeError('Insufficient scratch space for lossless component sorting')
    if shutil.disk_usage(output.parent).free < source.stat().st_size + 1024**3:
        raise RuntimeError('Insufficient output reserve for floater cleanup')
    with tempfile.TemporaryDirectory(prefix='mesh_edges_', dir=scratch) as work:
        subprocess.run([str(binary), str(source), str(output), work, str(minimum_faces)], check=True)
    stats = json.loads(Path(str(output) + '.json').read_text())
    if stats['input_faces'] == stats['output_faces'] and stats['input_vertices'] == stats['output_vertices']:
        # All input vertex/face records were verified by the native worker.
        # Equal geometry needs no second copy of a potentially gigabyte mesh.
        output.unlink()
        try:
            os.link(source, output)
        except OSError:
            shutil.copyfile(source, output)
    result = dict(identity=identity, output=str(output), output_sha256=sha(output),
                  statistics=stats, source_preserved=True, retained_vertex_records_byte_exact=True,
                  retained_faces_byte_exact_after_index_remap=True,
                  smoothing=False, decimation=False, GT_access=False)
    save(receipt, result)
    return result
