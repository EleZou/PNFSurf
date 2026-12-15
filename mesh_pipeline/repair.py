"""GT-independent mesh cleanup with immutable raw inputs and per-file provenance."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import time


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024**2),b''):digest.update(block)
    return digest.hexdigest()


def save(path,value):
    path=Path(path);temporary=path.with_name(path.name+'.partial')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temporary.replace(path)


def repair_mesh(mesh,cluster_to_keep=None):
    """Remove invalid topology without moving valid vertices or consulting GT."""
    import numpy as np
    before=dict(vertices=len(mesh.vertices),triangles=len(mesh.triangles))
    if not before['vertices'] or not before['triangles']:
        raise ValueError('Cannot repair an empty mesh')
    indices=np.asarray(mesh.triangles)
    invalid_faces=((indices<0)|(indices>=before['vertices'])).any(axis=1)
    if invalid_faces.any():mesh.remove_triangles_by_mask(invalid_faces)
    finite=np.isfinite(np.asarray(mesh.vertices)).all(axis=1)
    invalid=int((~finite).sum())
    if invalid:mesh.remove_vertices_by_mask(~finite)
    mesh.remove_duplicated_vertices()
    mesh.remove_duplicated_triangles()
    mesh.remove_degenerate_triangles()
    # Repeated indices are covered above; also discard exactly zero-area faces.
    vertices=np.asarray(mesh.vertices);triangles=np.asarray(mesh.triangles)
    zero=np.zeros(len(triangles),dtype=bool)
    for begin in range(0,len(triangles),250000):
        points=vertices[triangles[begin:begin+250000]]
        cross=np.cross(points[:,1]-points[:,0],points[:,2]-points[:,0])
        zero[begin:begin+len(points)]=np.square(cross).sum(axis=1)==0
    if zero.any():mesh.remove_triangles_by_mask(zero)
    mesh.remove_unreferenced_vertices()
    if not len(mesh.triangles):raise ValueError('No valid triangles remain after repair')
    clusters=None
    if cluster_to_keep is not None:
        count=int(cluster_to_keep)
        if count<1:raise ValueError('cluster_to_keep must be positive')
        labels,sizes,_=mesh.cluster_connected_triangles()
        labels=np.asarray(labels);sizes=np.asarray(sizes)
        retained=min(count,len(sizes))
        cutoff=int(np.sort(sizes)[-retained])
        remove=sizes[labels]<cutoff
        mesh.remove_triangles_by_mask(remove);mesh.remove_unreferenced_vertices()
        clusters=dict(requested=count,before=len(sizes),kept=int((sizes>=cutoff).sum()),
            minimum_retained_triangles=cutoff,ties='retain all equal-sized boundary clusters')
    oriented=bool(mesh.orient_triangles())
    mesh.compute_triangle_normals();mesh.compute_vertex_normals()
    after=dict(vertices=len(mesh.vertices),triangles=len(mesh.triangles))
    return mesh,dict(before=before,after=after,invalid_vertices_removed=invalid,
        invalid_index_faces_removed=int(invalid_faces.sum()),
        exactly_zero_area_faces_removed=int(zero.sum()),clusters=clusters,orientation_succeeded=oriented,
        vertex_positions_moved=False,GT_access=False,normal_recomputation=True)


def repair_file(source,output,cluster_to_keep=None,report_path=None,*,write_vertex_normals=True):
    import open3d as o3d
    source=Path(source).resolve();output=Path(output).resolve()
    if source==output:raise ValueError('Repair output must differ from its source')
    output.parent.mkdir(parents=True,exist_ok=True)
    report_path=Path(report_path) if report_path else output.with_name('mesh_postprocess.json')
    identity=dict(source=str(source),source_sha256=sha(source),cluster_to_keep=cluster_to_keep,
        implementation_sha256=sha(Path(__file__)),algorithm='topology_cleanup_no_vertex_displacement_v1')
    if not write_vertex_normals:
        identity['write_vertex_normals'] = False
    if report_path.exists() and output.exists():
        previous=json.loads(report_path.read_text())
        if previous.get('identity')==identity and sha(output)==previous['output_sha256']:
            print('[mesh repair] reused verified output:',output,flush=True);return previous
    started=time.monotonic()
    mesh=o3d.io.read_triangle_mesh(str(source))
    mesh,stats=repair_mesh(mesh,cluster_to_keep)
    temporary=output.with_name('.'+output.stem+'.repairing.ply')
    if not o3d.io.write_triangle_mesh(str(temporary),mesh,write_triangle_uvs=False,
            write_vertex_colors=True,write_vertex_normals=write_vertex_normals):
        raise RuntimeError('Failed to write repaired mesh')
    temporary.replace(output)
    del mesh;gc.collect()
    report=dict(enabled=True,identity=identity,output=str(output),output_sha256=sha(output),
        statistics=stats,seconds=time.monotonic()-started,source_file_preserved=True,GT_access=False)
    save(report_path,report)
    print('[mesh repair]',stats['before'],'->',stats['after'],'output:',output,flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--keep-clusters',type=int)
    args=parser.parse_args()
    repair_file(args.source,args.output,args.keep_clusters)
