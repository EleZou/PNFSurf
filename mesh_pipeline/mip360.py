"""Fine tiled Mip360 TSDF using only the registered training cameras."""
from argparse import Namespace
import ctypes
import gc
import json
import math
import os
from pathlib import Path
import shutil

import numpy as np

from .floaters import save, sha

GIB = 2**30


def load(path):
    return json.loads(Path(path).read_text())


def setup_threads():
    import torch

    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    return torch


def reference_parameters(cameras):
    # Match Camera/getWorld2View2 FP32 world-to-camera transforms followed by
    # the reference adaptive extractor's inverse and focus_point_fn equations.
    c2ws = []
    for entry in cameras:
        rotation = np.asarray(entry['rotation'], dtype=np.float64)
        position = np.asarray(entry['position'], dtype=np.float64)
        w2c = np.eye(4)
        w2c[:3, :3] = rotation.T
        w2c[:3, 3] = -rotation.T @ position
        w2c = np.linalg.inv(np.linalg.inv(w2c)).astype(np.float32)
        c2ws.append(np.linalg.inv(w2c))
    c2ws = np.asarray(c2ws)
    poses = c2ws[:, :3, :] @ np.diag([1, -1, -1, 1])
    direction, origins = poses[:, :3, 2:3], poses[:, :3, 3:4]
    matrices = np.eye(3) - direction * direction.transpose(0, 2, 1)
    products = matrices.transpose(0, 2, 1) @ matrices
    center = np.linalg.inv(products.mean(0)) @ (products @ origins).mean(0)[:, 0]
    radius = float(np.linalg.norm(c2ws[:, :3, 3]-center, axis=-1).min())
    depth = 2*radius
    return dict(estimated_radius=radius, center=center.tolist(), max_depth=depth,
                original_voxel_size=depth/1536, voxel_size=depth/3072,
                sdf_trunc=5*depth/3072, original_domain_preserved=True,
                object_masks=False, detector_roi=False, spatial_crop=False,
                alpha_threshold=None, additional_multiview_filter=False,
                render_resolution='2473x1643 (native/2; original extractor used native/4)',
                render_resolution_divisor=2, depth_dtype='float32',
                volume_unit_resolution=4, depth_sampling_stride=4,
                cluster_to_keep=2, raw_mesh_also_retained=True,
                depth_quantization='none; removes original uint16 millimeter rounding')

def valid_depth(depth, max_depth):
    result = np.asarray(depth, dtype=np.float32).copy()
    result[~np.isfinite(result) | (result <= 0) | (result > max_depth)] = 0
    return np.ascontiguousarray(result)

def write_mesh(path, mesh, voxel_size, include_normals):
    """Compact binary PLY, same vertices/faces; no mesh decimation or smoothing."""
    if path.exists():
        raise RuntimeError('Never overwrite an existing mesh: '+str(path))
    v, f = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    color = np.asarray(mesh.vertex_colors)
    normal = np.asarray(mesh.vertex_normals) if include_normals else None
    if not len(v) or not len(f) or color.shape != v.shape:
        raise RuntimeError('Empty mesh or missing vertex colors')
    if include_normals and normal.shape != v.shape:
        raise RuntimeError('Missing vertex normals')
    fields = [(axis, '<f4') for axis in ('x', 'y', 'z')]
    if include_normals:
        fields += [(axis, '<f4') for axis in ('nx', 'ny', 'nz')]
    fields += [(axis, 'u1') for axis in ('red', 'green', 'blue')]
    vertex_dtype = np.dtype(fields)
    face_dtype = np.dtype([('count', 'u1'), ('indices', '<i4', (3,))])
    header = ['ply', 'format binary_little_endian 1.0', 'element vertex '+str(len(v))]
    header += ['property float '+axis for axis in ('x', 'y', 'z')]
    if include_normals:
        header += ['property float '+axis for axis in ('nx', 'ny', 'nz')]
    header += ['property uchar '+axis for axis in ('red', 'green', 'blue')]
    header += ['element face '+str(len(f)), 'property list uchar int vertex_indices', 'end_header']
    encoded = ('\n'.join(header)+'\n').encode('ascii')
    expected = len(encoded)+vertex_dtype.itemsize*len(v)+face_dtype.itemsize*len(f)
    if shutil.disk_usage(path.parent).free < expected + 2*GIB:
        raise RuntimeError('Insufficient disk reserve for full mesh output')
    temporary = path.with_suffix('.partial.ply')
    max_error = 0.0
    with temporary.open('wb') as stream:
        stream.write(encoded)
        for start in range(0, len(v), 131072):
            xyz = v[start:start+131072]
            block = np.empty(len(xyz), dtype=vertex_dtype)
            xyz32 = xyz.astype(np.float32)
            if not np.isfinite(xyz32).all():
                raise RuntimeError('Nonfinite mesh vertex')
            max_error = max(max_error, float(np.max(np.abs(xyz32.astype(np.float64)-xyz))))
            if max_error > voxel_size/1000:
                raise RuntimeError('FP32 storage error exceeds 0.001 voxel')
            for j, axis in enumerate(('x', 'y', 'z')):
                block[axis] = xyz32[:, j]
            if include_normals:
                for j, axis in enumerate(('nx', 'ny', 'nz')):
                    block[axis] = normal[start:start+len(xyz), j]
            rgb = np.rint(np.clip(color[start:start+len(xyz)], 0, 1)*255).astype(np.uint8)
            for j, axis in enumerate(('red', 'green', 'blue')):
                block[axis] = rgb[:, j]
            block.tofile(stream)
        for start in range(0, len(f), 131072):
            faces = f[start:start+131072]
            if faces.min() < 0 or faces.max() >= len(v):
                raise RuntimeError('Invalid mesh face index')
            block = np.empty(len(faces), dtype=face_dtype)
            block['count'] = 3
            block['indices'] = faces
            block.tofile(stream)
        stream.flush()
        os.fsync(stream.fileno())
    if temporary.stat().st_size != expected:
        raise RuntimeError('Truncated PLY output')
    os.replace(temporary, path)
    return dict(path=str(path), vertices=len(v), triangles=len(f), bytes=expected,
                max_coordinate_storage_error=max_error, storage_error_limit=voxel_size/1000,
                no_decimation=True, no_smoothing=True)

def release_memory():
    gc.collect()
    libc = ctypes.CDLL(None)
    if hasattr(libc, 'malloc_trim'):
        libc.malloc_trim(0)


def render_cache(branch,manifest,out,cache,p,cameras):
    torch=setup_threads()
    from scene.cameras import Camera
    from scene.gaussian_model import GaussianModel
    from gaussian_renderer import render
    from ambisur_integration import configure_model
    from .render_pipeline import Writers,tile_membership_GPU
    writers=Writers(2, 3)
    row=manifest['branches'][branch];cache.mkdir(parents=True,exist_ok=True)
    state=dict(branch=branch,phase='render_fine_depth',completed=0,total=len(cameras),parameters=p)
    if (cache/'complete.json').exists():return
    model=GaussianModel(3);configure_model(model,Namespace(backbone=branch,
        ambisur_trunc_sigma=row['sigma'],ambisur_disable_trunc=row.get('disable_trunc',False)))
    model.load_ply(row['source'])
    for value in vars(model).values():
        if torch.is_tensor(value):value.requires_grad_(False)
    pipeline=Namespace(compute_cov3D_python=False,convert_SHs_python=False,debug=False)
    background=torch.zeros(3,device='cuda');views=[]
    for i,c in enumerate(cameras):
        target=cache/('%04d.npz'%i)
        if target.exists():
            views.append(dict(file=target.name,camera=c,resolution_divisor=p['render_resolution_divisor']));continue
        R=np.asarray(c['rotation']);T=-R.T@np.asarray(c['position'])
        cam=Camera(colmap_id=c['id'],R=R,T=T,FoVx=2*math.atan(c['width']/(2*c['fx'])),
            FoVy=2*math.atan(c['height']/(2*c['fy'])),image_width=round(c['width']/p['render_resolution_divisor']),
            image_height=round(c['height']/p['render_resolution_divisor']),image_path='',image_name=c['img_name'],uid=c['id'],
            preload_img=False,data_device='cpu')
        with torch.inference_mode():
            package=render(cam,model,pipeline,background,return_depth_normal=False)
            depth=valid_depth(package['plane_depth'].squeeze().cpu().numpy(),p['max_depth'])
            color=(package['render'].clamp(0,1).permute(1,2,0)*255).round().byte().cpu().numpy()
        K=np.array([[cam.Fx,0,cam.Cx],[0,cam.Fy,cam.Cy],[0,0,1]])
        ext=np.eye(4);ext[:3,:3]=cam.R.T;ext[:3,3]=cam.T
        halo = p['halo_voxels'] * p['voxel_size']
        bits = tile_membership_GPU(depth, K, ext, np.asarray(p['center']), halo)
        writers.submit(target,depth,color,bits,K,ext)
        views.append(dict(file=target.name,camera=c,resolution_divisor=p['render_resolution_divisor']))
        state.update(completed=i+1,last_view=c['img_name'],peak_GPU_GiB=torch.cuda.max_memory_allocated()/2**30)
        save(out/'status.json',state)
        print(branch,'fine depth',i+1,'/',len(cameras),flush=True)
        del package,depth,color,bits,cam;torch.cuda.empty_cache()
    writers.finish()
    save(cache/'complete.json',dict(views=views,parameters=p,source_sha256=sha(Path(row['source']))))

def fuse(branch,manifest,out,cache,p):
    setup_threads()
    import open3d as o3d
    from pnfsurf_host_resources import memory_snapshot
    rows=load(cache/'complete.json')['views'];center=np.asarray(p['center'])
    tile_root=out/'tiles';tile_root.mkdir(exist_ok=True)
    for tile in range(8):
        target=tile_root/('%02d.ply'%tile);receipt=target.with_suffix('.json')
        if receipt.exists():continue
        state=dict(branch=branch,phase='fine_TSDF_tile',tile=tile+1,tiles=8,completed=0,total=len(rows),parameters=p)
        volume=o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=p['voxel_size'],
            sdf_trunc=p['sdf_trunc'],color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
            volume_unit_resolution=p['volume_unit_resolution'], depth_sampling_stride=p['depth_sampling_stride'])
        for index,row in enumerate(rows):
            with np.load(cache/row['file']) as arrays:
                depth=arrays['depth'];members=arrays['membership'];K=arrays['K'];ext=arrays['ext']
                depth[(members&np.uint8(1<<tile))==0]=0
                if np.any(depth):
                    rgbd=o3d.geometry.RGBDImage.create_from_color_and_depth(
                        o3d.geometry.Image(np.ascontiguousarray(arrays['color'])),o3d.geometry.Image(depth),
                        depth_scale=1.,depth_trunc=p['max_depth'],convert_rgb_to_intensity=False)
                    volume.integrate(rgbd,o3d.camera.PinholeCameraIntrinsic(depth.shape[1],depth.shape[0],
                        K[0,0],K[1,1],K[0,2],K[1,2]),ext)
                    del rgbd
            del depth,members
            if index%10==0 or index+1==len(rows):
                state.update(completed=index+1,memory=memory_snapshot());save(out/'status.json',state)
                print(branch,'TSDF tile',tile+1,'/8 view',index+1,'/',len(rows),flush=True)
                if state['memory'].get('exceeded'):raise RuntimeError('Tile memory guard; reduce partition size without lowering resolution')
        mesh=volume.extract_triangle_mesh();del volume;release_memory()
        vertices=np.asarray(mesh.vertices);faces=np.asarray(mesh.triangles)
        remove=np.empty(len(faces),dtype=bool)
        for start in range(0,len(faces),131072):
            centroids=vertices[faces[start:start+131072]].mean(1);owner=np.zeros(len(centroids),dtype=np.uint8)
            for axis in range(3):owner|=(centroids[:,axis]>=center[axis]).astype(np.uint8)*(1<<axis)
            remove[start:start+len(owner)]=owner!=tile
        mesh.remove_triangles_by_mask(remove);mesh.remove_unreferenced_vertices()
        del remove,vertices,faces;release_memory()
        if len(mesh.triangles):
            record=write_mesh(target,mesh,p['voxel_size'],False)
        else:record=dict(empty=True,vertices=0,triangles=0)
        save(receipt,record);del mesh;release_memory()

def merge(branch,manifest,out,p):
    setup_threads()
    import open3d as o3d
    state=dict(branch=branch,phase='stitching_full_domain',parameters=p);save(out/'status.json',state)
    mesh=o3d.geometry.TriangleMesh()
    for tile in range(8):
        path=out/'tiles'/('%02d.ply'%tile)
        if path.exists():
            part=o3d.io.read_triangle_mesh(str(path));mesh+=part;del part;release_memory()
    mesh.remove_duplicated_vertices();mesh.remove_duplicated_triangles()
    mesh.remove_degenerate_triangles();mesh.remove_unreferenced_vertices()
    # Keep disconnected fine geometry; a top-two filter can remove real leaves.
    mesh.compute_vertex_normals();target=out/'mesh_fine_all_components.ply'
    record=write_mesh(target,mesh,p['voxel_size'],True)
    state.update(phase='fine_extraction_complete',mesh=record,scene=manifest['scene'],source_models_modified=False,
        baseline_mesh_modified=False,GT_used=False,thin_components_retained=True,benchmark_metrics_replaced=False)
    save(out/'fine.complete.json',state);save(out/'status.json',state)
    print(branch,'fine full-domain extraction complete',record,flush=True)
