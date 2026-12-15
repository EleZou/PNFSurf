"""Render TnT training depths and run the selected TSDF recipe."""
from argparse import ArgumentParser, Namespace
from pathlib import Path

from .floaters import save, sha
from .settings import load


def render_depths(profile, model, output, params):
    from runtime import config_namespace

    a = Namespace(scene=profile["scene"], method=profile["backbone"], model=model, output=output)
    import numpy as np
    import torch
    import cv2
    from arguments import ModelParams,PipelineParams
    from scene.cameras import Camera
    from scene import Scene
    from gaussian_renderer import GaussianModel,render
    native=Camera.__init__
    def inference(self,*args,**kwargs):
        kwargs.update(prior_depth_path='',prior_conf_path='')
        native(self,*args,**kwargs)
    Camera.__init__=inference
    parser=ArgumentParser();mp=ModelParams(parser);pp=PipelineParams(parser)
    args=parser.parse_args([])
    saved=config_namespace(Path(a.model)/"cfg_args")
    if saved['backbone']!=a.method:raise ValueError('Backbone mismatch')
    vars(args).update(saved)
    args.preload_img=False;args.data_device='cpu'
    args.ambi_prior=False;args.ambi_prior_seed=False
    args.ambi_prior_full_seed=False
    a.output.mkdir(parents=True,exist_ok=True)
    scratch=a.output/'inference_model';scratch.mkdir(exist_ok=True)
    points=scratch/'point_cloud'
    if not points.exists():points.symlink_to((a.model/'point_cloud').resolve(),target_is_directory=True)
    args.model_path=str(scratch)
    identity=dict(model=str(a.model.resolve()),backbone=a.method,checkpoint=params['checkpoint'],
        ply_sha256=sha(a.model/f'point_cloud/iteration_{params["checkpoint"]}/point_cloud.ply'),
        cfg_sha256=sha(a.model/'cfg_args'),bounds_sha256=sha(Path(args.source_path)/'transforms.json'))
    receipt=a.output/'complete.json'
    if receipt.exists():
        previous=load(receipt)
        if previous['identity']!=identity:raise ValueError('Depth cache source changed')
        for row in previous['views']:
            if sha(a.output/row['depth'])!=row['sha256']:raise ValueError('Depth cache changed')
        return
    base=params
    if 'consistency_reference_voxel_size' in params:
        base=dict(params,voxel_size=params['consistency_reference_voxel_size'])
    bounds=np.asarray(base['bounds']) if base['bounds'] else None
    torch.set_num_threads(4)
    with torch.no_grad():
        gaussians=GaussianModel(args.sh_degree)
        scene=Scene(mp.extract(args),gaussians,load_iteration=params['checkpoint'],shuffle=False)
        assert not scene.getTestCameras(),'TnT must use all registered views'
        gaussians._opacity[-gaussians.get_xyz[:,1]>base['max_height']]=-1000.
        background=torch.tensor([1.,1.,1.] if args.white_background else [0.,0.,0.],device='cuda')
        rows=[]
        for idx,view in enumerate(scene.getTrainCameras()):
            out=render(view,gaussians,pp.extract(args),background,app_model=None)
            rgb=out['render'];_,h,w=rgb.shape
            depth=out['plane_depth'].squeeze().clone()
            if base['use_depth_filter']:
                direction=torch.nn.functional.normalize(view.get_rays(),p=2,dim=-1)
                normal=torch.nn.functional.normalize(out['depth_normal'].permute(1,2,0),p=2,dim=-1)
                angle=torch.acos(torch.sum(direction*normal,dim=-1).abs())
                depth[angle>(80./180*3.14159)]=0
            if bounds is not None:
                xyz=gaussians.get_points_from_depth(view,depth)
                invalid=((xyz[...,0]<bounds[0,0])|(xyz[...,0]>bounds[0,1])|
                    (xyz[...,1]<bounds[1,0])|(xyz[...,1]>bounds[1,1])|
                    (xyz[...,2]<bounds[2,0])|(xyz[...,2]>bounds[2,1])).reshape(h,w)
                depth[invalid]=0
            array=depth.cpu().numpy()
            if array.dtype!=np.float32:raise ValueError('Expected native FP32 plane depth')
            filename=f'{idx:05d}.npy';np.save(a.output/filename,array,allow_pickle=False)
            image=(rgb.permute(1,2,0).clamp(0,1)[:,:,[2,1,0]]*255).cpu().numpy().astype(np.uint8)
            cv2.imwrite(str(a.output/f'{idx:05d}.jpg'),image)
            pose=np.eye(4);pose[:3,:3]=view.R.transpose(-1,-2);pose[:3,3]=view.T
            rows.append(dict(depth=filename,sha256=sha(a.output/filename),image=f'{idx:05d}.jpg',
                image_name=view.image_name,width=w,height=h,fx=view.Fx,fy=view.Fy,cx=view.Cx,cy=view.Cy,pose=pose.tolist()))
            save(a.output/'status.json',dict(processed_views=len(rows),expected=len(scene.getTrainCameras())))
            print('Depth cache',idx+1,'/',len(scene.getTrainCameras()),flush=True)
            del out,rgb,depth,array,image
    save(receipt,dict(identity=identity,views=rows,depth='native FP32 after official normal-angle and AABB masks',
        official_uint16_conversion_deferred_to_fusion=True,base_extraction=base,GT_access=False))


def fuse(cache, params, destination):
    import numpy as np
    import open3d as o3d
    from pnfsurf_host_resources import memory_snapshot
    from .mip360 import release_memory
    from .repair import repair_file
    from .vendor.tnt_clusters import post_process_mesh

    dimension = params.get("volume_unit_resolution", 16)
    stride = params.get("depth_sampling_stride", 4)
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=params["voxel_size"], sdf_trunc=params["sdf_trunc"],
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        volume_unit_resolution=dimension, depth_sampling_stride=stride)
    views = load(cache / "complete.json")["views"]
    for index, row in enumerate(views):
        path = cache / row["depth"]
        if sha(path) != row["sha256"]:
            raise ValueError(f"Changed depth input {path.name}")
        depth = np.load(path, allow_pickle=False)
        if params.get("depth_offset", 0):
            raise ValueError("The selected TnT presets use zero depth offset")
        if params["depth_mode"] == "official_uint16_mm":
            depth, scale = (depth * 1000).astype(np.uint16), 1000.
        elif params["depth_mode"] == "float32":
            scale = 1.
        else:
            raise ValueError("Unknown TnT depth format")
        color = o3d.io.read_image(str(cache / row["image"]))
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color, o3d.geometry.Image(depth), depth_scale=scale,
            depth_trunc=params["max_depth"], convert_rgb_to_intensity=False)
        intrinsic = o3d.camera.PinholeCameraIntrinsic(
            row["width"], row["height"], row["fx"], row["fy"], row["cx"], row["cy"])
        volume.integrate(rgbd, intrinsic, np.asarray(row["pose"]))
        if index % 10 == 0:
            if memory_snapshot().get("exceeded"):
                raise RuntimeError("Host memory guard during TnT TSDF fusion")
            print(f"TSDF {index+1}/{len(views)}", flush=True)

    mesh = volume.extract_triangle_mesh()
    del volume
    release_memory()
    if params.get("component_policy") == "minimum_faces":
        labels, sizes, _ = mesh.cluster_connected_triangles()
        sizes, labels = np.asarray(sizes), np.asarray(labels)
        if not len(sizes):
            raise ValueError("Empty TnT mesh")
        cutoff = min(params["minimum_component_faces"], int(sizes.max()))
        mesh.remove_triangles_by_mask(sizes[labels] < cutoff)
        mesh.remove_unreferenced_vertices()
        mesh.remove_degenerate_triangles()
    else:
        # The official index is valid for published models. A new model can
        # have fewer components, in which case use the available components.
        if not len(mesh.triangles):
            raise ValueError("Empty TnT mesh")
        mesh = post_process_mesh(mesh, params["num_cluster"], params["cluster_start"])
    raw = destination.with_name("unrepaired.ply")
    if not o3d.io.write_triangle_mesh(str(raw), mesh, write_vertex_normals=False):
        raise RuntimeError("Could not write fused TnT mesh")
    del mesh
    release_memory()
    steps = params["smoothing_iterations"]
    repaired = destination.with_name("repaired.ply") if steps else destination
    repair_file(raw, repaired, write_vertex_normals=bool(steps))
    raw.unlink()
    if steps:
        before = o3d.io.read_triangle_mesh(str(repaired))
        after = before.filter_smooth_taubin(
            number_of_iterations=steps, lambda_filter=params["taubin_lambda"], mu=params["taubin_mu"])
        if (len(after.vertices) != len(before.vertices)
                or not np.array_equal(np.asarray(before.triangles), np.asarray(after.triangles))
                or not np.isfinite(np.asarray(after.vertices)).all()
                or after.get_surface_area() < .95 * before.get_surface_area()):
            raise ValueError("The fixed smoothing preset failed its surface preservation check")
        if not o3d.io.write_triangle_mesh(str(destination), after, write_vertex_normals=False):
            raise RuntimeError("Could not write smoothed TnT mesh")
        repaired.unlink()


def metric(source, mesh, scratch):
    import sys
    import importlib.util
    import numpy as np
    import open3d as o3d

    reference = Path(__file__).with_name("vendor") / "tnt"
    sys.path.insert(0, str(reference))
    spec = importlib.util.spec_from_file_location("official_tnt", reference / "run.py")
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    import evaluation
    np.random.seed(0)
    o3d.utility.random.seed(0)
    original_normals = o3d.geometry.PointCloud.estimate_normals
    original_colors = evaluation.write_color_distances
    # These calls only write diagnostics. Preserve the official ICP and
    # threshold calculations while avoiding additional visualization PLYs.
    o3d.geometry.PointCloud.estimate_normals = lambda *a, **k: None
    evaluation.write_color_distances = lambda *a, **k: None
    try:
        official.run_evaluation(str(source), str(source / f"{source.name}_COLMAP_SfM.log"),
                                str(mesh), str(scratch), False)
    finally:
        o3d.geometry.PointCloud.estimate_normals = original_normals
        evaluation.write_color_distances = original_colors
        sys.path.remove(str(reference))
    result = load(scratch / "result.json")
    return {label: 100 * result[key] for label, key in
            (("Precision_percent", "precision"), ("Recall_percent", "recall"), ("Fscore_percent", "f-score"))}
