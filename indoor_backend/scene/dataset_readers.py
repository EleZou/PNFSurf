#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
import sys
from PIL import Image
from typing import NamedTuple
from scene.colmap_loader import read_extrinsics_text, read_intrinsics_text, qvec2rotmat, \
    read_extrinsics_binary, read_intrinsics_binary, read_points3D_binary, read_points3D_binary_all, read_points3D_text
from utils.graphics_utils import getWorld2View2, focal2fov, fov2focal
import numpy as np
import json
from pathlib import Path
from plyfile import PlyData, PlyElement
from utils.sh_utils import SH2RGB
from scene.gaussian_model import BasicPointCloud

class CameraInfo(NamedTuple):
    uid: int
    global_id: int
    R: np.array
    T: np.array
    FovY: np.array
    FovX: np.array
    image_path: str
    image_name: str
    width: int
    height: int
    fx: float
    fy: float
    prior_depth_path: str = ""
    prior_conf_path: str = ""
    prior_depth_scale: float = 1.0

class SceneInfo(NamedTuple):
    point_cloud: BasicPointCloud
    train_cameras: list
    test_cameras: list
    nerf_normalization: dict
    ply_path: str

def getNerfppNorm(cam_info):
    def get_center_and_diag(cam_centers):
        cam_centers = np.hstack(cam_centers)
        avg_cam_center = np.mean(cam_centers, axis=1, keepdims=True)
        center = avg_cam_center
        dist = np.linalg.norm(cam_centers - center, axis=0, keepdims=True)
        diagonal = np.max(dist)
        return center.flatten(), diagonal

    cam_centers = []

    for cam in cam_info:
        W2C = getWorld2View2(cam.R, cam.T)
        C2W = np.linalg.inv(W2C)
        cam_centers.append(C2W[:3, 3:4])

    center, diagonal = get_center_and_diag(cam_centers)
    radius = diagonal * 1.1

    translate = -center

    return {"translate": translate, "radius": radius}

def load_poses(pose_path, num):
    poses = []
    with open(pose_path, "r") as f:
        lines = f.readlines()
    for i in range(num):
        line = lines[i]
        c2w = np.array(list(map(float, line.split()))).reshape(4, 4)
        c2w[:3,3] = c2w[:3,3] * 10.0
        w2c = np.linalg.inv(c2w)
        w2c = w2c
        poses.append(w2c)
    poses = np.stack(poses, axis=0)
    return poses

def readColmapCameras(cam_extrinsics, cam_intrinsics, images_folder, prior_root=None, prior_depth_scale=1.0):
    cam_infos = []
    for idx, key in enumerate(cam_extrinsics):
        sys.stdout.write('\r')
        # the exact output you're looking for:
        sys.stdout.write("Reading camera {}/{}".format(idx+1, len(cam_extrinsics)))
        sys.stdout.flush()

        extr = cam_extrinsics[key]
        intr = cam_intrinsics[extr.camera_id]
        height = intr.height
        width = intr.width

        uid = intr.id
        R = np.transpose(qvec2rotmat(extr.qvec))
        T = np.array(extr.tvec)

        if intr.model=="SIMPLE_PINHOLE":
            focal_length_x = focal_length_y = intr.params[0]
            FovY = focal2fov(focal_length_y, height)
            FovX = focal2fov(focal_length_x, width)
        elif intr.model=="PINHOLE":
            focal_length_x = intr.params[0]
            focal_length_y = intr.params[1]
            FovY = focal2fov(focal_length_y, height)
            FovX = focal2fov(focal_length_x, width)
        elif intr.model=="SIMPLE_RADIAL":
            # ScanNet++ stores already rectified-looking frames with a
            # SIMPLE_RADIAL COLMAP model.  The distortion coefficients are
            # below 1e-3; keep the COLMAP principal point and focal length
            # while using the pinhole projection expected by the renderer.
            focal_length_x = focal_length_y = intr.params[0]
            FovY = focal2fov(focal_length_y, height)
            FovX = focal2fov(focal_length_x, width)
        else:
            assert False, "Colmap camera model not handled: only undistorted datasets (PINHOLE or SIMPLE_PINHOLE cameras) supported!"

        image_path = os.path.join(images_folder, os.path.basename(extr.name))
        image_name = os.path.basename(image_path).split(".")[0]

        prior_depth_path = ""
        prior_conf_path = ""
        if prior_root is not None:
            depth_candidate = os.path.join(prior_root, "estimated_depths", os.path.basename(extr.name) + ".npy")
            conf_candidate = os.path.join(prior_root, "estimated_confs", os.path.basename(extr.name) + ".npy")
            if os.path.isfile(depth_candidate) and os.path.isfile(conf_candidate):
                prior_depth_path = depth_candidate
                prior_conf_path = conf_candidate
        cam_info = CameraInfo(uid=uid, global_id=idx, R=R, T=T, FovY=FovY, FovX=FovX,
                              image_path=image_path, image_name=image_name,
                              width=width, height=height, fx=focal_length_x, fy=focal_length_y,
                              prior_depth_path=prior_depth_path,
                              prior_conf_path=prior_conf_path,
                              prior_depth_scale=float(prior_depth_scale))
        cam_infos.append(cam_info)
    sys.stdout.write('\n')
    return cam_infos

def fetchPly(path):
    plydata = PlyData.read(path)
    vertices = plydata['vertex']
    positions = np.vstack([vertices['x'], vertices['y'], vertices['z']]).T
    colors = np.vstack([vertices['red'], vertices['green'], vertices['blue']]).T / 255.0
    normals = (np.vstack([vertices['nx'], vertices['ny'], vertices['nz']]).T
               if all(k in vertices.data.dtype.names for k in ('nx','ny','nz'))
               else np.zeros_like(positions))
    return BasicPointCloud(points=positions, colors=colors, normals=normals)

def storePly(path, xyz, rgb):
    # Define the dtype for the structured array
    dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
            ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
            ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
    
    normals = np.zeros_like(xyz)

    elements = np.empty(xyz.shape[0], dtype=dtype)
    attributes = np.concatenate((xyz, normals, rgb), axis=1)
    elements[:] = list(map(tuple, attributes))

    # Create the PlyData object and write to file
    vertex_element = PlyElement.describe(elements, 'vertex')
    ply_data = PlyData([vertex_element])
    ply_data.write(path)

def _hybrid_prior_pcd(path, base_pcd, voxel_size=0.03, max_ratio=0.50):
    """Add bounded, voxel-deduplicated DA3 points to the COLMAP seed."""
    aligned_candidates = [
        os.path.join(path, "sparse_da3_colmap_v2_aligned", "0", "points3D.bin"),
        os.path.join(path, "sparse_da3_colmap_aligned", "0", "points3D.bin"),
        os.path.join(path, "sparse_da3_aligned", "0", "points3D.bin"),
    ]
    aligned = next((p for p in aligned_candidates if os.path.isfile(p)), aligned_candidates[0])
    if not os.path.isfile(aligned) or base_pcd is None:
        return base_pcd, {"enabled": False, "inserted": 0}
    try:
        prior_xyz, prior_rgb, _ = read_points3D_binary_all(aligned)
        base_xyz = np.asarray(base_pcd.points)
        base_rgb = np.asarray(base_pcd.colors)
        if prior_xyz.shape[0] == 0:
            return base_pcd, {"enabled": True, "inserted": 0}
        # Insert only prior voxels that are not already covered by COLMAP.
        voxel = max(float(voxel_size), 1e-5)
        base_keys = set(map(tuple, np.floor(base_xyz / voxel).astype(np.int64)))
        prior_keys = np.floor(prior_xyz / voxel).astype(np.int64)
        keep = []
        seen = set()
        for idx, key_arr in enumerate(prior_keys):
            key = tuple(key_arr.tolist())
            if key in base_keys or key in seen:
                continue
            seen.add(key)
            keep.append(idx)
        max_insert = max(int(base_xyz.shape[0] * max_ratio), 1)
        keep = np.asarray(keep[:max_insert], dtype=np.int64)
        if keep.size == 0:
            return base_pcd, {"enabled": True, "inserted": 0}
        xyz = np.concatenate([base_xyz, prior_xyz[keep]], axis=0)
        prior_rgb = np.clip(prior_rgb / 255.0, 0.0, 1.0)
        rgb = np.concatenate([base_rgb, prior_rgb[keep]], axis=0)
        normals = np.zeros_like(xyz)
        support = np.concatenate([
            np.full((base_xyz.shape[0],), 0.25, dtype=np.float32),
            np.ones((keep.size,), dtype=np.float32),
        ])
        return BasicPointCloud(points=xyz, colors=rgb, normals=normals,
                               prior_support=support), {
            "enabled": True, "inserted": int(keep.size), "base": int(base_xyz.shape[0])
        }
    except Exception as exc:
        print(f"[PNFSurf] prior seed disabled: {exc}")
        return base_pcd, {"enabled": False, "inserted": 0, "error": str(exc)}


def readColmapSceneInfo(path, images, eval, llffhold=8, ambi_prior=False,
                        ambi_prior_seed=False, ambi_prior_voxel=0.03,
                        ambi_prior_scale=1.0, ambi_prior_full_seed=False,
                        ambi_prior_ply="", ambi_prior_da3_only=False):
    initialization = {}
    initialization_path = os.path.join(path, 'initialization.json')
    if os.path.isfile(initialization_path):
        with open(initialization_path) as stream:
            initialization = json.load(stream)
    if initialization.get('seed_mode') == 'colmap_only' and (
            ambi_prior or ambi_prior_seed or ambi_prior_full_seed or ambi_prior_da3_only):
        raise ValueError('COLMAP-only initialization forbids external prior seed flags')
    ambi_prior_da3_only = bool(ambi_prior_da3_only or initialization.get('seed_mode') == 'da3_only'
                               or initialization.get('da3_only', False))
    try:
        cameras_extrinsic_file = os.path.join(path, "sparse", "images.bin")
        cameras_intrinsic_file = os.path.join(path, "sparse", "cameras.bin")
        cam_extrinsics = read_extrinsics_binary(cameras_extrinsic_file)
        cam_intrinsics = read_intrinsics_binary(cameras_intrinsic_file)
    except:
        cameras_extrinsic_file = os.path.join(path, "sparse", "images.txt")
        cameras_intrinsic_file = os.path.join(path, "sparse", "cameras.txt")
        cam_extrinsics = read_extrinsics_text(cameras_extrinsic_file)
        cam_intrinsics = read_intrinsics_text(cameras_intrinsic_file)
    reading_dir = "images" if images == None else images
    cam_infos_unsorted = readColmapCameras(
        cam_extrinsics=cam_extrinsics, cam_intrinsics=cam_intrinsics,
        images_folder=os.path.join(path, reading_dir), prior_root=path,
        prior_depth_scale=ambi_prior_scale,
    )
    # cam_infos = sorted(cam_infos_unsorted.copy(), key = lambda x : int(x.image_name.split('_')[-1]))
    cam_infos = sorted(cam_infos_unsorted.copy(), key = lambda x : x.image_name)
    
    js_file = f"{path}/split.json"
    train_list = None
    test_list = None
    if os.path.exists(js_file):
        with open(js_file) as file:
            meta = json.load(file)
            train_list = meta["train"]
            test_list = meta["test"]
            print(f"train_list {len(train_list)}, test_list {len(test_list)}")

    if train_list is not None:
        train_cam_infos = [c for idx, c in enumerate(cam_infos) if c.image_name in train_list]
        test_cam_infos = [c for idx, c in enumerate(cam_infos) if c.image_name in test_list]
        print(f"train_cam_infos {len(train_cam_infos)}, test_cam_infos {len(test_cam_infos)}")
    elif eval:
        train_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold != 0]
        test_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold == 0]
    else:
        train_cam_infos = cam_infos
        test_cam_infos = []

    nerf_normalization = getNerfppNorm(train_cam_infos)

    ply_path = os.path.join(path, "sparse/points3D.ply")
    bin_path = os.path.join(path, "sparse/points3D.bin")
    txt_path = os.path.join(path, "sparse/points3D.txt")
    if not os.path.exists(ply_path) or True:
        print("Converting point3d.bin to .ply, will happen only the first time you open the scene.")
        if os.path.isfile(bin_path):
            point_filter = initialization.get('colmap_point_filter', 'quality')
            reader = read_points3D_binary
            if point_filter == 'none':
                from scene.colmap_loader import read_points3D_binary_all
                reader = read_points3D_binary_all
            xyz, rgb, _ = reader(bin_path)
            if not np.isfinite(xyz).all():
                raise ValueError('Nonfinite COLMAP point in prepared input')
            print(f"xyz {xyz.shape}")
        else:
            xyz, rgb, _ = read_points3D_text(txt_path)
        storePly(ply_path, xyz, rgb)
    try:
        pcd = fetchPly(ply_path)
    except:
        pcd = None

    if initialization.get('seed_mode') == 'colmap_only':
        if pcd is None or len(pcd.points) != initialization.get('seed_points'):
            raise ValueError('Loaded Gaussian seed must match the original COLMAP point count')

    if ambi_prior and ambi_prior_full_seed:
        full_ply = (
            os.path.abspath(ambi_prior_ply)
            if ambi_prior_ply
            else os.path.join(path, "sparse", "points3D_ambi_all.ply")
        )
        if not os.path.isfile(full_ply):
            raise FileNotFoundError(
                "Full PNFSurf seed not found: " + full_ply +
                ". Prepare a colored merged seed with the filtered COLMAP prefix; see README.md."
            )
        full = fetchPly(full_ply)
        base_count = len(pcd.points)
        if ambi_prior_da3_only:
            if initialization and (initialization.get('base_points') != 0
                    or initialization.get('seed_points') != len(full.points)
                    or initialization.get('prior_points') != len(full.points)):
                raise ValueError('DA3-only seed point count disagrees with initialization metadata')
            # An adaptive DA3-only seed has no COLMAP prefix.  Mark every
            # vertex as prior-supported so downstream routing does not
            # fabricate a COLMAP/DA3 split based on the unrelated base cloud.
            support = np.ones((len(full.points),), dtype=np.float32)
        else:
            # The merged PLY stores COLMAP vertices first and DA3 vertices
            # second, matching the documented input contract.
            support = np.concatenate([
                np.full((base_count,), 0.25, dtype=np.float32),
                np.ones((max(len(full.points) - base_count, 0),), dtype=np.float32),
            ])
        pcd = BasicPointCloud(
            points=np.asarray(full.points), colors=np.asarray(full.colors),
            normals=np.asarray(full.normals), prior_support=support
        )
        ply_path = full_ply
        print("[PNFSurf] using prepared PLY seed:",
              json.dumps({"path": full_ply, "points": len(full.points),
                          "base": 0 if ambi_prior_da3_only else base_count,
                          "da3_only": bool(ambi_prior_da3_only)}, sort_keys=True))
    elif ambi_prior and ambi_prior_seed:
        pcd, prior_seed_stats = _hybrid_prior_pcd(
            path, pcd, voxel_size=ambi_prior_voxel
        )
        print("[PNFSurf] hybrid prior seed:", json.dumps(prior_seed_stats, sort_keys=True))

    scene_info = SceneInfo(point_cloud=pcd,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           ply_path=ply_path)
    return scene_info

def readCamerasFromTransforms(path, transformsfile, white_background, extension=".png"):
    cam_infos = []

    with open(os.path.join(path, transformsfile)) as json_file:
        contents = json.load(json_file)
        fovx = contents["camera_angle_x"]

        frames = contents["frames"]
        for idx, frame in enumerate(frames):
            cam_name = os.path.join(path, frame["file_path"] + extension)

            # NeRF 'transform_matrix' is a camera-to-world transform
            c2w = np.array(frame["transform_matrix"])
            # change from OpenGL/Blender camera axes (Y up, Z back) to COLMAP (Y down, Z forward)
            c2w[:3, 1:3] *= -1

            # get the world-to-camera transform and set R, T
            w2c = np.linalg.inv(c2w)
            R = np.transpose(w2c[:3,:3])  # R is stored transposed due to 'glm' in CUDA code
            T = w2c[:3, 3]

            image_path = os.path.join(path, cam_name)
            image_name = Path(cam_name).stem
            image = Image.open(image_path)

            im_data = np.array(image.convert("RGBA"))

            bg = np.array([1,1,1]) if white_background else np.array([0, 0, 0])

            norm_data = im_data / 255.0
            arr = norm_data[:,:,:3] * norm_data[:, :, 3:4] + bg * (1 - norm_data[:, :, 3:4])
            image = Image.fromarray(np.array(arr*255.0, dtype=np.byte), "RGB")

            fovy = focal2fov(fov2focal(fovx, image.size[0]), image.size[1])
            FovY = fovy 
            FovX = fovx

            cam_infos.append(CameraInfo(uid=idx, global_id=idx, R=R, T=T, FovY=FovY, FovX=FovX, image=image,
                            image_path=image_path, image_name=image_name, width=image.size[0], height=image.size[1]))
            
    return cam_infos

def readNerfSyntheticInfo(path, white_background, eval, extension=".png"):
    print("Reading Training Transforms")
    train_cam_infos = readCamerasFromTransforms(path, "transforms_train.json", white_background, extension)
    print("Reading Test Transforms")
    test_cam_infos = readCamerasFromTransforms(path, "transforms_test.json", white_background, extension)
    
    if not eval:
        train_cam_infos.extend(test_cam_infos)
        test_cam_infos = []

    nerf_normalization = getNerfppNorm(train_cam_infos)

    ply_path = os.path.join(path, "points3d.ply")
    if not os.path.exists(ply_path):
        # Since this data set has no colmap data, we start with random points
        num_pts = 100_000
        print(f"Generating random point cloud ({num_pts})...")
        
        # We create random points inside the bounds of the synthetic Blender scenes
        xyz = np.random.random((num_pts, 3)) * 2.6 - 1.3
        shs = np.random.random((num_pts, 3)) / 255.0
        pcd = BasicPointCloud(points=xyz, colors=SH2RGB(shs), normals=np.zeros((num_pts, 3)))

        storePly(ply_path, xyz, SH2RGB(shs) * 255)
    try:
        pcd = fetchPly(ply_path)
    except:
        pcd = None

    scene_info = SceneInfo(point_cloud=pcd,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           ply_path=ply_path)
    return scene_info

sceneLoadTypeCallbacks = {
    "Colmap": readColmapSceneInfo,
    "Blender" : readNerfSyntheticInfo
}
