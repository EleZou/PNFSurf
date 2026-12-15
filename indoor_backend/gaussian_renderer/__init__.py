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

import torch
import math
from diff_plane_rasterization import GaussianRasterizationSettings as PlaneGaussianRasterizationSettings
from diff_plane_rasterization import GaussianRasterizer as PlaneGaussianRasterizer
from scene.gaussian_model import GaussianModel
from scene.app_model import AppModel
from utils.sh_utils import eval_sh
from utils.graphics_utils import normal_from_depth_image

def render_normal(viewpoint_cam, depth, offset=None, normal=None, scale=1):
    # depth: (H, W), bg_color: (3), alpha: (H, W)
    # normal_ref: (3, H, W)
    intrinsic_matrix, extrinsic_matrix = viewpoint_cam.get_calib_matrix_nerf(scale=scale)
    st = max(int(scale/2)-1,0)
    if offset is not None:
        offset = offset[st::scale,st::scale]
    normal_ref = normal_from_depth_image(depth[st::scale,st::scale], 
                                            intrinsic_matrix.to(depth.device), 
                                            extrinsic_matrix.to(depth.device), offset)

    normal_ref = normal_ref.permute(2,0,1)
    return normal_ref

def render(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, override_color = None,
           app_model: AppModel=None, return_plane = True, return_depth_normal = True,
           return_projective = False, pnfsurf_confidence: torch.Tensor = None,
           projective_pnf_confidence: torch.Tensor = None,
           projective_pnf_strength: float = 0.0, ray_reg: float = -1.0, opt=None):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    screenspace_points_abs = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
        screenspace_points_abs.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    means3D = pc.get_xyz
    means2D = screenspace_points
    means2D_abs = screenspace_points_abs
    opacity = pc.get_opacity

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        scales = pc.get_scaling
        rotations = pc.get_rotation

    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    shs = None
    colors_precomp = None

    if override_color is None:
        if pipe.convert_SHs_python:
            shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree+1)**2)
            dir_pp = (pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1))
            dir_pp_normalized = dir_pp/dir_pp.norm(dim=1, keepdim=True)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        else:
            shs = pc.get_features
    else:
        colors_precomp = override_color

    return_dict = None
    ambisur = bool(getattr(pc, "ambisur_enabled", False))
    settings_class, rasterizer_class = PlaneGaussianRasterizationSettings, PlaneGaussianRasterizer
    extra_settings = {}
    if ambisur:
        from diff_plane_rasterization_pnfsurf_ambisur import GaussianRasterizationSettings, GaussianRasterizer
        settings_class, rasterizer_class = GaussianRasterizationSettings, GaussianRasterizer
        extra_settings = dict(ray_reg=float(ray_reg), trunc_sigma=pc.trunc_sigma, disable_trunc=pc.disable_trunc)
    raster_settings = settings_class(
            image_height=int(viewpoint_camera.image_height),
            image_width=int(viewpoint_camera.image_width),
            tanfovx=tanfovx,
            tanfovy=tanfovy,
            bg=bg_color,
            scale_modifier=scaling_modifier,
            viewmatrix=viewpoint_camera.world_view_transform,
            projmatrix=viewpoint_camera.full_proj_transform,
            sh_degree=pc.active_sh_degree,
            campos=viewpoint_camera.camera_center,
            prefiltered=False,
            render_geo=return_plane,
            debug=pipe.debug,
            **extra_settings
        )

    rasterizer = rasterizer_class(raster_settings=raster_settings)

    if not return_plane:
        rendered_image, radii, out_observe, _, _ = rasterizer(
            means3D = means3D,
            means2D = means2D,
            means2D_abs = means2D_abs,
            shs = shs,
            colors_precomp = colors_precomp,
            opacities = opacity,
            scales = scales,
            rotations = rotations,
            cov3D_precomp = cov3D_precomp)
        
        return_dict =  {"render": rendered_image,
                        "viewspace_points": screenspace_points,
                        "viewspace_points_abs": screenspace_points_abs,
                        "visibility_filter" : radii > 0,
                        "radii": radii,
                        "out_observe": out_observe}
        if app_model is not None and pc.use_app:
            appear_ab = app_model.appear_ab[torch.tensor(viewpoint_camera.uid).cuda()]
            app_image = torch.exp(appear_ab[0]) * rendered_image + appear_ab[1]
            return_dict.update({"app_image": app_image})
        return return_dict

    global_normal = pc.get_normal(viewpoint_camera)
    local_normal = global_normal @ viewpoint_camera.world_view_transform[:3,:3]
    pts_in_cam = means3D @ viewpoint_camera.world_view_transform[:3,:3] + viewpoint_camera.world_view_transform[3,:3]
    depth_z = pts_in_cam[:, 2]
    local_distance = (local_normal * pts_in_cam).sum(-1).abs()
    input_all_map = torch.zeros((means3D.shape[0], 13 if ambisur else 11), device=means3D.device, dtype=means3D.dtype)
    input_all_map[:, :3] = local_normal
    input_all_map[:, 3] = 1.0
    input_all_map[:, 4] = local_distance
    if pnfsurf_confidence is not None and pnfsurf_confidence.shape[0] != means3D.shape[0]:
        raise ValueError(
            f"PNFSurf confidence has {pnfsurf_confidence.shape[0]} entries for "
            f"{means3D.shape[0]} Gaussians"
        )
    if pnfsurf_confidence is not None and return_projective:
        raise ValueError("PNFSurf confidence rendering and projective rendering are mutually exclusive")
    if pnfsurf_confidence is not None:
        # Channel 5 is unused unless projective rendering is requested.  Reuse
        # it for an alpha-composited per-Gaussian PNF confidence map so TSDF
        # fusion can reject unsupported surface pixels without changing RGB or
        # depth optimization.
        input_all_map[:, 5] = pnfsurf_confidence.detach().clamp(0.0, 1.0)

    if return_projective:
        global_axis = pc.get_smallest_axis()
        local_axis = global_axis @ viewpoint_camera.world_view_transform[:3, :3]
        local_axis = torch.nn.functional.normalize(local_axis, dim=-1, eps=1e-8)
        input_all_map[:, 5] = local_axis[:, 0] * local_axis[:, 0]
        input_all_map[:, 6] = local_axis[:, 1] * local_axis[:, 1]
        input_all_map[:, 7] = local_axis[:, 2] * local_axis[:, 2]
        input_all_map[:, 8] = local_axis[:, 0] * local_axis[:, 1]
        input_all_map[:, 9] = local_axis[:, 0] * local_axis[:, 2]
        input_all_map[:, 10] = local_axis[:, 1] * local_axis[:, 2]
        if projective_pnf_confidence is not None:
            from pnfsurf_pca import projective_reliability
            reliability = projective_reliability(
                projective_pnf_confidence, projective_pnf_strength)
            if reliability.shape != (means3D.shape[0],):
                raise ValueError('PNF projective reliability has incompatible shape')
            # Six existing tensor channels suffice: their trace carries support.
            # RGB, alpha, normals and plane-depth channels are not changed.
            input_all_map[:, 5:11] = input_all_map[:, 5:11] * reliability[:, None]

    if ambisur:
        from ambisur_integration import dual_end_mask
        ambiguous = dual_end_mask(
            pc._features_rest,
            getattr(opt, "ambisur_sh_upper_ratio", .95),
            getattr(opt, "ambisur_sh_lower_ratio", .1),
            getattr(opt, "ambisur_sh_lower_max", 1.0),
            reference_compat=getattr(opt, "ambisur_reference_compat", False))
        input_all_map[:, 11] = ambiguous.to(input_all_map.dtype)
        input_all_map[:, 12] = depth_z

    rendered_image, radii, out_observe, out_all_map, plane_depth = rasterizer(
        means3D = means3D,
        means2D = means2D,
        means2D_abs = means2D_abs,
        shs = shs,
        colors_precomp = colors_precomp,
        opacities = opacity,
        scales = scales,
        rotations = rotations,
        all_map = input_all_map,
        cov3D_precomp = cov3D_precomp)

    rendered_normal = out_all_map[0:3]
    rendered_alpha = out_all_map[3:4, ]
    rendered_distance = out_all_map[4:5, ]
    
    return_dict =  {"render": rendered_image,
                    "viewspace_points": screenspace_points,
                    "viewspace_points_abs": screenspace_points_abs,
                    "visibility_filter" : radii > 0,
                    "radii": radii,
                    "out_observe": out_observe,
                    "rendered_normal": rendered_normal,
                    "rendered_alpha": rendered_alpha,
                    "plane_depth": plane_depth,
                    "rendered_distance": rendered_distance
                    }

    if ambisur:
        return_dict["rendered_unc"] = out_all_map[11:12]
        return_dict["ambisur_selected"] = ambiguous

    if pnfsurf_confidence is not None:
        return_dict["rendered_confidence"] = (
            out_all_map[5:6] / rendered_alpha.clamp_min(1.0e-6)
        ).clamp(0.0, 1.0)

    if return_projective:
        tensor_map = torch.zeros(
            (3, 3, out_all_map.shape[1], out_all_map.shape[2]),
            device=out_all_map.device,
            dtype=out_all_map.dtype,
        )
        tensor_map[0, 0] = out_all_map[5]
        tensor_map[1, 1] = out_all_map[6]
        tensor_map[2, 2] = out_all_map[7]
        tensor_map[0, 1] = tensor_map[1, 0] = out_all_map[8]
        tensor_map[0, 2] = tensor_map[2, 0] = out_all_map[9]
        tensor_map[1, 2] = tensor_map[2, 1] = out_all_map[10]
        tensor_map = tensor_map / rendered_alpha.clamp_min(1e-6)
        if projective_pnf_confidence is not None:
            from pnfsurf_pca import normalize_supported_projective
            tensor_map, supported_alpha = normalize_supported_projective(
                tensor_map, rendered_alpha)
            return_dict['projective_alpha'] = supported_alpha
        return_dict.update({"projective_tensor": tensor_map})
    
    if app_model is not None and pc.use_app:
        appear_ab = app_model.appear_ab[torch.tensor(viewpoint_camera.uid).cuda()]
        app_image = torch.exp(appear_ab[0]) * rendered_image + appear_ab[1]
        return_dict.update({"app_image": app_image})   
        if ambisur:
            return_dict["app_image_detach"] = (
                torch.exp(appear_ab[0]).detach() * rendered_image + appear_ab[1].detach())

    if return_depth_normal:
        depth_normal = render_normal(viewpoint_camera, plane_depth.squeeze()) * (rendered_alpha).detach()
        return_dict.update({"depth_normal": depth_normal})
    
    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    return return_dict
