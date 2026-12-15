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
from datetime import datetime
import torch
import random
import numpy as np
from random import randint
from ambisur_integration import ray_color_weight
from utils.loss_utils import l1_loss, ssim, lncc, get_img_grad_weight
from utils.graphics_utils import patch_offsets, patch_warp
from gaussian_renderer import render, network_gui
import sys, time
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
import cv2
import uuid
from tqdm import tqdm
from utils.image_utils import psnr, erode
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams
from scene.app_model import AppModel
from scene.cameras import Camera
from projective_field import ProjectiveSurfaceField
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False
import time
import torch.nn.functional as F

def setup_seed(seed):
     torch.manual_seed(seed)
     torch.cuda.manual_seed_all(seed)
     np.random.seed(seed)
     random.seed(seed)
     torch.backends.cudnn.deterministic = True
setup_seed(22)

def gen_virtul_cam(cam, trans_noise=1.0, deg_noise=15.0):
    Rt = np.zeros((4, 4))
    Rt[:3, :3] = cam.R.transpose()
    Rt[:3, 3] = cam.T
    Rt[3, 3] = 1.0
    C2W = np.linalg.inv(Rt)

    translation_perturbation = np.random.uniform(-trans_noise, trans_noise, 3)
    rotation_perturbation = np.random.uniform(-deg_noise, deg_noise, 3)
    rx, ry, rz = np.deg2rad(rotation_perturbation)
    Rx = np.array([[1, 0, 0],
                    [0, np.cos(rx), -np.sin(rx)],
                    [0, np.sin(rx), np.cos(rx)]])
    
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)],
                    [0, 1, 0],
                    [-np.sin(ry), 0, np.cos(ry)]])
    
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0],
                    [np.sin(rz), np.cos(rz), 0],
                    [0, 0, 1]])
    R_perturbation = Rz @ Ry @ Rx

    C2W[:3, :3] = C2W[:3, :3] @ R_perturbation
    C2W[:3, 3] = C2W[:3, 3] + translation_perturbation
    Rt = np.linalg.inv(C2W)
    virtul_cam = Camera(100000, Rt[:3, :3].transpose(), Rt[:3, 3], cam.FoVx, cam.FoVy,
                        cam.image_width, cam.image_height,
                        cam.image_path, cam.image_name, 100000,
                        trans=np.array([0.0, 0.0, 0.0]), scale=1.0, 
                        preload_img=False, data_device = "cuda")
    return virtul_cam

def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from):
    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)
    from scripts.auto_exposure import resolve_training_exposure
    resolve_training_exposure(dataset,opt)
    # The immutable distribution manifest identifies the source; avoid shell
    # copies and leaking unrelated working-tree files into each model folder.
    import json
    from pathlib import Path
    (Path(dataset.model_path) / 'method_config.json').write_text(
        json.dumps(dict(vars(opt), backbone=dataset.backbone), indent=2) + '\n')
    initialization = Path(dataset.source_path)/'initialization.json'
    seed_mode = 'da3_only' if dataset.ambi_prior_da3_only else 'original_pnfsurf'
    if initialization.is_file():
        seed_mode = json.loads(initialization.read_text()).get('seed_mode', seed_mode)
    reference_compat = dataset.backbone == 'ambisur' and opt.ambisur_reference_compat
    (Path(dataset.model_path) / 'method_identity.json').write_text(json.dumps(dict(
        project='PNFSurf', name='PNFSurf-'+dataset.backbone,
        backbone=dataset.backbone,
        initialization=seed_mode,
        ambisur_prior_variant=('mono' if opt.ambisur_use_mono else 'metric')
                              if dataset.backbone=='ambisur' else 'none',
        upstream_ambisur_commit='88d64054f53e0eba9ce49198282edf4a67fc8ca8',
        truncation_sigma=dataset.ambisur_trunc_sigma,
        allow_backbone_transfer=dataset.allow_backbone_transfer,
        amr_parameter_separation=('upstream_executable_full_parameter_gradients' if reference_compat
                                  else 'paper_selected_xyz_rotation')), indent=2) + '\n')
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)
    from ambisur_integration import validate_prior_inputs
    if gaussians.ambisur_enabled:
        validate_prior_inputs(scene, opt)
    pnfsurf_field = ProjectiveSurfaceField(opt)
    from pnf_acceleration import require_verified_acceleration
    acceleration_manifest = require_verified_acceleration(pnfsurf_field, scene.model_path)
    pnfsurf_field.require_accelerated = acceleration_manifest is not None

    app_model = AppModel()
    app_model.train()
    app_model.cuda()
    
    if checkpoint:
        checkpoint_payload = torch.load(checkpoint, map_location='cuda')
        saved_backbone = (checkpoint_payload.get('backbone', 'pgsr')
                          if isinstance(checkpoint_payload, dict) else 'pgsr')
        if saved_backbone != dataset.backbone and not dataset.allow_backbone_transfer:
            raise ValueError('Checkpoint backbone differs; an intentional transfer requires --allow_backbone_transfer')
        if isinstance(checkpoint_payload, dict) and "gaussians" in checkpoint_payload:
            first_iter = int(checkpoint_payload["iteration"])
            gaussians.restore(checkpoint_payload["gaussians"], opt)
            app_model.restore(checkpoint_payload["app_model"])
        else:
            # Retain compatibility with the historical two-item checkpoints.
            model_params, first_iter = checkpoint_payload
            gaussians.restore(model_params, opt)
            app_model.load_weights(os.path.dirname(checkpoint), iteration=first_iter)
            del model_params
        # A payload kept alive here retains obsolete full-size CUDA parameters
        # and Adam moments after subsequent split/prune replaces their storage.
        del checkpoint_payload
        import gc
        gc.collect()
        torch.cuda.empty_cache()

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    ema_single_view_for_log = 0.0
    ema_multi_view_geo_for_log = 0.0
    ema_multi_view_pho_for_log = 0.0
    normal_loss, geo_loss, ncc_loss = None, None, None
    prior_depth_loss = None
    ambisur_depth_loss, ambisur_unc_loss = None, None
    prior_valid_fraction = None
    projective_loss, multi_view_projective_loss = None, None
    axis_loss, tangent_loss = None, None
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1
    debug_path = os.path.join(scene.model_path, "debug")
    os.makedirs(debug_path, exist_ok=True)

    profile_interval=int(getattr(opt,'pnfsurf_profile_interval',0))
    profile_rows=[]
    # Diagnostic-only bounded run. Keep opt.iterations=30000 and all original
    # schedules/weights; do not mislabel a shortened run as a final experiment.
    memory_probe_steps=int(os.environ.get('PNFSURF_RUN_MEMORY_PROBE_STEPS','0'))
    if memory_probe_steps and not (1<=memory_probe_steps<=100 and checkpoint):
        raise ValueError('Memory probes require a checkpoint and 1..100 diagnostic steps')
    probe_stop = first_iter+memory_probe_steps-1 if memory_probe_steps else int(os.environ.get('PNFSURF_RUN_RUNTIME_PROBE_STOP', '0'))
    if probe_stop and not memory_probe_steps and not (first_iter+99 <= probe_stop < min(first_iter+1000, opt.iterations)):
        raise ValueError('Runtime probe must contain 100..1000 steps and stop before training end')
    from pnfsurf_topology_state import remove_nonfinite_with_state
    import json as study_json
    from pathlib import Path as StudyPath
    (StudyPath(scene.model_path) / 'study_config.json').write_text(
        study_json.dumps({k: v for k, v in vars(opt).items() if not k.startswith('_')}, indent=2) + '\n')
    pnfsurf_field.study_tangent_penalty = opt.pnfsurf_tangent_penalty
    pnfsurf_field.study_tangent_distance_scale = opt.pnfsurf_tangent_distance_scale
    pnfsurf_field.study_visibility_mode = opt.pnfsurf_visibility_mode
    pnfsurf_field.study_visibility_threshold = opt.pnfsurf_visibility_mass_fraction
    pnfsurf_field.study_render_pipe = pipe
    if opt.pnfsurf_visibility_mode not in ('frustum', 'contribution'):
        raise ValueError('Unknown study visibility mode')
    probe_wall_started = time.perf_counter() if probe_stop else None
    ambisur_execution = dict(backbone=dataset.backbone, metric_depth_steps=0, mono_depth_steps=0,
        amorphous_regularizer_steps=0, native_ray_color_steps=0)
    pnf_schedule_execution=dict(field_update_interval=pnfsurf_field.field_update_interval,
        loss_synchronized_with_field=pnfsurf_field.sync_loss_with_field,
        schedule_origin_iteration=pnfsurf_field.start_iteration,first_iteration=first_iter,
        field_update_iterations=[],pnf_loss_iterations=[],completed_iterations=0)
    for iteration in range(first_iter, opt.iterations + 1):
        if memory_probe_steps:
            from scripts.gpu_memory_diagnostic import record_memory
            record_memory(scene.model_path,iteration,'iteration_start')
        if profile_interval>0:
            torch.cuda.synchronize()
            profile_started=time.perf_counter()
            profile_field_updates_before=len(pnfsurf_field.refresh_records)
        removed_nonfinite = remove_nonfinite_with_state(gaussians, pnfsurf_field, iteration, scene.model_path)
        if removed_nonfinite:
            print(f"[PNFSurf] removed {removed_nonfinite} non-finite Gaussian rows "
                  f"before iteration {iteration}; auxiliary topology synchronized")
        # if network_gui.conn == None:
        #     network_gui.try_connect()
        # while network_gui.conn != None:
        #     try:
        #         net_image_bytes = None
        #         custom_cam, do_training, pipe.convert_SHs_python, pipe.compute_cov3D_python, keep_alive, scaling_modifer = network_gui.receive()
        #         if custom_cam != None:
        #             net_image = render(custom_cam, gaussians, pipe, background, scaling_modifer)["render"]
        #             net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
        #         network_gui.send(net_image_bytes, dataset.source_path)
        #         if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
        #             break
        #     except Exception as e:
        #         network_gui.conn = None

        iter_start.record()
        projective_loss, multi_view_projective_loss = None, None
        axis_loss, tangent_loss = None, None
        prior_depth_loss = None
        ambisur_depth_loss, ambisur_unc_loss = None, None
        prior_valid_fraction = None
        pnf_loss_evaluated=False
        gaussians.update_learning_rate(iteration)
        pnf_step=pnfsurf_field.training_step_active(iteration)
        pnf_updated=False
        if pnf_step and pnfsurf_field.needs_refresh(gaussians, iteration):
            # Previous visibility tables are local intermediates. Drop them
            # before constructing the next image cache / replacement tables.
            visibility, projected_depth = None, None
            if (
                pnfsurf_field.refresh_every_iteration
                and pnfsurf_field.field is not None
                and not pnfsurf_field.observations_need_refresh(gaussians, iteration, scene.getTrainCameras())
            ):
                visibility, projected_depth = None, None
            else:
                from pnf_refresh_schedule import prepare as prepare_refresh
                prepare_refresh(pnfsurf_field,gaussians,scene.getTrainCameras(),pipe,iteration)
                visibility, projected_depth = pnfsurf_field.projected_visibility(
                    gaussians, scene.getTrainCameras(), return_depth=True
                )
            pnfsurf_field.refresh_if_needed(gaussians, iteration, visibility, projected_depth,
                                         cameras=scene.getTrainCameras(), render_pipe=pipe)
            pnf_updated=True
            pnf_schedule_execution['field_update_iterations'].append(iteration)
            visibility, projected_depth = None, None
        if memory_probe_steps:record_memory(scene.model_path,iteration,'after_PNF')
        projective_active = pnfsurf_field.projective_active_at(iteration)
        prior_active = (
            bool(getattr(dataset, "ambi_prior", False))
            and bool(getattr(opt, "ambi_prior_depth", False))
            and int(getattr(opt, "ambi_prior_start", 1000)) <= iteration <= int(getattr(opt, "ambi_prior_end", 15000))
        )
        confidence_reweight_active = (
            pnf_step and pnfsurf_field.confidence_reweight_normals
            and pnfsurf_field.has_current_field(gaussians)
        )
        pnf_projective_confidence = (
            gaussians._pnfsurf_confidence
            if pnf_step and pnfsurf_field.pca_confidence_enabled
            and pnfsurf_field.has_current_field(gaussians) else None
        )
        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))

        gt_image, gt_image_gray = viewpoint_cam.get_image()
        if iteration > 1000 and opt.exposure_compensation:
            gaussians.use_app = True

        # Render
        if (iteration - 1) == debug_from:
            pipe.debug = True

        bg = torch.rand((3), device="cuda") if opt.random_background else background
        render_pkg = render(viewpoint_cam, gaussians, pipe, bg, app_model=app_model,
                            return_plane=(gaussians.ambisur_enabled or iteration>opt.single_view_weight_from_iter or prior_active),
                            return_depth_normal=(gaussians.ambisur_enabled or iteration>opt.single_view_weight_from_iter),
                            return_projective=projective_active and getattr(pnfsurf_field, "projective_render", False),
                            pnfsurf_confidence=(gaussians._pnfsurf_confidence
                                             if confidence_reweight_active else None),
                            projective_pnf_confidence=pnf_projective_confidence,
                            projective_pnf_strength=pnfsurf_field.pca_strength, opt=opt,
                            ray_reg=ray_color_weight(iteration, opt) if gaussians.ambisur_enabled else -1.0)
        image, viewspace_point_tensor, visibility_filter, radii = \
            render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]
        
        # Loss
        ssim_loss = (1.0 - ssim(image, gt_image))
        if 'app_image' in render_pkg and ssim_loss < 0.5:
            app_image = render_pkg['app_image']
            Ll1 = l1_loss(app_image, gt_image)
            if gaussians.ambisur_enabled:
                ssim_loss = 1.0 - ssim(render_pkg['app_image_detach'], gt_image)
        else:
            Ll1 = l1_loss(image, gt_image)
        image_loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * ssim_loss
        loss = image_loss.clone()
        pnfsurf_aux_loss = loss.new_zeros(())

        # AmbiSuR-inspired low-frequency scaffold repair.  The prior is
        # detached, confidence-gated, low-pass, and active only in the early
        # bootstrap. PGSR's original geometry losses remain unchanged.
        if prior_active and "plane_depth" in render_pkg:
            prior_depth, prior_conf = viewpoint_cam.get_prior(
                render_pkg["plane_depth"].shape[-2], render_pkg["plane_depth"].shape[-1]
            )
            if prior_depth is not None:
                conf_threshold = torch.quantile(
                    prior_conf.flatten(), float(getattr(opt, "ambi_prior_conf_quantile", 0.80))
                )
                valid = (prior_conf >= conf_threshold).to(prior_depth.dtype)
                alpha = render_pkg.get("rendered_alpha", torch.ones_like(prior_depth[None]))
                valid = valid * alpha.squeeze(0).detach().clamp(0.0, 1.0)
                prior_valid_fraction = valid.mean().detach()
                depth_pred = render_pkg["plane_depth"].squeeze(0)
                kernel = max(int(getattr(opt, "ambi_prior_blur", 9)), 1)
                if kernel % 2 == 0:
                    kernel += 1
                if kernel > 1:
                    depth_pred_lp = F.avg_pool2d(
                        depth_pred[None, None], kernel, stride=1, padding=kernel // 2
                    ).squeeze(0).squeeze(0)
                    prior_depth_lp = F.avg_pool2d(
                        prior_depth[None, None], kernel, stride=1, padding=kernel // 2
                    ).squeeze(0).squeeze(0)
                else:
                    depth_pred_lp, prior_depth_lp = depth_pred, prior_depth
                residual = F.smooth_l1_loss(depth_pred_lp, prior_depth_lp, reduction="none")
                ramp_iters = max(int(getattr(opt, "ambi_prior_ramp", 2000)), 1)
                ramp = min(1.0, max(0.0, (iteration - int(getattr(opt, "ambi_prior_start", 1000)) + 1) / ramp_iters))
                prior_depth_loss = float(getattr(opt, "ambi_prior_weight", 0.02)) * ramp * (
                    residual * valid
                ).sum() / valid.sum().clamp_min(1.0)
                loss += prior_depth_loss
                if iteration in (int(getattr(opt, "ambi_prior_start", 1000)),
                                 int(getattr(opt, "ambi_prior_end", 15000))):
                    print("[PNFSurf] prior depth: "
                          f"valid={prior_valid_fraction.item():.6f} "
                          f"loss={prior_depth_loss.item():.8f} "
                          f"pred=({depth_pred_lp.detach().min().item():.3f},"
                          f"{depth_pred_lp.detach().max().item():.3f}) "
                          f"target=({prior_depth_lp.detach().min().item():.3f},"
                          f"{prior_depth_lp.detach().max().item():.3f})")
        
        # scale loss
        if visibility_filter.sum() > 0:
            scale = gaussians.get_scaling[visibility_filter]
            sorted_scale, _ = torch.sort(scale, dim=-1)
            min_scale_loss = sorted_scale[...,0]
            loss += opt.scale_loss_weight * min_scale_loss.mean()
        # single-view loss
        if iteration > opt.single_view_weight_from_iter:
            weight = opt.single_view_weight
            normal = render_pkg["rendered_normal"]
            depth_normal = render_pkg["depth_normal"]

            image_weight = (1.0 - get_img_grad_weight(gt_image))
            image_weight = (image_weight).clamp(0,1).detach() ** 2
            normal_pixel_weight = (
                image_weight if not opt.wo_image_weight else torch.ones_like(image_weight)
            )
            if confidence_reweight_active and "rendered_confidence" in render_pkg:
                confidence = render_pkg["rendered_confidence"].squeeze(0).detach()
                floor = pnfsurf_field.confidence_floor
                power = pnfsurf_field.confidence_power
                confidence_weight = floor + (1.0 - floor) * confidence.clamp(0.0, 1.0).pow(power)
                normal_pixel_weight = normal_pixel_weight * confidence_weight
            from ambisur_integration import single_view_normal_loss
            normal_loss = single_view_normal_loss(normal, depth_normal, normal_pixel_weight,
                                                  weight, reference_compat=reference_compat)
            loss += normal_loss

            if projective_active:
                edge_prior_depth, _ = viewpoint_cam.get_prior(
                    render_pkg["plane_depth"].shape[-2], render_pkg["plane_depth"].shape[-1]
                )
                projective_pixel_weight = pnfsurf_field.pixel_edge_weight(
                    gt_image,
                    render_pkg["plane_depth"],
                    render_pkg.get("rendered_alpha"),
                    torch.ones_like(image_weight) if opt.wo_image_weight else image_weight,
                    cache_key=(f"camera-{getattr(viewpoint_cam, 'uid', viewpoint_cam.image_name)}-"
                               f"{render_pkg['plane_depth'].shape[-2]}x{render_pkg['plane_depth'].shape[-1]}"),
                    reference_depth=edge_prior_depth,
                )
                if "projective_tensor" in render_pkg:
                    projective_loss = pnfsurf_field.lambda_sv_proj * pnfsurf_field.projective_pixel_loss(
                        render_pkg["projective_tensor"], depth_normal,
                        render_pkg.get("projective_alpha", render_pkg["rendered_alpha"]), projective_pixel_weight,
                    )
                else:
                    projective_loss = pnfsurf_field.lambda_sv_proj * pnfsurf_field.unsigned_pixel_loss(
                        normal, depth_normal, projective_pixel_weight
                    )
                pnfsurf_aux_loss = pnfsurf_aux_loss + projective_loss
                pnf_loss_evaluated=True

        coupling_scale = pnfsurf_field.coupling_scale(iteration) if pnfsurf_field.active else 0.0
        if pnf_step and pnfsurf_field.active and coupling_scale > 0.0:
            axis_loss = coupling_scale * pnfsurf_field.lambda_axis * pnfsurf_field.axis_loss(gaussians)
            tangent_loss = coupling_scale * pnfsurf_field.lambda_tan * pnfsurf_field.tangent_loss(
                pnfsurf_field.tangent_gaussians(gaussians))
            pnfsurf_aux_loss = pnfsurf_aux_loss + axis_loss + tangent_loss
            pnf_loss_evaluated=True

        # multi-view loss
        if iteration > opt.multi_view_weight_from_iter:
            nearest_cam = None if len(viewpoint_cam.nearest_id) == 0 else scene.getTrainCameras()[random.sample(viewpoint_cam.nearest_id,1)[0]]
            use_virtul_cam = False
            if opt.use_virtul_cam and (np.random.random() < opt.virtul_cam_prob or nearest_cam is None):
                nearest_cam = gen_virtul_cam(viewpoint_cam, trans_noise=dataset.multi_view_max_dis, deg_noise=dataset.multi_view_max_angle)
                use_virtul_cam = True
            if nearest_cam is not None:
                patch_size = opt.multi_view_patch_size
                sample_num = opt.multi_view_sample_num
                pixel_noise_th = opt.multi_view_pixel_noise_th
                total_patch_size = (patch_size * 2 + 1) ** 2
                ncc_weight = opt.multi_view_ncc_weight
                geo_weight = opt.multi_view_geo_weight
                ## compute geometry consistency mask and loss
                H, W = render_pkg['plane_depth'].squeeze().shape
                ix, iy = torch.meshgrid(
                    torch.arange(W), torch.arange(H), indexing='xy')
                pixels = torch.stack([ix, iy], dim=-1).float().to(render_pkg['plane_depth'].device)

                nearest_render_pkg = render(nearest_cam, gaussians, pipe, bg, app_model=app_model,
                                            return_plane=True, return_depth_normal=False,
                                            return_projective=projective_active and getattr(pnfsurf_field, "projective_render", False),
                                            projective_pnf_confidence=pnf_projective_confidence,
                                            projective_pnf_strength=pnfsurf_field.pca_strength)

                reference_projective_weight = None
                nearest_projective_weight = None
                if projective_active:
                    reference_prior_depth, _ = viewpoint_cam.get_prior(
                        render_pkg["plane_depth"].shape[-2], render_pkg["plane_depth"].shape[-1]
                    )
                    reference_projective_weight = pnfsurf_field.pixel_edge_weight(
                        gt_image,
                        render_pkg["plane_depth"],
                        render_pkg.get("rendered_alpha"),
                        torch.ones_like(image_weight) if opt.wo_image_weight else image_weight,
                        cache_key=(f"camera-{getattr(viewpoint_cam, 'uid', viewpoint_cam.image_name)}-"
                                   f"{render_pkg['plane_depth'].shape[-2]}x{render_pkg['plane_depth'].shape[-1]}"),
                        reference_depth=reference_prior_depth,
                    )
                    nearest_image, _ = nearest_cam.get_image()
                    nearest_image_weight = (
                        torch.ones_like(nearest_image[0])
                        if opt.wo_image_weight
                        else 1.0 - get_img_grad_weight(nearest_image)
                    )
                    nearest_projective_weight = pnfsurf_field.pixel_edge_weight(
                        nearest_image,
                        nearest_render_pkg["plane_depth"],
                        nearest_render_pkg.get("rendered_alpha"),
                        nearest_image_weight,
                        cache_key=(f"camera-{getattr(nearest_cam, 'uid', nearest_cam.image_name)}-"
                                   f"{nearest_render_pkg['plane_depth'].shape[-2]}x{nearest_render_pkg['plane_depth'].shape[-1]}"),
                        reference_depth=nearest_cam.get_prior(
                            nearest_render_pkg["plane_depth"].shape[-2],
                            nearest_render_pkg["plane_depth"].shape[-1],
                        )[0],
                    )

                pts = gaussians.get_points_from_depth(viewpoint_cam, render_pkg['plane_depth'])
                pts_in_nearest_cam = pts @ nearest_cam.world_view_transform[:3,:3] + nearest_cam.world_view_transform[3,:3]
                map_z, d_mask = gaussians.get_points_depth_in_depth_map(nearest_cam, nearest_render_pkg['plane_depth'], pts_in_nearest_cam)
                
                pts_in_nearest_cam = pts_in_nearest_cam / (pts_in_nearest_cam[:,2:3])
                pts_in_nearest_cam = pts_in_nearest_cam * map_z.squeeze()[...,None]
                R = torch.tensor(nearest_cam.R).float().cuda()
                T = torch.tensor(nearest_cam.T).float().cuda()
                pts_ = (pts_in_nearest_cam-T)@R.transpose(-1,-2)
                pts_in_view_cam = pts_ @ viewpoint_cam.world_view_transform[:3,:3] + viewpoint_cam.world_view_transform[3,:3]
                pts_projections = torch.stack(
                            [pts_in_view_cam[:,0] * viewpoint_cam.Fx / pts_in_view_cam[:,2] + viewpoint_cam.Cx,
                            pts_in_view_cam[:,1] * viewpoint_cam.Fy / pts_in_view_cam[:,2] + viewpoint_cam.Cy], -1).float()
                pixel_noise = torch.norm(pts_projections - pixels.reshape(*pts_projections.shape), dim=-1)
                if not opt.wo_use_geo_occ_aware:
                    d_mask = d_mask & (pixel_noise < pixel_noise_th)
                    weights = (1.0 / torch.exp(pixel_noise)).detach()
                    weights[~d_mask] = 0
                else:
                    d_mask = d_mask
                    weights = torch.ones_like(pixel_noise)
                    weights[~d_mask] = 0
                if iteration % 200 == 0:
                    gt_img_show = ((gt_image).permute(1,2,0).clamp(0,1)[:,:,[2,1,0]]*255).detach().cpu().numpy().astype(np.uint8)
                    if 'app_image' in render_pkg:
                        img_show = ((render_pkg['app_image']).permute(1,2,0).clamp(0,1)[:,:,[2,1,0]]*255).detach().cpu().numpy().astype(np.uint8)
                    else:
                        img_show = ((image).permute(1,2,0).clamp(0,1)[:,:,[2,1,0]]*255).detach().cpu().numpy().astype(np.uint8)
                    normal_show = (((normal+1.0)*0.5).permute(1,2,0).clamp(0,1)*255).detach().cpu().numpy().astype(np.uint8)
                    depth_normal_show = (((depth_normal+1.0)*0.5).permute(1,2,0).clamp(0,1)*255).detach().cpu().numpy().astype(np.uint8)
                    d_mask_show = (weights.float()*255).detach().cpu().numpy().astype(np.uint8).reshape(H,W)
                    d_mask_show_color = cv2.applyColorMap(d_mask_show, cv2.COLORMAP_JET)
                    depth = render_pkg['plane_depth'].squeeze().detach().cpu().numpy()
                    depth_i = (depth - depth.min()) / (depth.max() - depth.min() + 1e-20)
                    depth_i = (depth_i * 255).clip(0, 255).astype(np.uint8)
                    depth_color = cv2.applyColorMap(depth_i, cv2.COLORMAP_JET)
                    distance = render_pkg['rendered_distance'].squeeze().detach().cpu().numpy()
                    distance_i = (distance - distance.min()) / (distance.max() - distance.min() + 1e-20)
                    distance_i = (distance_i * 255).clip(0, 255).astype(np.uint8)
                    distance_color = cv2.applyColorMap(distance_i, cv2.COLORMAP_JET)
                    image_weight = image_weight.detach().cpu().numpy()
                    image_weight = (image_weight * 255).clip(0, 255).astype(np.uint8)
                    image_weight_color = cv2.applyColorMap(image_weight, cv2.COLORMAP_JET)
                    row0 = np.concatenate([gt_img_show, img_show, normal_show, distance_color], axis=1)
                    row1 = np.concatenate([d_mask_show_color, depth_color, depth_normal_show, image_weight_color], axis=1)
                    image_to_show = np.concatenate([row0, row1], axis=0)
                    cv2.imwrite(os.path.join(debug_path, "%05d"%iteration + "_" + viewpoint_cam.image_name + ".jpg"), image_to_show)

                if d_mask.sum() > 0:
                    geo_loss = geo_weight * ((weights * pixel_noise)[d_mask]).mean()
                    loss += geo_loss
                    if use_virtul_cam is False:
                        with torch.no_grad():
                            ## sample mask
                            d_mask = d_mask.reshape(-1)
                            valid_indices = torch.arange(d_mask.shape[0], device=d_mask.device)[d_mask]
                            if d_mask.sum() > sample_num:
                                index = np.random.choice(d_mask.sum().cpu().numpy(), sample_num, replace = False)
                                valid_indices = valid_indices[index]

                            weights = weights.reshape(-1)[valid_indices]
                            ## sample ref frame patch
                            pixels = pixels.reshape(-1,2)[valid_indices]
                            offsets = patch_offsets(patch_size, pixels.device)
                            ori_pixels_patch = pixels.reshape(-1, 1, 2) / viewpoint_cam.ncc_scale + offsets.float()
                            
                            H, W = gt_image_gray.squeeze().shape
                            pixels_patch = ori_pixels_patch.clone()
                            pixels_patch[:, :, 0] = 2 * pixels_patch[:, :, 0] / (W - 1) - 1.0
                            pixels_patch[:, :, 1] = 2 * pixels_patch[:, :, 1] / (H - 1) - 1.0
                            ref_gray_val = F.grid_sample(gt_image_gray.unsqueeze(1), pixels_patch.view(1, -1, 1, 2), align_corners=True)
                            ref_gray_val = ref_gray_val.reshape(-1, total_patch_size)

                            ref_to_neareast_r = nearest_cam.world_view_transform[:3,:3].transpose(-1,-2) @ viewpoint_cam.world_view_transform[:3,:3]
                            ref_to_neareast_t = -ref_to_neareast_r @ viewpoint_cam.world_view_transform[3,:3] + nearest_cam.world_view_transform[3,:3]

                        ## compute Homography
                        ref_local_n = render_pkg["rendered_normal"].permute(1,2,0)
                        ref_local_n = ref_local_n.reshape(-1,3)[valid_indices]

                        ref_local_d = render_pkg['rendered_distance'].squeeze()
                        # rays_d = viewpoint_cam.get_rays()
                        # rendered_normal2 = render_pkg["rendered_normal"].permute(1,2,0).reshape(-1,3)
                        # ref_local_d = render_pkg['plane_depth'].view(-1) * ((rendered_normal2 * rays_d.reshape(-1,3)).sum(-1).abs())
                        # ref_local_d = ref_local_d.reshape(*render_pkg['plane_depth'].shape)

                        ref_local_d = ref_local_d.reshape(-1)[valid_indices]
                        H_ref_to_neareast = ref_to_neareast_r[None] - \
                            torch.matmul(ref_to_neareast_t[None,:,None].expand(ref_local_d.shape[0],3,1), 
                                        ref_local_n[:,:,None].expand(ref_local_d.shape[0],3,1).permute(0, 2, 1))/ref_local_d[...,None,None]
                        H_ref_to_neareast = torch.matmul(nearest_cam.get_k(nearest_cam.ncc_scale)[None].expand(ref_local_d.shape[0], 3, 3), H_ref_to_neareast)
                        H_ref_to_neareast = H_ref_to_neareast @ viewpoint_cam.get_inv_k(viewpoint_cam.ncc_scale)
                        
                        ## compute neareast frame patch
                        grid = patch_warp(H_ref_to_neareast.reshape(-1,3,3), ori_pixels_patch)
                        grid[:, :, 0] = 2 * grid[:, :, 0] / (W - 1) - 1.0
                        grid[:, :, 1] = 2 * grid[:, :, 1] / (H - 1) - 1.0
                        projective_grid = grid[:, total_patch_size // 2].detach()
                        _, nearest_image_gray = nearest_cam.get_image()
                        sampled_gray_val = F.grid_sample(nearest_image_gray[None], grid.reshape(1, -1, 1, 2), align_corners=True)
                        sampled_gray_val = sampled_gray_val.reshape(-1, total_patch_size)
                        
                        ## compute loss
                        ncc, ncc_mask = lncc(ref_gray_val, sampled_gray_val)
                        mask = ncc_mask.reshape(-1)
                        ncc = ncc.reshape(-1) * weights
                        ncc = ncc[mask].squeeze()

                        if mask.sum() > 0:
                            ncc_loss = ncc_weight * ncc.mean()
                            loss += ncc_loss

                        if (
                            projective_active
                            and "projective_tensor" in render_pkg
                            and "projective_tensor" in nearest_render_pkg
                            and valid_indices.numel() > 0
                        ):
                            nearest_edge_sample = F.grid_sample(
                                nearest_projective_weight[None, None],
                                projective_grid.reshape(1, -1, 1, 2),
                                mode="bilinear",
                                padding_mode="zeros",
                                align_corners=True,
                            ).reshape(-1).detach()
                            reference_edge_sample = reference_projective_weight.reshape(-1)[valid_indices]
                            mv_projective_weight = weights * reference_edge_sample * nearest_edge_sample
                            multi_view_projective_loss = pnfsurf_field.lambda_mv_proj * pnfsurf_field.multiview_projective_loss(
                                render_pkg["projective_tensor"],
                                nearest_render_pkg["projective_tensor"],
                                render_pkg.get("projective_alpha", render_pkg["rendered_alpha"]),
                                nearest_render_pkg.get("projective_alpha", nearest_render_pkg["rendered_alpha"]),
                                valid_indices,
                                projective_grid,
                                viewpoint_cam,
                                nearest_cam,
                                mv_projective_weight,
                                photometric_mask=mask,
                            )
                            pnfsurf_aux_loss = pnfsurf_aux_loss + multi_view_projective_loss
                            pnf_loss_evaluated=True

        if reference_compat:
            from ambisur_integration import prior_losses
            ambisur_depth_loss, ambisur_unc_loss = prior_losses(
                viewpoint_cam, render_pkg, scene.cameras_extent, iteration, opt)
            loss = loss + ambisur_depth_loss
        gradient_scale = 1.0
        if pnfsurf_aux_loss.requires_grad and pnfsurf_field.gradient_ratio > 0.0:
            if iteration % pnfsurf_field.gradient_ratio_interval == 0:
                geometry_params = (
                    gaussians._xyz, gaussians._rotation, gaussians._scaling,
                )
                base_grads = torch.autograd.grad(
                    loss, geometry_params, retain_graph=True, allow_unused=True,
                )
                aux_grads = torch.autograd.grad(
                    pnfsurf_aux_loss, geometry_params, retain_graph=True, allow_unused=True,
                )
                base_norm_sq = loss.new_zeros(())
                aux_norm_sq = loss.new_zeros(())
                base_norm_sq = base_norm_sq + sum(
                    grad.detach().square().sum() for grad in base_grads if grad is not None
                )
                aux_norm_sq = aux_norm_sq + sum(
                    grad.detach().square().sum() for grad in aux_grads if grad is not None
                )
                if float(aux_norm_sq.item()) > 0.0:
                    gradient_scale = min(
                        1.0,
                        pnfsurf_field.gradient_ratio * float(
                            torch.sqrt(base_norm_sq / aux_norm_sq).item()
                        ),
                    )
                else:
                    gradient_scale = 1.0
                pnfsurf_field.last_gradient_scale = gradient_scale
                pnfsurf_field.record_gradient_scale(
                    iteration,
                    float(torch.sqrt(base_norm_sq).item()),
                    float(torch.sqrt(aux_norm_sq).item()),
                    gradient_scale,
                )
            else:
                gradient_scale = pnfsurf_field.last_gradient_scale
        loss = loss + gradient_scale * pnfsurf_aux_loss
        if pnf_loss_evaluated:
            pnf_schedule_execution['pnf_loss_iterations'].append(iteration)
        amr_gradients = []
        if gaussians.ambisur_enabled:
            from ambisur_integration import prior_losses, isolated_amr_gradients
            if not reference_compat:
                ambisur_depth_loss, ambisur_unc_loss = prior_losses(
                    viewpoint_cam, render_pkg, scene.cameras_extent, iteration, opt)
                loss = loss + ambisur_depth_loss
            if iteration > opt.ambisur_depth_from_iter:
                depth_counter = 'mono_depth_steps' if opt.ambisur_use_mono else 'metric_depth_steps'
                ambisur_execution[depth_counter] += 1
            if ray_color_weight(iteration, opt) > 0:
                ambisur_execution['native_ray_color_steps'] += 1
            if ambisur_unc_loss.requires_grad:
                ambisur_execution['amorphous_regularizer_steps'] += 1
                if reference_compat:
                    from ambisur_integration import reference_amr_backward
                    reference_amr_backward(ambisur_unc_loss, render_pkg)
                else:
                    # Disable native ray-color gradients in the independent AMR render.
                    amr_package = render(viewpoint_cam, gaussians, pipe, bg,
                        app_model=app_model, return_plane=True, return_depth_normal=True,
                        ray_reg=-1.0, opt=opt)
                    _, ambisur_unc_loss = prior_losses(
                        viewpoint_cam, amr_package, scene.cameras_extent, iteration, opt,
                        include_depth_loss=False)
                    amr_gradients = isolated_amr_gradients(
                        ambisur_unc_loss, gaussians, amr_package["ambisur_selected"], amr_package)
                    del amr_package
        if memory_probe_steps:record_memory(scene.model_path,iteration,'before_backward')
        loss.backward()
        if memory_probe_steps:record_memory(scene.model_path,iteration,'after_backward')
        if amr_gradients:
            from ambisur_integration import accumulate_amr_gradients
            accumulate_amr_gradients(amr_gradients)
        iter_end.record()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * image_loss.item() + 0.6 * ema_loss_for_log
            ema_single_view_for_log = 0.4 * normal_loss.item() if normal_loss is not None else 0.0 + 0.6 * ema_single_view_for_log
            ema_multi_view_geo_for_log = 0.4 * geo_loss.item() if geo_loss is not None else 0.0 + 0.6 * ema_multi_view_geo_for_log
            ema_multi_view_pho_for_log = 0.4 * ncc_loss.item() if ncc_loss is not None else 0.0 + 0.6 * ema_multi_view_pho_for_log
            if iteration % 10 == 0:
                loss_dict = {
                    "Loss": f"{ema_loss_for_log:.{5}f}",
                    "Single": f"{ema_single_view_for_log:.{5}f}",
                    "Geo": f"{ema_multi_view_geo_for_log:.{5}f}",
                    "Pho": f"{ema_multi_view_pho_for_log:.{5}f}",
                    "PProj": f"{projective_loss.item():.{5}f}" if projective_loss is not None else "0.00000",
                    "MVProj": f"{multi_view_projective_loss.item():.{5}f}" if multi_view_projective_loss is not None else "0.00000",
                    "Axis": f"{axis_loss.item():.{5}f}" if axis_loss is not None else "0.00000",
                    "Tan": f"{tangent_loss.item():.{5}f}" if tangent_loss is not None else "0.00000",
                    ("PNFSurfScale" if pnfsurf_field.pnfsurf else "PNFSurfLegacyScale"): f"{gradient_scale:.{3}f}",
                    "Prior": f"{prior_depth_loss.item():.{5}f}" if prior_depth_loss is not None else "0.00000",
                    "AmbiDepth": f"{float(ambisur_depth_loss):.5f}" if ambisur_depth_loss is not None else "0",
                    "AmbiAMR": f"{float(ambisur_unc_loss):.5f}" if ambisur_unc_loss is not None else "0",
                    "PriorV": f"{prior_valid_fraction.item():.{5}f}" if prior_valid_fraction is not None else "0.00000",
                    "Points": f"{len(gaussians.get_xyz)}"
                }
                progress_bar.set_postfix(loss_dict)
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Log and save
            training_report(tb_writer, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, render, (pipe, background), app_model)
            if (iteration in saving_iterations):
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)
                    
            # Densification
            if iteration < opt.densify_until_iter:
                # Keep track of max radii in image-space for pruning
                mask = (render_pkg["out_observe"] > 0) & visibility_filter
                gaussians.max_radii2D[mask] = torch.max(gaussians.max_radii2D[mask], radii[mask])
                viewspace_point_tensor_abs = render_pkg["viewspace_points_abs"]
                gaussians.add_densification_stats(viewspace_point_tensor, viewspace_point_tensor_abs, visibility_filter)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(opt.densify_grad_threshold, opt.densify_abs_grad_threshold, 
                                                opt.opacity_cull_threshold, scene.cameras_extent, size_threshold)
            
            # multi-view observe trim
            if opt.use_multi_view_trim and iteration % 1000 == 0 and iteration < opt.densify_until_iter:
                observe_the = 2
                observe_cnt = torch.zeros_like(gaussians.get_opacity)
                for view in scene.getTrainCameras():
                    render_pkg_tmp = render(view, gaussians, pipe, bg, app_model=app_model, return_plane=False, return_depth_normal=False)
                    out_observe = render_pkg_tmp["out_observe"]
                    observe_cnt[out_observe > 0] += 1
                prune_mask = (observe_cnt < observe_the).squeeze()
                if prune_mask.sum() > 0:
                    gaussians.prune_points(prune_mask)

            # reset_opacity
            if iteration < opt.densify_until_iter:
                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()

            # Optimizer step
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                app_model.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none = True)
                app_model.optimizer.zero_grad(set_to_none = True)

            from pnf_refresh_memory import checkpoint_due
            if checkpoint_due(iteration, checkpoint_iterations):
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                checkpoint_path = scene.model_path + "/chkpnt" + str(iteration) + ".pth"
                checkpoint_temporary = checkpoint_path + ".tmp"
                torch.save({
                    "gaussians": gaussians.capture(),
                    "app_model": app_model.capture(),
                    "iteration": int(iteration),
                    "backbone": dataset.backbone,
                }, checkpoint_temporary)
                os.replace(checkpoint_temporary, checkpoint_path)
                app_model.save_weights(scene.model_path, iteration)
                from pnf_refresh_memory import retire_recovery_checkpoints
                removed = retire_recovery_checkpoints(scene.model_path, iteration, checkpoint_iterations)
                if removed:
                    print('[PNFSurf storage] Retired older recovery files:', ', '.join(removed))
            pnf_schedule_execution['completed_iterations']+=1
            pnf_schedule_execution['last_completed_iteration']=iteration
            if profile_interval>0:
                torch.cuda.synchronize()
                profile_rows.append(dict(iteration=iteration,seconds=time.perf_counter()-profile_started,
                    field_update=len(pnfsurf_field.refresh_records)>profile_field_updates_before,
                    pnf_loss_active=pnf_loss_evaluated))
                if len(profile_rows)>=profile_interval or iteration==opt.iterations:
                    import json
                    record=dict(first_iteration=profile_rows[0]['iteration'],last_iteration=iteration,
                        iterations=len(profile_rows),seconds=sum(r['seconds'] for r in profile_rows),
                        field_updates=sum(r['field_update'] for r in profile_rows),
                        pnf_loss_iterations=sum(r['pnf_loss_active'] for r in profile_rows),
                        includes_evaluation_and_checkpoint_io=True,
                        field_update_interval=pnfsurf_field.field_update_interval,
                        peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
                    record['seconds_per_iteration']=record['seconds']/record['iterations']
                    with open(os.path.join(scene.model_path,'training_speed.jsonl'),'a') as handle:
                        handle.write(json.dumps(record)+'\n')
                    print('[PNFSurf speed] '+json.dumps(record),flush=True)
                    pnfsurf_field.save_stats(scene.model_path)
                    (StudyPath(scene.model_path)/'pnf_schedule_execution.json').write_text(
                        study_json.dumps(pnf_schedule_execution,indent=2)+'\n')
                    profile_rows=[]
            if probe_stop and iteration >= probe_stop:
                (StudyPath(scene.model_path)/'pnf_schedule_execution.json').write_text(
                    study_json.dumps(pnf_schedule_execution,indent=2)+'\n')
                pnfsurf_field.save_stats(scene.model_path)
                (StudyPath(scene.model_path) / 'backbone_execution.json').write_text(
                    study_json.dumps(ambisur_execution, indent=2) + '\n')
                (StudyPath(scene.model_path) / 'runtime_probe.done.json').write_text(study_json.dumps(
                    dict(kind='runtime_probe_not_final_experiment', first_iteration=first_iter,
                         last_iteration=iteration, configured_iterations=opt.iterations,
                         memory_diagnostic=bool(memory_probe_steps),
                         training_wall_seconds=time.perf_counter()-probe_wall_started,
                         scientific_parameters_changed=False,
                         numerical_inference_changed=os.environ.get('PNFSURF_RUN_TOPOLOGY_PROXY','0')=='1',
                         approximation='current_all_view_topology_tangent' if os.environ.get('PNFSURF_RUN_TOPOLOGY_PROXY','0')=='1' else None,
                         field_update_interval=pnfsurf_field.field_update_interval,
                         final_metrics_generated=False), indent=2)+'\n')
                print('[PNFSurf runtime probe] bounded diagnostic finished; not a full experiment', flush=True)
                return
    
    app_model.save_weights(scene.model_path, opt.iterations)
    (StudyPath(scene.model_path)/'pnf_schedule_execution.json').write_text(
        study_json.dumps(pnf_schedule_execution,indent=2)+'\n')
    (StudyPath(scene.model_path) / 'backbone_execution.json').write_text(
        study_json.dumps(ambisur_execution, indent=2) + '\n')
    pnfsurf_field.save_stats(scene.model_path)
    if opt.pnfsurf_study_save_field and pnfsurf_field.has_current_field(gaussians):
        torch.save(dict(field=gaussians._pnfsurf_field.detach().cpu(),
            confidence=gaussians._pnfsurf_confidence.detach().cpu(),
            xyz=gaussians.get_xyz.detach().cpu(), iteration=opt.iterations),
            os.path.join(scene.model_path, 'study_field.pth'))
    torch.cuda.empty_cache()

def prepare_output_and_logger(args):    
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str=os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])

        
    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer

def training_report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene : Scene, renderFunc, renderArgs, app_model):
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/l1_loss', Ll1.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)

    # Report test and samples of training set
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = ({'name': 'test', 'cameras' : scene.getTestCameras()}, 
                              {'name': 'train', 'cameras' : [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]})

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                for idx, viewpoint in enumerate(config['cameras']):
                    out = renderFunc(viewpoint, scene.gaussians, *renderArgs, app_model=app_model)
                    image = out["render"]
                    if 'app_image' in out:
                        image = out['app_image']
                    image = torch.clamp(image, 0.0, 1.0)
                    gt_image, _ = viewpoint.get_image()
                    gt_image = torch.clamp(gt_image.to("cuda"), 0.0, 1.0)
                    if tb_writer and (idx < 5):
                        tb_writer.add_images(config['name'] + "_view_{}/render".format(viewpoint.image_name), image[None], global_step=iteration)
                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name), gt_image[None], global_step=iteration)
                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()
                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])
                print("\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(iteration, config['name'], l1_test, psnr_test))
                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)

        if tb_writer:
            tb_writer.add_histogram("scene/opacity_histogram", scene.gaussians.get_opacity, iteration)
            tb_writer.add_scalar('total_points', scene.gaussians.get_xyz.shape[0], iteration)
        torch.cuda.empty_cache()

if __name__ == "__main__":
    torch.set_num_threads(8)
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6007)
    parser.add_argument('--debug_from', type=int, default=-100)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    parser.add_argument("--method_config", type=str, default=None)
    preliminary, _ = parser.parse_known_args()
    if preliminary.method_config:
        import json
        with open(preliminary.method_config) as stream:
            method_recipe = json.load(stream)
            recipe = dict(method_recipe['training'], **method_recipe.get('model', {}))
        supported = {action.dest for action in parser._actions}
        unknown = set(recipe) - supported
        if unknown:
            parser.error('Unsupported method settings: ' + ', '.join(sorted(unknown)))
        parser.set_defaults(**recipe)
    args = parser.parse_args(sys.argv[1:])
    if args.pnfsurf_tangent_penalty != 'legacy':
        parser.error('This release contains only the fixed legacy tangent penalty')
    args.save_iterations.append(args.iterations)
    
    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    # Start GUI server, configure and run training
    # network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations, args.checkpoint_iterations, args.start_checkpoint, args.debug_from)

    # All done
    print("\nTraining complete.")
