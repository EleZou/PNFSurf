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

from argparse import ArgumentParser, Namespace
import sys
import os

class GroupParams:
    pass

class ParamGroup:
    def __init__(self, parser: ArgumentParser, name : str, fill_none = False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            shorthand = False
            if key.startswith("_"):
                shorthand = True
                key = key[1:]
            t = type(value)
            value = value if not fill_none else None 
            if shorthand:
                if t == bool:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, action="store_true")
                else:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, type=t)
            else:
                if t == bool:
                    group.add_argument("--" + key, default=value, action="store_true")
                else:
                    group.add_argument("--" + key, default=value, type=t)

    def extract(self, args):
        group = GroupParams()
        for arg in vars(args).items():
            if arg[0] in vars(self) or ("_" + arg[0]) in vars(self):
                setattr(group, arg[0], arg[1])
        return group

class ModelParams(ParamGroup): 
    def __init__(self, parser, sentinel=False):
        self.sh_degree = 3
        self.backbone = "ambisur"
        self.ambisur_trunc_sigma = 2.0
        self.ambisur_disable_trunc = False
        self.allow_backbone_transfer = False
        self._source_path = ""
        self._model_path = ""
        self._images = "images"
        self._resolution = -1
        self._white_background = False
        self.data_device = "cpu"
        self.eval = True
        self.preload_img = True
        self.ncc_scale = 1.0
        self.multi_view_num = 8
        self.multi_view_max_angle = 30
        self.multi_view_min_dis = 0.01
        self.multi_view_max_dis = 1.5
        # Ambi-PNFSurf uses DA3 only as an optional, independently generated
        # geometry prior. COLMAP cameras remain the training cameras.
        self.ambi_prior = False
        self.ambi_prior_seed = False
        self.ambi_prior_full_seed = False
        self.ambi_prior_ply = ""
        self.ambi_prior_da3_only = False
        self.ambi_prior_scale = 1.4207
        self.ambi_prior_voxel = 0.03
        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        g.source_path = os.path.abspath(g.source_path)
        return g

class PipelineParams(ParamGroup):
    def __init__(self, parser):
        self.convert_SHs_python = False
        self.compute_cov3D_python = False
        self.debug = False
        super().__init__(parser, "Pipeline Parameters")

class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        self.iterations = 30_000
        self.exposure_policy = 'auto'
        self.exposure_decision_path = ''
        # AmbiSuR components, independent of the unchanged initialization.
        self.ambisur_depth_weight = 0.1
        self.ambisur_use_mono = False
        self.ambisur_mono_overall = False
        self.ambisur_reference_compat = False
        self.ambisur_mono_cache = ""
        self.ambisur_depth_from_iter = 1000
        self.ambisur_conf_quantile = 0.0
        self.ambisur_unc_weight = 0.1
        self.ambisur_unc_from_iter = 7000
        self.ambisur_unc_decay = 1.0
        self.ambisur_sh_upper_ratio = 0.95
        self.ambisur_sh_lower_ratio = 0.1
        self.ambisur_sh_lower_max = 1.0
        self.ambisur_ray_color_lambda = 1e-5
        self.ambisur_ray_from_iter = 5000
        self.position_lr_init = 0.00016
        self.position_lr_final = 0.0000016
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 30_000
        self.feature_lr = 0.0025
        self.opacity_lr = 0.05
        self.scaling_lr = 0.005
        self.rotation_lr = 0.001
        self.percent_dense = 0.001
        self.lambda_dssim = 0.2
        self.densification_interval = 100
        self.opacity_reset_interval = 3000
        self.densify_from_iter = 500
        self.densify_until_iter = 15_000
        self.densify_grad_threshold = 0.0002
        self.scale_loss_weight = 100.0
        
        self.wo_image_weight = False
        self.single_view_weight = 0.015
        self.single_view_weight_from_iter = 7000

        self.use_virtul_cam = False
        self.virtul_cam_prob = 0.5
        self.use_multi_view_trim = True
        self.multi_view_ncc_weight = 0.15
        self.multi_view_geo_weight = 0.03
        self.multi_view_weight_from_iter = 7000
        self.multi_view_patch_size = 3
        self.multi_view_sample_num = 102400
        self.multi_view_pixel_noise_th = 1.0
        self.wo_use_geo_occ_aware = False

        self.opacity_cull_threshold = 0.005
        self.densify_abs_grad_threshold = 0.0008
        self.abs_split_radii2D_threshold = 20
        self.max_abs_split_points = 50_000
        self.max_all_points = 6000_000
        self.pnfsurf_study_save_field = False
        self.pnfsurf_tangent_penalty = "legacy"
        self.pnfsurf_tangent_distance_scale = 0.01
        self.pnfsurf_visibility_mode = "frustum"
        self.pnfsurf_visibility_mass_fraction = 1e-8
        self.exposure_compensation = True
        self.random_background = False
        # Low-frequency prior bootstrap. The branch is off unless explicitly
        # enabled and is stopped before final PNF construction.
        self.ambi_prior_depth = False
        self.ambi_prior_weight = 0.02
        self.ambi_prior_start = 1000
        self.ambi_prior_end = 15000
        self.ambi_prior_blur = 9
        self.ambi_prior_conf_quantile = 0.80
        self.ambi_prior_ramp = 2000
        # PNFSurf field and radiance graph options.
        self.pnfsurf = False
        self.pnfsurf_disable_radiance = False
        self.pnfsurf_radiance_sigma = 0.10
        # Preserve historical runs; the paper experiment explicitly selects paper.
        self.pnfsurf_radiance_mode = "legacy"
        self.pnfsurf_pca_mode = "none"
        self.pnfsurf_pca_strength = 0.10
        self.pnfsurf_pca_isotropy = 0.001
        self.pnfsurf_pca_backend = "torch"
        # Independent opt-in PNF optimization ablations; defaults preserve legacy.
        self.pnfsurf_stats_backend = "legacy"
        self.pnfsurf_spectral_backend = "torch"
        self.pnfsurf_robust_covariance = False
        self.pnfsurf_residual_strength = 0.0
        self.pnfsurf_split_confidence = False
        self.pnfsurf_predict_warm_start = False
        self.pnfsurf_prediction_beta = 0.5
        # Eq.11 inner field objective, separate from the four outer losses.
        # Opt-in preserves historical experiments exactly when lambda is zero.
        self.pnfsurf_lambda_img = 0.0
        self.pnfsurf_img_min_alpha = 0.5
        self.pnfsurf_img_gpu_budget_mb = 6144
        # Same objective/tolerance, but stop on the prox-gradient at Y instead
        # of waiting for the unrelated consecutive-FISTA-iterate difference.
        self.pnfsurf_img_mapping_stop = False
        self.pnfsurf_img_mode = 'exact'
        self.pnfsurf_img_operator = 'replay'
        self.pnfsurf_img_weight_cache_mb = 12288
        self.pnfsurf_img_temporal_interval = 32
        self.pnfsurf_img_temporal_guard = 'strict'
        self.pnfsurf_img_local_preconditioned = False
        self.pnfsurf_img_exact_local_preconditioned = False
        self.pnfsurf_img_exact_audit_every = 10
        self.pnfsurf_img_mm_max_updates = 32
        self.pnfsurf_img_certificate_scale = 1.0
        self.pnfsurf_img_node_tolerance = 0.0
        # Explicit block-coordinate schedule, not stale rendering coefficients.
        # Base Gaussian losses execute every iteration. PNFSurf experiment
        # recipes synchronize optional PNF losses with each field update.
        self.pnfsurf_field_update_interval = 1
        self.pnfsurf_sync_loss_with_field = True
        self.pnfsurf_profile_interval = 0
        self.pnfsurf_legacy = False
        self.pnfsurf_disable_graph = False
        self.pnfsurf_disable_axis = False
        self.pnfsurf_disable_tan = False
        self.pnfsurf_disable_overlap = False
        self.pnfsurf_disable_eigengap = False
        self.pnfsurf_hard_field = False
        self.pnfsurf_unsigned_only = False
        self.pnfsurf_graph_k = 16
        # Visibility-aware graph reliability controls.  These are deliberately
        # conservative for the late-stage PNF polishing experiment.
        self.pnfsurf_axis_compatibility = 0.25
        self.pnfsurf_graph_opacity_threshold = 0.05
        self.pnfsurf_min_degree = 4
        self.pnfsurf_degree_saturation = 8.0
        self.pnfsurf_dispersion_temperature = 0.15
        self.pnfsurf_allow_graph_fallback = False
        # Zero keeps every valid symmetrized-kNN edge in the fixed graph.
        self.pnfsurf_max_edges = 0
        # Zero means use every valid graph edge in L_tan (no sampling).
        self.pnfsurf_tangent_max_edges = 0
        # PNF is only meaningful after the AbsGS point set has stopped
        # changing.  The default densification schedule ends at 15k.
        self.pnfsurf_start_iter = 15_000
        # PNF is a diagnostic/ablation field by default.  Training-time
        # coupling must be explicitly scheduled after validating graph
        # support; otherwise stale or mixed-surface graph targets can move
        # Gaussian centers away from PGSR's photometric/depth optimum.
        self.pnfsurf_coupling_start_iter = 30_001
        self.pnfsurf_field_refresh = "15000,22000,28000"
        # Pixel-space projective losses are disabled by default.  They remain
        # available as an explicit ablation via --pnfsurf_projective_start_iter.
        self.pnfsurf_projective_start_iter = 30_001
        # Update the PNF field every iteration after pnfsurf_start_iter. Existing
        # edges are reweighted from current positions; the kNN topology is
        # rebuilt when accumulated displacement reaches the configured gate.
        self.pnfsurf_refresh_every_iter = False
        self.pnfsurf_realtime_solver_steps = 1
        self.pnfsurf_topology_position_threshold = 0.25
        self.pnfsurf_topology_max_interval = 100
        self.pnfsurf_solver_max_steps = 200
        self.pnfsurf_solver_tol = 1.0e-4
        self.pnfsurf_solver_chunk_size = 250_000
        # Formal experiments can require every full and warm-started solve to
        # meet the configured residual tolerance instead of silently accepting
        # a max-step iterate.
        self.pnfsurf_require_convergence = False
        self.pnfsurf_axis_ramp_iters = 2_000
        self.pnfsurf_beta_s = 0.20
        self.pnfsurf_beta_t = 0.10
        self.pnfsurf_beta_q = 0.10
        self.pnfsurf_projective_render = True
        self.pnfsurf_lambda_axis = 0.05
        self.pnfsurf_lambda_tan = 0.01
        self.pnfsurf_lambda_sv_proj = 0.05
        self.pnfsurf_lambda_mv_proj = 0.05
        self.pnfsurf_confidence_threshold = 0.20
        # Optional uncertainty-aware reweighting of PGSR's existing normal
        # supervision.  It is off by default and never adds a new geometry
        # target or moves Gaussian centers directly.
        self.pnfsurf_confidence_reweight_normals = False
        self.pnfsurf_confidence_floor = 0.50
        self.pnfsurf_confidence_power = 1.0
        # Ambi-PNFSurf reliability routing and negative controls.
        self.pnfsurf_prior_gate = True
        self.pnfsurf_global_prior_gate = False
        self.pnfsurf_dual_tail_routing = True
        self.pnfsurf_prior_support_gate = True
        self.pnfsurf_disable_dual_tail = False
        self.pnfsurf_disable_prior_support = False
        self.pnfsurf_tangent_prior_threshold = 0.70
        self.pnfsurf_depth_relative_threshold = 0.20
        # Use the calibrated prior depth to reject occluded Gaussians from a
        # graph observation. The default remains off for compatibility.
        self.pnfsurf_occlusion_aware_visibility = False
        self.pnfsurf_visibility_prior_relative_threshold = 0.10
        self.pnfsurf_visibility_prior_abs_threshold = 0.05
        self.pnfsurf_visibility_prior_conf_quantile = 0.20
        # Edge-aware PNFSurf controls.  Depth jumps are treated as hard
        # boundaries only when they persist across multiple shared views;
        # smooth weights still retain useful curved-surface neighbors.
        self.pnfsurf_edge_aware = True
        # Explicit negative control for the edge-aware ablation.  The
        # historical default remains enabled unless this flag is supplied.
        self.pnfsurf_disable_edge_aware = False
        self.pnfsurf_depth_jump_threshold = 0.35
        self.pnfsurf_depth_jump_fraction = 0.50
        self.pnfsurf_depth_jump_min_views = 2
        self.pnfsurf_depth_abs_threshold = 0.05
        self.pnfsurf_curvature_temperature = 0.20
        self.pnfsurf_curvature_floor = 0.12
        self.pnfsurf_robust_delta = 0.15
        self.pnfsurf_pixel_edge_quantile = 0.90
        self.pnfsurf_pixel_depth_quantile = 0.95
        self.pnfsurf_pixel_edge_dilation = 1
        self.pnfsurf_pixel_edge_floor = 0.02
        self.pnfsurf_mv_min_alpha = 0.05
        # Edge/curvature protections for full training-time coupling. These
        # are explicit opt-ins so historical runs retain their exact behavior.
        self.pnfsurf_freeze_geometry_reference = False
        self.pnfsurf_freeze_pixel_boundaries = False
        self.pnfsurf_tangent_curvature_deadzone = 0.0
        self.pnfsurf_mv_normalized_similarity = False
        self.pnfsurf_mv_stopgrad = False
        self.pnfsurf_gradient_ratio = 0.0
        self.pnfsurf_gradient_ratio_interval = 100
        self.pnfsurf_smooth_weight = 0.30
        self.pnfsurf_refresh_steps = 4
        super().__init__(parser, "Optimization Parameters")

def get_combined_args(parser : ArgumentParser):
    cmdlne_string = sys.argv[1:]
    cfgfile_string = "Namespace()"
    args_cmdline = parser.parse_args(cmdlne_string)

    try:
        cfgfilepath = os.path.join(args_cmdline.model_path, "cfg_args")
        print("Looking for config file in", cfgfilepath)
        with open(cfgfilepath) as cfg_file:
            print("Config file found: {}".format(cfgfilepath))
            cfgfile_string = cfg_file.read()
    except TypeError:
        print("Config file not found at")
        pass
    args_cfgfile = eval(cfgfile_string)

    merged_dict = vars(args_cfgfile).copy()
    for k,v in vars(args_cmdline).items():
        if v != None:
            merged_dict[k] = v
    return Namespace(**merged_dict)
