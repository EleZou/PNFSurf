#!/usr/bin/env python3
"""Projective Gaussian Surface Field and convex PNF optimization.

The PNF subproblem is solved outside autograd on a fixed, undirected Gaussian
graph. Every tensor is constrained to the PSD, unit-trace convex hull of
normal-axis projectors. The objective contains local tangent fitting, a
strictly positive soft-PCA anchor, and Hessian, midpoint-gradient, and
midpoint-value overlap residuals.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

try:
    from pnfsurf_gpu_ops import TRITON_AVAILABLE, triton_edge_gradient, triton_base_gradient
except Exception:  # pragma: no cover - optional acceleration dependency
    TRITON_AVAILABLE = False
    triton_edge_gradient = None
    triton_base_gradient = None

try:
    from pnfsurf_psd_ops import reconstruct_psd
except ImportError:
    reconstruct_psd = None

def _projective_tensor(axis: torch.Tensor) -> torch.Tensor:
    axis = F.normalize(axis, dim=-1, eps=1e-8)
    return axis[..., :, None] * axis[..., None, :]


def _project_simplex(values: torch.Tensor) -> torch.Tensor:
    """Euclidean projection of the last dimension onto the probability simplex."""
    sorted_values, _ = torch.sort(values, dim=-1, descending=True)
    cssv = sorted_values.cumsum(dim=-1) - 1.0
    steps = torch.arange(1, values.shape[-1] + 1, device=values.device, dtype=values.dtype)
    support = sorted_values - cssv / steps > 0
    rho = support.sum(dim=-1, keepdim=True).clamp_min(1)
    theta = cssv.gather(-1, rho - 1) / rho.to(values.dtype)
    return (values - theta).clamp_min(0.0)


def _project_psd_trace_one(matrix: torch.Tensor, chunk_size: int = 100_000,
                           backend='torch', diagnostics=None) -> torch.Tensor:
    """Exact Frobenius projection onto symmetric PSD unit-trace tensors."""
    def project(block: torch.Tensor) -> torch.Tensor:
        block = 0.5 * (block + block.transpose(-1, -2))
        if backend == 'jacobi':
            from pnfsurf_spectral import checked_eigh
            values, vectors = checked_eigh(block, chunk_size, diagnostics)
        else:
            values, vectors = torch.linalg.eigh(block)
        if reconstruct_psd is not None and block.is_cuda and block.dtype == torch.float32:
            return reconstruct_psd(values, vectors)
        values = _project_simplex(values)
        return (vectors * values.unsqueeze(-2)) @ vectors.transpose(-1, -2)

    # Formal Room0 runs fit in one solver chunk. Avoid copying the complete
    # projected field through a one-element torch.cat on every FISTA step.
    if matrix.shape[0] <= chunk_size:
        return project(matrix)
    # Reuse one output buffer instead of allocating a list and concatenating
    # every FISTA step. This is numerically identical and matters for the
    # multi-million-point Mip-NeRF360 field.
    output = torch.empty_like(matrix)
    for start in range(0, matrix.shape[0], chunk_size):
        stop = min(start + chunk_size, matrix.shape[0])
        output[start:stop].copy_(project(matrix[start:stop]))
    return output


def _chunked_eigh(matrix: torch.Tensor, chunk_size: int = 100_000,
                  backend='torch', diagnostics=None):
    """Bound cuSolver batch size without changing the matrices being solved."""
    flat = matrix.reshape(-1, matrix.shape[-2], matrix.shape[-1])
    if backend == 'jacobi':
        from pnfsurf_spectral import checked_eigh
        return checked_eigh(matrix, chunk_size, diagnostics)
    values = matrix.new_empty(flat.shape[:-1])
    vectors = torch.empty_like(flat)
    for start in range(0, flat.shape[0], chunk_size):
        stop = min(start + chunk_size, flat.shape[0])
        block = flat[start:stop]
        try:
            v, q = torch.linalg.eigh(block)
        except RuntimeError as exc:
            if not block.is_cuda or 'cusolver' not in str(exc).lower():
                raise
            v, q = torch.linalg.eigh(block.cpu())
            v, q = v.to(matrix.device), q.to(matrix.device)
        values[start:stop].copy_(v)
        vectors[start:stop].copy_(q)
    return values.reshape(matrix.shape[:-1]), vectors.reshape(matrix.shape)


def _chunked_eigvalsh(matrix,chunk_size=100000):
    flat=matrix.reshape(-1,3,3)
    values=matrix.new_empty((len(flat),3))
    for start in range(0,len(flat),chunk_size):
        block=flat[start:start+chunk_size]
        try:
            result=torch.linalg.eigvalsh(block)
        except RuntimeError as exc:
            if not block.is_cuda or 'cusolver' not in str(exc).lower():raise
            result=torch.linalg.eigvalsh(block.cpu()).to(matrix.device)
        values[start:start+chunk_size].copy_(result)
    return values.reshape(matrix.shape[:-1])


def _soft_pca(scatter: torch.Tensor, relative_temperature: float,
               backend='torch', diagnostics=None) -> Tuple[torch.Tensor, torch.Tensor]:
    # Mip-NeRF360 can produce degenerate covariance blocks at refresh time.
    matrix = 0.5 * (scatter + scatter.transpose(-1, -2))
    matrix = torch.nan_to_num(matrix, nan=0.0, posinf=1.0, neginf=-1.0)
    eye = torch.eye(matrix.shape[-1], device=matrix.device, dtype=matrix.dtype)
    matrix = matrix + eye * 1e-6
    values, vectors = _chunked_eigh(matrix, backend=backend, diagnostics=diagnostics)
    scale = values.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    temperature = (relative_temperature * scale).clamp_min(1e-8)
    logits = -(values - values[..., :1]) / temperature
    probabilities = torch.softmax(logits, dim=-1)
    tensor = (vectors * probabilities.unsqueeze(-2)) @ vectors.transpose(-1, -2)
    confidence = (probabilities[..., 0] - probabilities[..., 1]).clamp(0.0, 1.0)
    return tensor, confidence


def _gradient_magnitude(value: torch.Tensor) -> torch.Tensor:
    """Return a channel-reduced central-difference magnitude map."""
    if value.dim() == 2:
        work = value[None, None]
    elif value.dim() == 3:
        work = value[None]
    else:
        raise ValueError(f"Expected [H,W] or [C,H,W], got {tuple(value.shape)}")
    work = work.float()
    gx = work[..., :, 2:] - work[..., :, :-2]
    gy = work[..., 2:, :] - work[..., :-2, :]
    gx = F.pad(gx, (1, 1, 0, 0), mode="replicate")
    gy = F.pad(gy, (0, 0, 1, 1), mode="replicate")
    return (gx.square() + gy.square() + 1.0e-12).sqrt().mean(dim=1).squeeze(0)


def _edge_strength(response: torch.Tensor, quantile: float, onset: float = 0.5) -> torch.Tensor:
    """Map a nonnegative response to [0,1] using a detached robust scale."""
    finite = response[torch.isfinite(response)]
    if finite.numel() == 0:
        return torch.zeros_like(response)
    q = torch.quantile(finite, float(min(max(quantile, 0.50), 0.999))).clamp_min(1.0e-6)
    return ((response - onset * q) / ((1.0 - onset) * q + 1.0e-6)).clamp(0.0, 1.0)


class ProjectiveSurfaceField:
    """Visibility-aware Gaussian graph and fixed-target convex PNF."""

    def __init__(self, opt):
        self.pnfsurf = bool(getattr(opt, "pnfsurf", False))
        self.radiance_enabled = self.pnfsurf and not bool(getattr(opt, "pnfsurf_disable_radiance", False))
        self.radiance_sigma = float(getattr(opt, "pnfsurf_radiance_sigma", 0.10))
        from pnfsurf_graph import algorithm_version
        self.radiance_mode = str(getattr(opt, 'pnfsurf_radiance_mode', 'legacy'))
        self.radiance_algorithm_version = algorithm_version(self.radiance_mode)
        if self.radiance_mode != 'legacy' and not self.pnfsurf:
            raise ValueError('Paper radiance affinity requires --pnfsurf')
        self.pca_mode = str(getattr(opt, 'pnfsurf_pca_mode', 'none'))
        self.pca_strength = float(getattr(opt, 'pnfsurf_pca_strength', .10))
        self.pca_isotropy = float(getattr(opt, 'pnfsurf_pca_isotropy', .001))
        self.pca_backend = str(getattr(opt, 'pnfsurf_pca_backend', 'torch'))
        if self.pca_mode not in ('none', 'centered', 'confidence', 'all'):
            raise ValueError('Invalid PNFSurf PCA mode')
        if self.pca_backend not in ('torch', 'triton'):
            raise ValueError('Invalid PNFSurf PCA backend')
        if self.pca_mode != 'none' and not self.pnfsurf:
            raise ValueError('PCA integration requires --pnfsurf')
        if not math.isfinite(self.pca_strength) or not 0 <= self.pca_strength <= 1:
            raise ValueError('PCA strength must be finite in [0,1]')
        if not math.isfinite(self.pca_isotropy) or not 0 <= self.pca_isotropy <= .01:
            raise ValueError('PCA isotropy must be finite in [0,.01]')
        self.pca_centered = self.pca_mode in ('centered', 'all') and self.pca_strength > 0
        self.pca_confidence_enabled = self.pca_mode in ('confidence', 'all') and self.pca_strength > 0
        self.pca_summary = {}
        self.stats_backend = str(getattr(opt,'pnfsurf_stats_backend','legacy'))
        self.spectral_backend = str(getattr(opt,'pnfsurf_spectral_backend','torch'))
        self.robust_covariance = bool(getattr(opt,'pnfsurf_robust_covariance',False))
        self.residual_strength = float(getattr(opt,'pnfsurf_residual_strength',0.))
        self.split_confidence = bool(getattr(opt,'pnfsurf_split_confidence',False))
        self.predict_warm_start = bool(getattr(opt,'pnfsurf_predict_warm_start',False))
        self.prediction_beta = float(getattr(opt,'pnfsurf_prediction_beta',.5))
        if self.stats_backend not in ('legacy','joint','csr') or self.spectral_backend not in ('torch','jacobi'):
            raise ValueError('Invalid PNF optimization backend')
        for value in (self.residual_strength,self.prediction_beta):
            if not math.isfinite(value) or not 0<=value<=1:
                raise ValueError('PNF residual strength and prediction beta must be in [0,1]')
        if self.robust_covariance and (not self.pca_centered or self.stats_backend=='legacy'):
            raise ValueError('Robust covariance requires centered PCA and joint/CSR statistics')
        if self.split_confidence and not self.pca_confidence_enabled:
            raise ValueError('Split confidence requires confidence-enabled PCA')
        if self.residual_strength>0 and not self.robust_covariance:
            raise ValueError('Residual statistics require robust covariance')
        if not self.pnfsurf and (self.stats_backend!='legacy' or self.spectral_backend!='torch'
                               or self.predict_warm_start or self.robust_covariance or self.split_confidence):
            raise ValueError('PNF optimizations require --pnfsurf')
        self.spectral_diagnostics = {}
        self._stats_adjacency = None
        self._stats_edge_key = None
        self.prediction_previous = None
        self.tangent_confidence = None
        if self.pnfsurf and (not math.isfinite(self.radiance_sigma) or self.radiance_sigma <= 0):
            raise ValueError('PNFSurf radiance sigma must be finite and positive')
        if self.pnfsurf and getattr(opt, 'pnfsurf_legacy', False):
            raise ValueError('Select --pnfsurf or --pnfsurf_legacy, not both')
        self.enabled = bool(self.pnfsurf or getattr(opt, "pnfsurf_legacy", False) or getattr(opt, "pnfsurf_unsigned_only", False))
        self.disable_graph = bool(getattr(opt, "pnfsurf_disable_graph", False))
        self.disable_axis = bool(getattr(opt, "pnfsurf_disable_axis", False))
        self.disable_tan = bool(getattr(opt, "pnfsurf_disable_tan", False))
        self.unsigned_only = bool(getattr(opt, "pnfsurf_unsigned_only", False))
        self.disable_overlap = bool(getattr(opt, "pnfsurf_disable_overlap", False))
        self.disable_eigengap = bool(getattr(opt, "pnfsurf_disable_eigengap", False))
        self.hard_field = bool(getattr(opt, "pnfsurf_hard_field", False))
        self.projective_render = bool(getattr(opt, "pnfsurf_projective_render", True)) and not self.unsigned_only

        self.graph_k = max(int(getattr(opt, "pnfsurf_graph_k", 16)), 2)
        self.min_degree = max(int(getattr(opt, "pnfsurf_min_degree", 4)), 0)
        self.degree_saturation = max(float(getattr(opt, "pnfsurf_degree_saturation", 8.0)), 1.0)
        self.dispersion_temperature = max(
            float(getattr(opt, "pnfsurf_dispersion_temperature", 0.15)), 1e-4
        )
        self.allow_graph_fallback = bool(getattr(opt, "pnfsurf_allow_graph_fallback", False))
        # Zero keeps every valid graph edge. A positive value is an explicit
        # memory guard and fails loudly instead of silently changing the graph.
        self.max_edges = int(getattr(opt, "pnfsurf_max_edges", 0))
        self.tangent_max_edges = int(getattr(opt, "pnfsurf_tangent_max_edges", 0))
        self.start_iteration = int(getattr(opt, "pnfsurf_start_iter", 15_000))
        self.coupling_start_iteration = int(
            getattr(opt, "pnfsurf_coupling_start_iter", self.start_iteration)
        )
        refresh_text = str(getattr(opt, "pnfsurf_field_refresh", "15000,22000,28000"))
        self.refresh_iterations = tuple(sorted({
            int(item.strip()) for item in refresh_text.split(",") if item.strip()
        }))
        self.projective_start_iteration = int(getattr(opt, "pnfsurf_projective_start_iter", 15_000))
        self.refresh_every_iteration = bool(getattr(opt, "pnfsurf_refresh_every_iter", False))
        self.field_update_interval = int(getattr(opt, 'pnfsurf_field_update_interval', 1))
        self.sync_loss_with_field = bool(getattr(opt,'pnfsurf_sync_loss_with_field',False))
        if self.field_update_interval < 1:
            raise ValueError('pnfsurf_field_update_interval must be positive')
        if self.field_update_interval > 1 and not self.refresh_every_iteration:
            raise ValueError('A periodic field interval requires --pnfsurf_refresh_every_iter')
        self.realtime_solver_steps = max(int(getattr(opt, "pnfsurf_realtime_solver_steps", 200)), 1)
        self.topology_position_threshold = max(
            float(getattr(opt, "pnfsurf_topology_position_threshold", 0.25)), 0.0
        )
        self.topology_max_interval = max(
            int(getattr(opt, "pnfsurf_topology_max_interval", 100)), 1
        )

        self.solver_max_steps = max(int(getattr(opt, "pnfsurf_solver_max_steps", 200)), 1)
        self.solver_tolerance = float(getattr(opt, "pnfsurf_solver_tol", 1e-4))
        self.lambda_img = float(getattr(opt, 'pnfsurf_lambda_img', 0.0))
        self.image_min_alpha = float(getattr(opt, 'pnfsurf_img_min_alpha', .5))
        self.image_gpu_budget_mb = int(getattr(opt, 'pnfsurf_img_gpu_budget_mb', 6144))
        self.image_mapping_stop = bool(getattr(opt, 'pnfsurf_img_mapping_stop', False))
        self.image_mode = str(getattr(opt, 'pnfsurf_img_mode', 'exact'))
        self.image_temporal_interval = int(getattr(opt, 'pnfsurf_img_temporal_interval', 32))
        self.image_temporal_guard = str(getattr(opt, 'pnfsurf_img_temporal_guard', 'strict'))
        self.image_local_preconditioned = bool(getattr(opt, 'pnfsurf_img_local_preconditioned', False))
        self.image_exact_local_preconditioned = bool(getattr(opt, 'pnfsurf_img_exact_local_preconditioned', False))
        if self.image_temporal_guard not in ('strict','mass'):
            raise ValueError('Invalid image temporal drift guard')
        if self.image_temporal_interval < 1:
            raise ValueError('Image temporal interval must be positive')
        self.image_operator = str(getattr(opt, 'pnfsurf_img_operator', 'replay'))
        self.image_weight_cache_mb = int(getattr(opt, 'pnfsurf_img_weight_cache_mb', 12288))
        if self.image_weight_cache_mb < 0:
            raise ValueError('Image weight-cache budget must be nonnegative')
        if self.image_operator not in ('replay', 'fused_cuda', 'fused_cuda_warp', 'fused_cuda_adaptive', 'cached_cuda_warp'):
            raise ValueError('Invalid image GPU operator')
        self.image_exact_audit_every = int(getattr(opt, 'pnfsurf_img_exact_audit_every', 10))
        self.image_majorizer_updates = 0
        self.image_mm_max_updates = int(getattr(opt, 'pnfsurf_img_mm_max_updates', 32))
        self.image_certificate_scale = float(getattr(opt, 'pnfsurf_img_certificate_scale', 1.))
        self.image_node_tolerance = float(getattr(opt, 'pnfsurf_img_node_tolerance', 0.))
        if not 0<self.image_certificate_scale<=1 or not math.isfinite(self.image_node_tolerance) or self.image_node_tolerance<0:
            raise ValueError('Invalid original-objective certificate tolerance')
        if self.image_mm_max_updates < 0:
            raise ValueError('Negative image MM update limit')
        if self.image_mode not in ('exact', 'diagonal_mm', 'certified_mm', 'temporal_mm') or self.image_exact_audit_every < 1:
            raise ValueError('Invalid image approximation mode or exact audit interval')
        if not math.isfinite(self.lambda_img) or self.lambda_img < 0:
            raise ValueError('pnfsurf_lambda_img must be finite and nonnegative')
        if not 0 < self.image_min_alpha <= 1 or self.image_gpu_budget_mb < 1:
            raise ValueError('Invalid image opacity threshold or memory budget')
        if self.lambda_img > 0 and (not self.enabled or self.disable_graph or self.unsigned_only or self.hard_field):
            raise ValueError('Rendering-aware convex PNF requires the soft PSD/unit-trace graph field')
        self.solver_chunk_size = max(int(getattr(opt, "pnfsurf_solver_chunk_size", 250_000)), 1_000)
        # The validated production path uses Triton only for edge-gradient
        # accumulation and keeps the exact eigh PSD projection. Topology uses
        # exact CPU cKDTree neighbors followed by GPU gating/compaction.
        self.require_convergence = bool(getattr(opt, "pnfsurf_require_convergence", False))
        self.axis_ramp_iterations = max(int(getattr(opt, "pnfsurf_axis_ramp_iters", 5_000)), 0)

        self.beta_s = float(getattr(opt, "pnfsurf_beta_s", 0.20))
        self.beta_t = float(getattr(opt, "pnfsurf_beta_t", 0.10))
        self.beta_q = float(getattr(opt, "pnfsurf_beta_q", 0.10))
        self.gamma_weight = float(getattr(opt, "pnfsurf_gamma", 0.10))
        self.anchor_weight = float(getattr(opt, "pnfsurf_anchor_weight", 1.0))
        self.anchor_min = float(getattr(opt, "pnfsurf_anchor_min", 0.25))
        self.soft_pca_temperature = float(getattr(opt, "pnfsurf_soft_pca_temperature", 0.10))
        self.axis_compatibility_threshold = float(getattr(opt, "pnfsurf_axis_compatibility", 0.25))
        self.graph_opacity_threshold = float(getattr(opt, "pnfsurf_graph_opacity_threshold", 0.05))
        self.depth_relative_threshold = float(getattr(opt, "pnfsurf_depth_relative_threshold", 0.20))
        self.occlusion_aware_visibility = bool(
            getattr(opt, "pnfsurf_occlusion_aware_visibility", False)
        )
        self.visibility_prior_relative_threshold = max(
            float(getattr(opt, "pnfsurf_visibility_prior_relative_threshold", 0.10)), 0.0
        )
        self.visibility_prior_abs_threshold = max(
            float(getattr(opt, "pnfsurf_visibility_prior_abs_threshold", 0.05)), 0.0
        )
        self.visibility_prior_conf_quantile = min(max(
            float(getattr(opt, "pnfsurf_visibility_prior_conf_quantile", 0.20)), 0.0
        ), 1.0)

        self.lambda_axis = float(getattr(opt, "pnfsurf_lambda_axis", 0.05))
        self.lambda_tan = float(getattr(opt, "pnfsurf_lambda_tan", 0.01))
        self.lambda_sv_proj = float(getattr(opt, "pnfsurf_lambda_sv_proj", 0.10))
        self.lambda_mv_proj = float(getattr(opt, "pnfsurf_lambda_mv_proj", 0.05))
        self.confidence_threshold = float(getattr(opt, "pnfsurf_confidence_threshold", 0.20))
        self.confidence_reweight_normals = bool(
            getattr(opt, "pnfsurf_confidence_reweight_normals", False)
        )
        self.confidence_floor = float(getattr(opt, "pnfsurf_confidence_floor", 0.50))
        self.confidence_power = float(getattr(opt, "pnfsurf_confidence_power", 1.0))
        self.prior_gate = bool(getattr(opt, "pnfsurf_prior_gate", True))
        self.global_prior_gate = bool(getattr(opt, "pnfsurf_global_prior_gate", False))
        self.dual_tail_routing = (
            bool(getattr(opt, "pnfsurf_dual_tail_routing", True))
            and not bool(getattr(opt, "pnfsurf_disable_dual_tail", False))
        )
        self.prior_support_gate = (
            bool(getattr(opt, "pnfsurf_prior_support_gate", True))
            and not bool(getattr(opt, "pnfsurf_disable_prior_support", False))
        )
        self.tangent_prior_threshold = float(
            getattr(opt, "pnfsurf_tangent_prior_threshold", 0.70)
        )
        self.edge_aware = (
            bool(getattr(opt, "pnfsurf_edge_aware", True))
            and not bool(getattr(opt, "pnfsurf_disable_edge_aware", False))
        )
        self.depth_jump_threshold = max(
            float(getattr(opt, "pnfsurf_depth_jump_threshold", 0.35)), 0.0
        )
        self.depth_jump_fraction = min(
            max(float(getattr(opt, "pnfsurf_depth_jump_fraction", 0.50)), 0.0), 1.0
        )
        self.depth_jump_min_views = max(
            int(getattr(opt, "pnfsurf_depth_jump_min_views", 2)), 1
        )
        self.depth_abs_threshold = max(
            float(getattr(opt, "pnfsurf_depth_abs_threshold", 0.05)), 0.0
        )
        self.curvature_temperature = max(
            float(getattr(opt, "pnfsurf_curvature_temperature", 0.20)), 1.0e-4
        )
        self.curvature_floor = min(
            max(float(getattr(opt, "pnfsurf_curvature_floor", 0.12)), 0.0), 1.0
        )
        self.robust_delta = max(
            float(getattr(opt, "pnfsurf_robust_delta", 0.15)), 1.0e-5
        )
        self.pixel_edge_quantile = min(
            max(float(getattr(opt, "pnfsurf_pixel_edge_quantile", 0.90)), 0.50), 0.999
        )
        self.pixel_depth_quantile = min(
            max(float(getattr(opt, "pnfsurf_pixel_depth_quantile", 0.95)), 0.50), 0.999
        )
        self.pixel_edge_dilation = max(
            int(getattr(opt, "pnfsurf_pixel_edge_dilation", 1)), 0
        )
        self.pixel_edge_floor = min(
            max(float(getattr(opt, "pnfsurf_pixel_edge_floor", 0.02)), 0.0), 1.0
        )
        self.mv_min_alpha = min(
            max(float(getattr(opt, "pnfsurf_mv_min_alpha", 0.05)), 0.0), 1.0
        )
        self.freeze_geometry_reference = bool(
            getattr(opt, "pnfsurf_freeze_geometry_reference", False)
        )
        self.freeze_pixel_boundaries = bool(
            getattr(opt, "pnfsurf_freeze_pixel_boundaries", False)
        )
        self.tangent_curvature_deadzone = max(
            float(getattr(opt, "pnfsurf_tangent_curvature_deadzone", 0.0)), 0.0
        )
        self.mv_normalized_similarity = bool(
            getattr(opt, "pnfsurf_mv_normalized_similarity", False)
        )
        self.mv_stopgrad = bool(getattr(opt, "pnfsurf_mv_stopgrad", False))
        self.gradient_ratio = max(float(getattr(opt, "pnfsurf_gradient_ratio", 0.0)), 0.0)
        self.gradient_ratio_interval = max(
            int(getattr(opt, "pnfsurf_gradient_ratio_interval", 100)), 1
        )

        self.edge_src: Optional[torch.Tensor] = None
        self.edge_dst: Optional[torch.Tensor] = None
        self.edge_weight: Optional[torch.Tensor] = None
        self.edge_smooth_weight: Optional[torch.Tensor] = None
        self.edge_geometry_smooth_weight: Optional[torch.Tensor] = None
        self.edge_geometry_curvature: Optional[torch.Tensor] = None
        self.node_geometry_weight: Optional[torch.Tensor] = None
        self.edge_direction: Optional[torch.Tensor] = None
        self.field: Optional[torch.Tensor] = None
        self.field_confidence: Optional[torch.Tensor] = None
        self.scene_scale = 1.0
        self.node_count = 0
        self.graph_node_count = 0
        self.last_refresh_iteration: Optional[int] = None
        self.refresh_records = []
        self.gradient_scale_records = []
        self.visibility_cache: Optional[torch.Tensor] = None
        self.projected_depth_cache: Optional[torch.Tensor] = None
        self.graph_reference_xyz: Optional[torch.Tensor] = None
        self.graph_build_iteration: Optional[int] = None
        self.edge_visibility_factor: Optional[torch.Tensor] = None
        self.edge_radiance_factor: Optional[torch.Tensor] = None
        self.radiance_sh_degree = None
        self.radiance_camera_key = None
        self.radiance_refresh_count = 0
        self.radiance_last_seconds = 0.0
        self.radiance_summary = {}
        self.frozen_axes: Optional[torch.Tensor] = None
        self.pixel_boundary_cache: Dict[str, torch.Tensor] = {}
        self.last_gradient_scale = 1.0
        self.topology_rebuild_count = 0
        # train.py may query the topology decision immediately before
        # refresh() queries it again. Cache only that exact tensor state.
        self._topology_decision_key = None
        self._topology_decision_value: Optional[bool] = None
        self._visibility_camera_cache_key = None
        self._visibility_camera_cache = None

    @property
    def active(self) -> bool:
        return self.enabled

    @property
    def uses_graph(self) -> bool:
        return self.active and not self.unsigned_only and not self.disable_graph

    def training_step_active(self,iteration: int) -> bool:
        if not self.active:
            return False
        if not self.sync_loss_with_field:
            return True
        return (iteration>=self.start_iteration
                and (iteration-self.start_iteration)%self.field_update_interval==0)

    def needs_refresh(self, gaussians, iteration: int) -> bool:
        if (not self.uses_graph or iteration < self.start_iteration
                or not self.training_step_active(iteration)):
            return False
        stale = bool(getattr(gaussians, "_pnfsurf_graph_stale", False))
        shape_changed = self.field is None or self.field.shape[0] != gaussians.get_xyz.shape[0]
        if self.refresh_every_iteration:
            if self.field_update_interval==1:
                return stale or shape_changed or self.last_refresh_iteration is None or iteration >= self.start_iteration
            return (stale or shape_changed or self.last_refresh_iteration is None
                or iteration-self.last_refresh_iteration >= self.field_update_interval)
        return stale or shape_changed or iteration in self.refresh_iterations

    def projective_active_at(self, iteration: int) -> bool:
        return (self.active and self.training_step_active(iteration)
                and iteration >= self.projective_start_iteration)

    def observations_need_refresh(self, gaussians, iteration, cameras):
        # Preserve the original PNFSurf topology decision exactly when disabled.
        if self.topology_needs_rebuild(gaussians.get_xyz.detach(), iteration):
            return True
        if not self.radiance_enabled:
            return False
        key = self._radiance_camera_signature(cameras)
        return (bool(getattr(gaussians, '_pnfsurf_graph_stale', False))
                or self.edge_radiance_factor is None
                or self.radiance_sh_degree != gaussians.active_sh_degree
                or self.radiance_camera_key != key)

    @staticmethod
    def _radiance_camera_signature(cameras):
        # Metadata only: no GPU synchronization in per-iteration cache checks.
        return tuple((id(c), int(c.world_view_transform.data_ptr()),
                      int(getattr(c.world_view_transform, '_version', -1)),
                      int(c.camera_center.data_ptr()),
                      int(getattr(c.camera_center, '_version', -1))) for c in cameras)

    def topology_needs_rebuild(self, xyz: torch.Tensor, iteration: int) -> bool:
        key = (
            int(iteration),
            int(xyz.data_ptr()),
            tuple(xyz.shape),
            int(getattr(xyz, "_version", -1)),
        )
        if key == self._topology_decision_key:
            return bool(self._topology_decision_value)
        if self.edge_src is None or self.graph_reference_xyz is None:
            result = True
        elif self.graph_reference_xyz.shape != xyz.shape:
            result = True
        elif self.graph_build_iteration is None:
            result = True
        else:
            displacement = torch.linalg.vector_norm(xyz - self.graph_reference_xyz, dim=-1)
            result = bool(
                displacement.numel() > 0
                and float(displacement.max().item()) >= (
                    self.topology_position_threshold * max(float(self.scene_scale), 1e-8)
                )
            )
            if not result:
                result = iteration - self.graph_build_iteration >= self.topology_max_interval
        self._topology_decision_key = key
        self._topology_decision_value = bool(result)
        return bool(result)

    def coupling_scale(self, iteration: int) -> float:
        if not self.training_step_active(iteration) or iteration < self.coupling_start_iteration:
            return 0.0
        if self.axis_ramp_iterations <= 0:
            return 1.0
        return min(1.0, (iteration - self.coupling_start_iteration + 1) / self.axis_ramp_iterations)

    @torch.no_grad()
    def pixel_edge_weight(
        self,
        image: torch.Tensor,
        depth: torch.Tensor,
        alpha: Optional[torch.Tensor] = None,
        base_weight: Optional[torch.Tensor] = None,
        cache_key: Optional[str] = None,
        reference_depth: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Build a detached interior weight for projective pixel losses.

        RGB and relative-depth discontinuities are detected independently,
        dilated by a small support band, and combined conservatively.  A
        smooth depth slope on a curved surface is normally below the robust
        quantile threshold, while a repeated depth jump is suppressed.
        """
        if not self.edge_aware:
            if base_weight is not None:
                return base_weight.detach()
            return torch.ones_like(depth.squeeze())
        image = image.detach()
        depth = depth.detach().squeeze()
        if depth.dim() != 2:
            raise ValueError(f"Expected depth [H,W], got {tuple(depth.shape)}")
        boundary = None
        if self.freeze_pixel_boundaries and cache_key is not None:
            cached = self.pixel_boundary_cache.get(cache_key)
            if cached is not None and cached.shape == depth.shape:
                boundary = cached.to(device=depth.device, dtype=depth.dtype)
        if boundary is None:
            edge_depth = depth
            if self.freeze_pixel_boundaries and reference_depth is not None:
                candidate = reference_depth.detach().squeeze().to(device=depth.device, dtype=depth.dtype)
                if candidate.shape == depth.shape:
                    edge_depth = candidate
            gray = image.float().mean(dim=0)
            rgb_response = _gradient_magnitude(gray)
            depth_response = _gradient_magnitude(edge_depth)
            depth_response = depth_response / edge_depth.abs().clamp_min(1.0e-3)
            rgb_edge = _edge_strength(rgb_response, self.pixel_edge_quantile)
            depth_edge = _edge_strength(depth_response, self.pixel_depth_quantile, onset=0.75)
            boundary = torch.maximum(rgb_edge, depth_edge)
            dilation = self.pixel_edge_dilation
            if dilation > 0:
                boundary = F.max_pool2d(
                    boundary[None, None], 2 * dilation + 1, stride=1, padding=dilation
                ).squeeze(0).squeeze(0)
            if self.freeze_pixel_boundaries and cache_key is not None:
                self.pixel_boundary_cache[cache_key] = boundary.detach().cpu()
        weight = self.pixel_edge_floor + (1.0 - self.pixel_edge_floor) * (1.0 - boundary)
        if base_weight is not None:
            weight = weight * base_weight.detach().to(weight.dtype)
        if alpha is not None:
            alpha_map = alpha.detach().squeeze().to(weight.dtype)
            weight = weight * (alpha_map >= self.mv_min_alpha).to(weight.dtype)
        return weight.to(device=depth.device, dtype=depth.dtype).detach()

    def _build_knn_cpu(self, xyz: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
        from pnf_refresh_schedule import take_knn
        prefetched = take_knn(self, xyz)
        if prefetched is not None:
            return prefetched
        from scipy.spatial import cKDTree

        points = xyz.detach().float().cpu().numpy()
        k = min(self.graph_k + 1, points.shape[0])
        if k <= 1:
            empty_i = np.empty((points.shape[0], 0), dtype=np.int64)
            empty_d = np.empty((points.shape[0], 0), dtype=np.float32)
            return empty_i, empty_d
        # Exact KNN with a large-leaf layout reduces tree overhead for the
        # multi-million-point Mip-NeRF360 PNF refresh without changing the
        # neighbor set or any training parameter.
        tree = cKDTree(points, leafsize=64, compact_nodes=False, balanced_tree=False)
        distances, indices = tree.query(points, k=k, workers=-1)
        return indices[:, 1:].astype(np.int64), distances[:, 1:].astype(np.float32)

    @torch.no_grad()
    def projected_visibility(self, gaussians, cameras, return_depth: bool = False):
        """Return a camera-by-Gaussian frustum visibility mask.

        The rasterizer's per-pixel observation counter is view-dependent and
        expensive to recompute for every training camera at each PNF refresh.
        The default is a projective-frustum gate. When calibrated depth priors
        are available, an explicit depth agreement test additionally rejects
        Gaussians hidden behind another observed surface.
        """
        cameras = tuple(cameras)
        if getattr(self, 'study_visibility_mode', 'frustum') == 'contribution':
            from pnfsurf_evidence import contribution_visibility
            visibility, depth = contribution_visibility(gaussians, cameras,
                self.study_render_pipe, self.image_min_alpha, self.image_gpu_budget_mb,
                self.study_visibility_threshold)
            return (visibility, depth) if return_depth else visibility
        xyz = gaussians.get_xyz.detach()
        # Write into final storage immediately. Keeping detached z slices in a
        # list retains every view's Nx3 points buffer until the final stack.
        # Projection arithmetic and camera order are deliberately unchanged.
        visibility = torch.empty((len(cameras), xyz.shape[0]),
                                 device=xyz.device, dtype=torch.bool)
        depths = (torch.empty((len(cameras), xyz.shape[0]),
                              device=xyz.device, dtype=xyz.dtype)
                  if return_depth else None)
        camera_key = tuple(
            (
                id(camera),
                int(camera.world_view_transform.data_ptr()),
                int(getattr(camera.world_view_transform, "_version", -1)),
                float(camera.Fx),
                float(camera.Fy),
                float(camera.Cx),
                float(camera.Cy),
                int(camera.image_width),
                int(camera.image_height),
            )
            for camera in cameras
        )
        if camera_key != self._visibility_camera_cache_key:
            self._visibility_camera_cache_key = camera_key
            self._visibility_camera_cache = [
                (
                    camera,
                    camera.world_view_transform[:3, :3],
                    camera.world_view_transform[3, :3],
                    float(camera.Fx),
                    float(camera.Fy),
                    float(camera.Cx),
                    float(camera.Cy),
                    int(camera.image_width),
                    int(camera.image_height),
                )
                for camera in cameras
            ]
        for camera_index, (
            camera,
            rotation,
            translation,
            fx,
            fy,
            cx,
            cy,
            image_width,
            image_height,
        ) in enumerate(self._visibility_camera_cache):
            points = xyz @ rotation + translation
            z = points[:, 2]
            valid = z > 1e-3
            px = points[:, 0] * fx / z.clamp_min(1e-3) + cx
            py = points[:, 1] * fy / z.clamp_min(1e-3) + cy
            valid = valid & torch.isfinite(px) & torch.isfinite(py)
            valid = valid & (px >= 0) & (px < image_width)
            valid = valid & (py >= 0) & (py < image_height)
            if self.occlusion_aware_visibility and valid.any():
                prior_depth, prior_conf = camera.get_prior(
                    image_height, image_width
                )
                if prior_depth is not None and prior_conf is not None:
                    width = max(image_width - 1, 1)
                    height = max(image_height - 1, 1)
                    grid = torch.stack([
                        2.0 * px / float(width) - 1.0,
                        2.0 * py / float(height) - 1.0,
                    ], dim=-1).reshape(1, -1, 1, 2)
                    sampled_depth = F.grid_sample(
                        prior_depth[None, None], grid, mode="bilinear",
                        padding_mode="zeros", align_corners=True,
                    ).reshape(-1)
                    sampled_conf = F.grid_sample(
                        prior_conf[None, None], grid, mode="bilinear",
                        padding_mode="zeros", align_corners=True,
                    ).reshape(-1)
                    threshold = getattr(camera, "_pnfsurf_prior_conf_threshold", None)
                    if threshold is None:
                        threshold = torch.quantile(
                            prior_conf.detach().reshape(-1), self.visibility_prior_conf_quantile
                        )
                        camera._pnfsurf_prior_conf_threshold = threshold.detach()
                    depth_error = (z - sampled_depth).abs()
                    depth_tolerance = (
                        self.visibility_prior_abs_threshold
                        + self.visibility_prior_relative_threshold * sampled_depth.abs()
                    )
                    prior_valid = (
                        torch.isfinite(sampled_depth)
                        & (sampled_depth > 1.0e-3)
                        & (sampled_conf >= threshold)
                        & (depth_error <= depth_tolerance)
                    )
                    valid = valid & prior_valid
            visibility[camera_index].copy_(valid)
            if return_depth:
                depths[camera_index].copy_(z)
        return (visibility, depths) if return_depth else visibility

    def _undirected_visibility_graph(
        self,
        xyz: torch.Tensor,
        axes: torch.Tensor,
        opacity: torch.Tensor,
        visibility: Optional[torch.Tensor],
        projected_depth: Optional[torch.Tensor],
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Build all valid symmetrized-kNN edges without global thinning."""
        if xyz.is_cuda:
            return self._undirected_visibility_graph_gpu(
                xyz, axes, opacity, visibility, projected_depth
            )
        neighbors, _ = self._build_knn_cpu(xyz)
        n = xyz.shape[0]
        if neighbors.shape[1] == 0:
            empty = torch.empty((0,), device=xyz.device, dtype=torch.long)
            empty_f = torch.empty((0,), device=xyz.device, dtype=xyz.dtype)
            return (
                empty,
                empty,
                empty_f,
                empty_f.reshape(0, 1).expand(0, 3),
                torch.zeros(n, device=xyz.device),
                empty_f.reshape(0, 3),
            )

        src = np.repeat(np.arange(n, dtype=np.int64), neighbors.shape[1])
        dst = neighbors.reshape(-1)
        valid_nodes = np.isfinite(xyz.detach().float().cpu().numpy()).all(axis=1)
        valid_nodes &= np.isfinite(axes.detach().float().cpu().numpy()).all(axis=1)
        valid_nodes &= np.isfinite(opacity.detach().float().cpu().numpy())
        edge_valid = (dst >= 0) & (dst < n)
        if edge_valid.any():
            safe_dst = np.clip(dst, 0, max(n - 1, 0))
            edge_valid &= valid_nodes[src] & valid_nodes[safe_dst]
        src, dst = src[edge_valid], dst[edge_valid]
        if src.shape[0] == 0:
            empty = torch.empty((0,), device=xyz.device, dtype=torch.long)
            empty_f = torch.empty((0,), device=xyz.device, dtype=xyz.dtype)
            return (
                empty,
                empty,
                empty_f,
                empty_f.reshape(0, 1).expand(0, 3),
                torch.zeros(n, device=xyz.device, dtype=xyz.dtype),
                empty_f.reshape(0, 3),
            )
        lo = np.minimum(src, dst)
        hi = np.maximum(src, dst)
        edge_id = lo * np.int64(n) + hi
        _, unique = np.unique(edge_id, return_index=True)
        src, dst = lo[unique], hi[unique]

        axes_np = F.normalize(axes.detach(), dim=-1, eps=1e-8).float().cpu().numpy()
        opacity_np = opacity.detach().float().cpu().numpy()
        keep_parts = []
        # Keep the progressively less restrictive masks as well.  A clone or
        # split event can temporarily produce a batch for which the cached
        # frustum/depth observations contain no mutually compatible pairs;
        # in that case the geometric kNN graph is still a valid warm-start
        # source and should not abort training.
        visibility_keep_parts = []
        base_keep_parts = []
        shared_parts = []
        depth_soft_parts = []
        collect_fallback_masks = self.allow_graph_fallback
        vis = visibility.bool().cpu() if visibility is not None else None
        depth = projected_depth.detach().float().cpu() if projected_depth is not None else None
        visibility_count = (
            vis.sum(dim=0).to(torch.float32)
            if vis is not None
            else torch.ones((n,), dtype=torch.float32)
        )

        for start in range(0, src.shape[0], self.solver_chunk_size):
            stop = min(start + self.solver_chunk_size, src.shape[0])
            si, di = src[start:stop], dst[start:stop]
            compatibility = np.square(np.sum(axes_np[si] * axes_np[di], axis=-1))
            base_keep = (
                (opacity_np[si] >= self.graph_opacity_threshold)
                & (opacity_np[di] >= self.graph_opacity_threshold)
                & (compatibility >= self.axis_compatibility_threshold)
            )
            keep = base_keep.copy()
            if vis is not None:
                si_t = torch.from_numpy(si).long()
                di_t = torch.from_numpy(di).long()
                shared = (vis[:, si_t] & vis[:, di_t]).sum(dim=0).numpy().astype(np.float32)
                keep &= shared > 0
            else:
                shared = np.ones((stop - start,), dtype=np.float32)
            if depth is not None and vis is not None:
                same_view = vis[:, si_t] & vis[:, di_t]
                zi = depth[:, si_t]
                zj = depth[:, di_t]
                absolute_difference = (zi - zj).abs()
                relative_difference = absolute_difference / torch.minimum(
                    zi.abs(), zj.abs()
                ).clamp_min(1e-3)
                relative_difference[~same_view] = 0.0
                absolute_difference[~same_view] = 0.0
                shared_views = same_view.sum(dim=0).to(relative_difference.dtype)
                mean_relative = relative_difference.sum(dim=0) / shared_views.clamp_min(1.0)
                depth_compatibility = torch.exp(
                    -mean_relative / max(self.depth_relative_threshold, 1.0e-6)
                ).numpy().astype(np.float32)
                jump = (
                    (relative_difference >= self.depth_jump_threshold)
                    & (absolute_difference >= self.depth_abs_threshold)
                    & same_view
                )
                jump_count = jump.sum(dim=0)
                jump_fraction = jump_count.to(relative_difference.dtype) / shared_views.clamp_min(1.0)
                depth_boundary = (
                    self.edge_aware
                    & (jump_count >= self.depth_jump_min_views)
                    & (jump_fraction >= self.depth_jump_fraction)
                )
                keep &= ~depth_boundary.numpy()
            else:
                depth_compatibility = np.ones((stop - start,), dtype=np.float32)
            depth_soft_parts.append(depth_compatibility)
            keep_parts.append(keep)
            if collect_fallback_masks:
                visibility_keep_parts.append(base_keep & (shared > 0))
                base_keep_parts.append(base_keep)
            shared_parts.append(shared)

        keep_full = np.concatenate(keep_parts)
        shared_all = np.concatenate(shared_parts)
        depth_soft_all = np.concatenate(depth_soft_parts)
        # Relax only the observation gates when they eliminate every edge.
        # This is expected during topology changes: new children may not yet
        # be represented in all camera/depth caches.  Keep opacity/axis gates
        # first, then fall back to the complete symmetrized kNN graph.
        if keep_full.any():
            keep = keep_full
        elif self.allow_graph_fallback:
            visibility_keep = np.concatenate(visibility_keep_parts)
            base_keep = np.concatenate(base_keep_parts)
            if vis is not None and visibility_keep.any():
                keep = visibility_keep
                print("[PNFSurf] graph depth gate empty; using co-visible kNN edges")
            elif base_keep.any():
                keep = base_keep
                print("[PNFSurf] graph visibility gate empty; using opacity/axis kNN edges")
            else:
                keep = np.ones_like(keep_full, dtype=bool)
                print("[PNFSurf] graph opacity/axis gates empty; using all kNN edges")
        else:
            # Do not invent cross-surface edges when strict visibility/depth
            # gates reject a topology.  The caller can retain its previous
            # field or skip coupling until a later refresh succeeds.
            keep = keep_full
        shared_count = shared_all[keep]
        depth_soft_count = depth_soft_all[keep]
        src, dst = src[keep], dst[keep]
        if src.shape[0] == 0:
            empty = torch.empty((0,), device=xyz.device, dtype=torch.long)
            empty_f = torch.empty((0,), device=xyz.device, dtype=xyz.dtype)
            return (
                empty,
                empty,
                empty_f,
                empty_f.reshape(0, 1).expand(0, 3),
                visibility_count.to(device=xyz.device, dtype=xyz.dtype),
                empty_f.reshape(0, 3),
            )
        if self.max_edges > 0 and src.shape[0] > self.max_edges:
            raise RuntimeError(
                f"PNFSurf graph has {src.shape[0]} valid edges, exceeding the explicit "
                f"--pnfsurf_max_edges={self.max_edges}. Use 0 to retain all edges."
            )

        src_t = torch.from_numpy(src).to(device=xyz.device)
        dst_t = torch.from_numpy(dst).to(device=xyz.device)
        delta = xyz[dst_t] - xyz[src_t]
        distance = torch.linalg.vector_norm(delta, dim=-1).clamp_min(1e-8)
        scene_scale = distance.median().clamp_min(1e-8)
        direction = delta / distance[:, None]
        spatial = torch.exp(-0.5 * (distance / scene_scale).square())
        axis_compatibility = (axes[src_t] * axes[dst_t]).sum(dim=-1).square().clamp(0.0, 1.0)
        opacity_edge = torch.sqrt(opacity[src_t] * opacity[dst_t]).clamp(0.0, 1.0)

        shared = torch.from_numpy(shared_count).to(device=xyz.device, dtype=xyz.dtype)
        node_vis = visibility_count.to(device=xyz.device, dtype=xyz.dtype)
        vis_denom = torch.sqrt(node_vis[src_t] * node_vis[dst_t]).clamp_min(1.0)
        visibility_weight = (shared / vis_denom).clamp(0.0, 1.0)
        weight = spatial * axis_compatibility * opacity_edge * visibility_weight
        # Retain a soft depth compatibility factor for valid edges.  Edges
        # crossing a repeated multi-view depth jump were already removed.
        depth_soft = torch.from_numpy(depth_soft_count).to(device=xyz.device, dtype=xyz.dtype)
        weight = weight * depth_soft
        return src_t, dst_t, weight, direction, node_vis, delta

    @torch.no_grad()
    def _undirected_visibility_graph_gpu(
        self,
        xyz: torch.Tensor,
        axes: torch.Tensor,
        opacity: torch.Tensor,
        visibility: Optional[torch.Tensor],
        projected_depth: Optional[torch.Tensor],
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """GPU gate/compaction over exact GPU BVH or reference CPU neighbors."""
        n = int(xyz.shape[0])
        from pnf_knn_gpu import supported as gpu_knn_supported, exact_knn
        if gpu_knn_supported(xyz,self.graph_k):
            if getattr(self,'_scheduled_knn',None) is not None:
                raise RuntimeError('GPU kNN policy changed during a frozen refresh')
            self.gpu_knn_diagnostic={}
            import os
            if os.environ.get('PNFSURF_RUN_INCREMENTAL_KNN','0')=='1':
                from pnf_knn_gpu import ExactKNNCache
                if not hasattr(self,'_exact_knn_cache'):self._exact_knn_cache=ExactKNNCache()
                neighbors_np,_=self._exact_knn_cache.query(xyz,self.gpu_knn_diagnostic)
            else:
                neighbors_np,_=exact_knn(xyz,self.graph_k,diagnostics=self.gpu_knn_diagnostic)
        else:
            self.gpu_knn_diagnostic=None
            neighbors_np, _ = self._build_knn_cpu(xyz)
        neighbor_count = neighbors_np.shape[1]
        if neighbor_count == 0:
            empty = torch.empty((0,), device=xyz.device, dtype=torch.long)
            empty_f = torch.empty((0,), device=xyz.device, dtype=xyz.dtype)
            return (
                empty,
                empty,
                empty_f,
                empty_f.reshape(0, 1).expand(0, 3),
                torch.zeros(n, device=xyz.device, dtype=xyz.dtype),
                empty_f.reshape(0, 3),
            )

        from pnf_runtime_acceleration import enabled, canonical_edges
        if enabled():
            src, dst = canonical_edges(neighbors_np, xyz, axes, opacity)
        else:
            src_np = np.repeat(np.arange(n, dtype=np.int64), neighbor_count)
            dst_np = neighbors_np.reshape(-1)
            valid_nodes_np = np.isfinite(xyz.detach().float().cpu().numpy()).all(axis=1)
            valid_nodes_np &= np.isfinite(axes.detach().float().cpu().numpy()).all(axis=1)
            valid_nodes_np &= np.isfinite(opacity.detach().float().cpu().numpy())
            edge_valid = (dst_np >= 0) & (dst_np < n)
            if edge_valid.any():
                safe_dst = np.clip(dst_np, 0, max(n - 1, 0))
                edge_valid &= valid_nodes_np[src_np] & valid_nodes_np[safe_dst]
            src_np, dst_np = src_np[edge_valid], dst_np[edge_valid]
            lo_np = np.minimum(src_np, dst_np)
            hi_np = np.maximum(src_np, dst_np)
            edge_id_np = lo_np * np.int64(n) + hi_np
            _, unique_np = np.unique(edge_id_np, return_index=True)
            src = torch.from_numpy(lo_np[unique_np]).to(device=xyz.device)
            dst = torch.from_numpy(hi_np[unique_np]).to(device=xyz.device)
        if src.numel() == 0:
            empty = torch.empty((0,), device=xyz.device, dtype=torch.long)
            empty_f = torch.empty((0,), device=xyz.device, dtype=xyz.dtype)
            return (
                empty,
                empty,
                empty_f,
                empty_f.reshape(0, 1).expand(0, 3),
                torch.zeros(n, device=xyz.device, dtype=xyz.dtype),
                empty_f.reshape(0, 3),
            )
        normalized_axes = F.normalize(axes.detach(), dim=-1, eps=1.0e-8)
        vis = visibility.detach().bool() if visibility is not None else None
        depth = (
            projected_depth.detach().to(device=xyz.device, dtype=torch.float32)
            if projected_depth is not None
            else None
        )
        visibility_count = (
            vis.sum(dim=0).to(dtype=xyz.dtype)
            if vis is not None
            else torch.ones((n,), device=xyz.device, dtype=xyz.dtype)
        )
        keep_parts = []
        visibility_keep_parts = []
        base_keep_parts = []
        shared_parts = []
        depth_soft_parts = []
        collect_fallback_masks = self.allow_graph_fallback
        from pnf_runtime_acceleration import graph_chunk_size
        from pnf_graph_acceleration import supported, edge_view_evidence
        fused_evidence = supported(xyz, vis, depth)
        workspace_chunk = (self.solver_chunk_size if fused_evidence else
            graph_chunk_size(self.solver_chunk_size,vis.shape[0] if vis is not None else 0))
        for start in range(0, src.numel(), workspace_chunk):
            stop = min(start + workspace_chunk, src.numel())
            si, di = src[start:stop], dst[start:stop]
            compatibility = (
                (normalized_axes[si] * normalized_axes[di]).sum(dim=-1).square()
            )
            base_keep = (
                (opacity[si] >= self.graph_opacity_threshold)
                & (opacity[di] >= self.graph_opacity_threshold)
                & (compatibility >= self.axis_compatibility_threshold)
            )
            keep = base_keep.clone()
            if fused_evidence:
                shared, depth_compatibility, depth_rejected = edge_view_evidence(
                    si, di, vis, depth, self.depth_relative_threshold,
                    self.depth_jump_threshold, self.depth_abs_threshold,
                    self.depth_jump_min_views, self.depth_jump_fraction)
                keep &= shared > 0
                if self.edge_aware:
                    keep &= ~depth_rejected
                same_view = None
            elif vis is not None:
                same_view = vis[:, si] & vis[:, di]
                shared = same_view.sum(dim=0).to(dtype=xyz.dtype)
                keep &= shared > 0
            else:
                same_view = None
                shared = torch.ones(
                    (stop - start,), device=xyz.device, dtype=xyz.dtype
                )
            if depth is not None and same_view is not None:
                zi = depth[:, si]
                zj = depth[:, di]
                absolute_difference = (zi - zj).abs()
                relative_difference = absolute_difference / torch.minimum(
                    zi.abs(), zj.abs()
                ).clamp_min(1.0e-3)
                relative_difference.masked_fill_(~same_view, 0.0)
                absolute_difference.masked_fill_(~same_view, 0.0)
                shared_views = same_view.sum(dim=0).to(relative_difference.dtype)
                mean_relative = (
                    relative_difference.sum(dim=0) / shared_views.clamp_min(1.0)
                )
                depth_compatibility = torch.exp(
                    -mean_relative / max(self.depth_relative_threshold, 1.0e-6)
                ).to(dtype=xyz.dtype)
                jump = (
                    (relative_difference >= self.depth_jump_threshold)
                    & (absolute_difference >= self.depth_abs_threshold)
                    & same_view
                )
                jump_count = jump.sum(dim=0)
                jump_fraction = (
                    jump_count.to(relative_difference.dtype)
                    / shared_views.clamp_min(1.0)
                )
                if self.edge_aware:
                    keep &= ~(
                        (jump_count >= self.depth_jump_min_views)
                        & (jump_fraction >= self.depth_jump_fraction)
                    )
            elif not fused_evidence:
                depth_compatibility = torch.ones(
                    (stop - start,), device=xyz.device, dtype=xyz.dtype
                )
            keep_parts.append(keep)
            shared_parts.append(shared)
            depth_soft_parts.append(depth_compatibility)
            if collect_fallback_masks:
                visibility_keep_parts.append(base_keep & (shared > 0))
                base_keep_parts.append(base_keep)

        keep_full = torch.cat(keep_parts)
        shared_all = torch.cat(shared_parts)
        depth_soft_all = torch.cat(depth_soft_parts)
        if bool(keep_full.any().item()):
            keep = keep_full
        elif self.allow_graph_fallback:
            visibility_keep = torch.cat(visibility_keep_parts)
            base_keep = torch.cat(base_keep_parts)
            if vis is not None and bool(visibility_keep.any().item()):
                keep = visibility_keep
                print("[PNFSurf] graph depth gate empty; using co-visible kNN edges")
            elif bool(base_keep.any().item()):
                keep = base_keep
                print("[PNFSurf] graph visibility gate empty; using opacity/axis kNN edges")
            else:
                keep = torch.ones_like(keep_full)
                print("[PNFSurf] graph opacity/axis gates empty; using all kNN edges")
        else:
            keep = keep_full

        src, dst = src[keep], dst[keep]
        shared = shared_all[keep]
        depth_soft = depth_soft_all[keep]
        if src.numel() == 0:
            empty = torch.empty((0,), device=xyz.device, dtype=torch.long)
            empty_f = torch.empty((0,), device=xyz.device, dtype=xyz.dtype)
            return (
                empty,
                empty,
                empty_f,
                empty_f.reshape(0, 1).expand(0, 3),
                visibility_count,
                empty_f.reshape(0, 3),
            )
        if self.max_edges > 0 and src.numel() > self.max_edges:
            raise RuntimeError(
                f"PNFSurf graph has {src.numel()} valid edges, exceeding the explicit "
                f"--pnfsurf_max_edges={self.max_edges}. Use 0 to retain all edges."
            )

        delta = xyz[dst] - xyz[src]
        distance = torch.linalg.vector_norm(delta, dim=-1).clamp_min(1.0e-8)
        scene_scale = distance.median().clamp_min(1.0e-8)
        direction = delta / distance[:, None]
        spatial = torch.exp(-0.5 * (distance / scene_scale).square())
        axis_compatibility = (
            (axes[src] * axes[dst]).sum(dim=-1).square().clamp(0.0, 1.0)
        )
        opacity_edge = torch.sqrt(opacity[src] * opacity[dst]).clamp(0.0, 1.0)
        vis_denom = torch.sqrt(
            visibility_count[src] * visibility_count[dst]
        ).clamp_min(1.0)
        visibility_weight = (shared / vis_denom).clamp(0.0, 1.0)
        weight = (
            spatial
            * axis_compatibility
            * opacity_edge
            * visibility_weight
            * depth_soft
        )
        return src, dst, weight, direction, visibility_count, delta

    def _scatter_matrix(
        self,
        xyz: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        scene_scale: torch.Tensor,
        edge_delta: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n = xyz.shape[0]
        scatter = torch.zeros((n, 9), device=xyz.device, dtype=xyz.dtype)
        degree = torch.zeros((n,), device=xyz.device, dtype=xyz.dtype)
        for start in range(0, src.numel(), self.solver_chunk_size):
            stop = min(start + self.solver_chunk_size, src.numel())
            si, di = src[start:stop], dst[start:stop]
            if edge_delta is None:
                delta = xyz[di] - xyz[si]
            else:
                delta = edge_delta[start:stop]
            delta = delta / scene_scale
            outer = (delta[..., :, None] * delta[..., None, :]).reshape(-1, 9)
            ones = torch.ones((stop - start,), device=xyz.device, dtype=xyz.dtype)
            scatter.index_add_(0, si, outer)
            scatter.index_add_(0, di, outer)
            degree.index_add_(0, si, ones)
            degree.index_add_(0, di, ones)
        scatter = (scatter / degree.clamp_min(1.0)[:, None]).reshape(n, 3, 3)
        return scatter, degree

    def _edge_regularizer(
        self,
        axes: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return curvature-aware and robust IRLS weights for graph edges."""
        compatibility = (axes[src] * axes[dst]).sum(dim=-1).square().clamp(0.0, 1.0)
        if not self.edge_aware:
            ones = torch.ones_like(compatibility)
            return ones, ones
        # A smoothly rotating normal is allowed to vary; only the residual
        # component beyond the configured floor is attenuated.  The second
        # factor is a fixed IRLS weight, so the PNF subproblem remains convex.
        curvature = self.curvature_floor + (1.0 - self.curvature_floor) * torch.exp(
            -(1.0 - compatibility) / self.curvature_temperature
        )
        projector_difference = torch.sqrt((2.0 * (1.0 - compatibility)).clamp_min(0.0))
        robust = self.robust_delta / torch.sqrt(
            self.robust_delta * self.robust_delta + projector_difference.square()
        )
        return curvature.clamp(0.0, 1.0), robust.clamp(0.0, 1.0)

    def _gradient_and_energy_gpu(
        self,
        field: torch.Tensor,
        scatter: torch.Tensor,
        anchor: torch.Tensor,
        gamma: torch.Tensor,
        rho: torch.Tensor,
        collect_energy: bool,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        """Evaluate the fixed-topology edge operator in one CUDA pass.

        The reference implementation evaluates the same formulas in
        ``solver_chunk_size`` blocks.  This opt-in path materializes the edge
        intermediates once and performs one src/dst reduction.  It is kept
        separate because CUDA indexed reductions do not promise a bitwise
        identical accumulation order.
        """
        gradient = gamma[:, None, None] * scatter + rho[:, None, None] * (field - anchor)
        energies = None
        if collect_energy:
            energies = {
                "tangent": (gamma[:, None, None] * scatter * field).sum(),
                "anchor": 0.5 * (rho[:, None, None] * (field - anchor).square()).sum(),
                "hessian": field.new_zeros(()),
                "mid_gradient": field.new_zeros(()),
                "mid_value": field.new_zeros(()),
            }

        if self.disable_overlap or self.edge_src is None or self.edge_src.numel() == 0:
            return gradient, energies

        src, dst = self.edge_src, self.edge_dst
        weight, direction = self.edge_weight, self.edge_direction
        smooth_weight = self.edge_smooth_weight
        if smooth_weight is None or smooth_weight.shape != weight.shape:
            smooth_weight = torch.ones_like(weight)

        # All tensors stay on the field's CUDA device.  No host round-trip is
        # introduced in the realtime solver.
        mi, mj = field[src], field[dst]
        regularized_w = weight * smooth_weight
        difference = mi - mj

        grad_i = self.beta_s * regularized_w[:, None, None] * difference
        grad_j = -grad_i
        if collect_energy:
            energies["hessian"] = 0.5 * self.beta_s * (
                regularized_w * difference.square().sum(dim=(-1, -2))
            ).sum()

        midpoint_gradient = torch.bmm(mi + mj, direction.unsqueeze(-1)).squeeze(-1)
        sym_outer = 0.5 * (
            midpoint_gradient[:, :, None] * direction[:, None, :]
            + direction[:, :, None] * midpoint_gradient[:, None, :]
        )
        tangent_gradient = self.beta_t * regularized_w[:, None, None] * sym_outer
        grad_i = grad_i + tangent_gradient
        grad_j = grad_j + tangent_gradient
        if collect_energy:
            energies["mid_gradient"] = 0.5 * self.beta_t * (
                regularized_w * midpoint_gradient.square().sum(dim=-1)
            ).sum()

        dd = direction[:, :, None] * direction[:, None, :]
        midpoint_value = (difference * dd).sum(dim=(-1, -2))
        value_gradient = self.beta_q * (
            regularized_w * midpoint_value
        )[:, None, None] * dd
        grad_i = grad_i + value_gradient
        grad_j = grad_j - value_gradient
        if collect_energy:
            energies["mid_value"] = 0.5 * self.beta_q * (
                regularized_w * midpoint_value.square()
            ).sum()

        gradient.index_add_(0, src, grad_i)
        gradient.index_add_(0, dst, grad_j)
        return gradient, energies

    def _gradient_and_energy_triton(
        self,
        field: torch.Tensor,
        scatter: torch.Tensor,
        anchor: torch.Tensor,
        gamma: torch.Tensor,
        rho: torch.Tensor,
        collect_energy: bool,
        gamma_scatter: Optional[torch.Tensor] = None,
        gradient_buffer: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        """Run the fixed-topology edge operator through the Triton kernel."""
        if gamma_scatter is None:
            gamma_scatter = gamma[:, None, None] * scatter
        from pnf_geometry_gradient import gradient as fused_geometry_gradient
        fused_result=fused_geometry_gradient(self,field,anchor,rho,gamma_scatter,
                                             collect_energy,gradient_buffer)
        if fused_result is not None:
            self._last_geometry_gradient_backend='fused_node_csr'
            return fused_result
        self._last_geometry_gradient_backend='triton_atomic'
        # Keep the base gradient in one reusable-shaped buffer.  The arithmetic
        # and operation order are unchanged; this avoids a second large
        # intermediate tensor on every PNF step.
        gradient = torch.empty_like(field) if gradient_buffer is None else gradient_buffer
        fused = triton_base_gradient is not None and triton_base_gradient(
            field, anchor, rho, gamma_scatter, gradient
        )
        if not fused and getattr(self, 'require_accelerated', False):
            raise RuntimeError('Required fused base-gradient path unavailable; refusing silent fallback')
        if not fused:
            torch.sub(field, anchor, out=gradient)
            gradient.mul_(rho[:, None, None])
            gradient.add_(gamma_scatter)
        energies = None
        if collect_energy:
            energies = {
                "tangent": (gamma_scatter * field).sum(),
                "anchor": 0.5 * (rho[:, None, None] * (field - anchor).square()).sum(),
                "hessian": field.new_zeros(()),
                "mid_gradient": field.new_zeros(()),
                "mid_value": field.new_zeros(()),
            }

        if self.disable_overlap or self.edge_src is None or self.edge_src.numel() == 0:
            return gradient, energies
        if triton_edge_gradient is None:
            if getattr(self, 'require_accelerated', False):
                raise RuntimeError('Required Triton edge-gradient path missing; refusing silent fallback')
            return self._gradient_and_energy_gpu(
                field, scatter, anchor, gamma, rho, collect_energy
            )

        edge_gradient_function=triton_edge_gradient
        from pnf_geometry_fusion import enabled as geometry_fused
        if geometry_fused('gradient') and os.environ.get('PNFSURF_RUN_FUSED_GRADIENT_BACKEND','segmented')=='segmented':
            from pnf_geometry_atomic import edge_gradient as edge_gradient_function
            self._last_geometry_gradient_backend='cuda_segmented_atomic'
        edge_energies = edge_gradient_function(
            field,
            self.edge_src,
            self.edge_dst,
            self.edge_weight,
            self.edge_smooth_weight,
            self.edge_direction,
            gradient,
            self.beta_s,
            self.beta_t,
            self.beta_q,
            collect_energy,
        )
        if edge_energies is None:
            if getattr(self, 'require_accelerated', False):
                raise RuntimeError('Required Triton edge-gradient path unsupported; refusing silent fallback')
            return self._gradient_and_energy_gpu(
                field, scatter, anchor, gamma, rho, collect_energy
            )
        if energies is not None and len(edge_energies) == 3:
            energies["hessian"], energies["mid_gradient"], energies["mid_value"] = (
                edge_energies
            )
        return gradient, energies

    def _gradient_and_energy(
        self,
        field: torch.Tensor,
        scatter: torch.Tensor,
        anchor: torch.Tensor,
        gamma: torch.Tensor,
        rho: torch.Tensor,
        collect_energy: bool,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        gradient = gamma[:, None, None] * scatter + rho[:, None, None] * (field - anchor)
        energies = None
        if collect_energy:
            energies = {
                "tangent": (gamma[:, None, None] * scatter * field).sum(),
                "anchor": 0.5 * (rho[:, None, None] * (field - anchor).square()).sum(),
                "hessian": field.new_zeros(()),
                "mid_gradient": field.new_zeros(()),
                "mid_value": field.new_zeros(()),
            }

        if self.disable_overlap or self.edge_src is None or self.edge_src.numel() == 0:
            return gradient, energies

        src, dst = self.edge_src, self.edge_dst
        weight, direction = self.edge_weight, self.edge_direction
        smooth_weight = self.edge_smooth_weight
        if smooth_weight is None or smooth_weight.shape != weight.shape:
            smooth_weight = torch.ones_like(weight)
        for start in range(0, src.numel(), self.solver_chunk_size):
            stop = min(start + self.solver_chunk_size, src.numel())
            si, di = src[start:stop], dst[start:stop]
            w = weight[start:stop]
            d = direction[start:stop]
            mi, mj = field[si], field[di]

            difference = mi - mj
            regularized_w = w * smooth_weight[start:stop]
            grad_i = self.beta_s * regularized_w[:, None, None] * difference
            grad_j = -grad_i
            if collect_energy:
                energies["hessian"] = energies["hessian"] + 0.5 * self.beta_s * (
                    regularized_w * difference.square().sum(dim=(-1, -2))
                ).sum()

            midpoint_gradient = torch.bmm(mi + mj, d.unsqueeze(-1)).squeeze(-1)
            sym_outer = 0.5 * (
                midpoint_gradient[:, :, None] * d[:, None, :]
                + d[:, :, None] * midpoint_gradient[:, None, :]
            )
            tangent_gradient = self.beta_t * regularized_w[:, None, None] * sym_outer
            grad_i = grad_i + tangent_gradient
            grad_j = grad_j + tangent_gradient
            if collect_energy:
                energies["mid_gradient"] = energies["mid_gradient"] + 0.5 * self.beta_t * (
                    regularized_w * midpoint_gradient.square().sum(dim=-1)
                ).sum()

            dd = d[:, :, None] * d[:, None, :]
            midpoint_value = (difference * dd).sum(dim=(-1, -2))
            value_gradient = self.beta_q * (regularized_w * midpoint_value)[:, None, None] * dd
            grad_i = grad_i + value_gradient
            grad_j = grad_j - value_gradient
            if collect_energy:
                energies["mid_value"] = energies["mid_value"] + 0.5 * self.beta_q * (
                    regularized_w * midpoint_value.square()
                ).sum()

            gradient.index_add_(0, si, grad_i)
            gradient.index_add_(0, di, grad_j)

        return gradient, energies

    def _solve_pnf(
        self, scatter, anchor, gamma, rho, initial_field=None, max_steps=None,
        prediction_previous=None, image_objective=None,
    ):
        if self.lambda_img > 0 and self.image_mode == 'certified_mm':
            from pnf_image_certified import solve_certified
            return solve_certified(self,scatter,anchor,gamma,rho,initial_field,max_steps,
                prediction_previous,image_objective)
        return self._solve_pnf_fista(scatter,anchor,gamma,rho,initial_field,max_steps,
            prediction_previous,image_objective)

    def _solve_pnf_fista(
        self,
        scatter: torch.Tensor,
        anchor: torch.Tensor,
        gamma: torch.Tensor,
        rho: torch.Tensor,
        initial_field: Optional[torch.Tensor] = None,
        max_steps: Optional[int] = None,
        prediction_previous: Optional[torch.Tensor] = None,
        image_objective=None,
    ) -> Tuple[torch.Tensor, Dict[str, object]]:
        n = anchor.shape[0]
        degree = torch.zeros((n,), device=anchor.device, dtype=anchor.dtype)
        if self.edge_src is not None and self.edge_src.numel() > 0 and not self.disable_overlap:
            edge_weight = self.edge_weight
            if self.edge_smooth_weight is not None and self.edge_smooth_weight.shape == edge_weight.shape:
                edge_weight = edge_weight * self.edge_smooth_weight
            degree.index_add_(0, self.edge_src, edge_weight)
            degree.index_add_(0, self.edge_dst, edge_weight)
        lipschitz = rho.max() + 2.0 * degree.max() * (self.beta_s + self.beta_t + self.beta_q)
        geometric_lipschitz = lipschitz
        image_enabled = self.lambda_img > 0
        if image_enabled:
            if image_objective is None or image_objective.n != n:
                raise ValueError('Positive lambda_img requires a current frozen rendering operator')
            if not bool((torch.isfinite(rho) & (rho > 0)).all()) or not all(
                math.isfinite(beta) and beta>=0 for beta in (self.beta_s,self.beta_t,self.beta_q)):
                raise ValueError('The convex objective requires positive rho and nonnegative beta')
            if self.edge_src is not None and self.edge_src.numel() and not self.disable_overlap:
                if not bool((torch.isfinite(edge_weight)&(edge_weight>=0)).all()):
                    raise ValueError('Invalid convex edge weights')
                if not bool(torch.isfinite(self.edge_direction).all()) or float(self.edge_direction.norm(dim=-1).max())>1.000001:
                    raise ValueError('Paper Lipschitz bound requires normalized edge directions')
            lipschitz = lipschitz + self.lambda_img * image_objective.lipschitz
        step_size = 0.95 / lipschitz.clamp_min(1e-6)

        if (
            initial_field is not None
            and initial_field.shape == anchor.shape
            and bool(torch.isfinite(initial_field).all().item())
        ):
            field = initial_field.detach().clone()
        else:
            field = anchor.clone()
        if image_enabled:
            # Compatible historical fields may contain a tiny identity jitter.
            # The new objective starts in C^N, not merely near it.
            field = _project_psd_trace_one(field, self.solver_chunk_size,
                self.spectral_backend, self.spectral_diagnostics)
        exact_image_objective = None
        if image_enabled and self.image_mode == 'diagonal_mm':
            from pnf_image_majorizer import DiagonalImageMajorizer
            exact_image_objective = image_objective
            image_objective = DiagonalImageMajorizer(exact_image_objective, field)
            self.image_majorizer_updates += 1
        diagonal_image = bool(getattr(image_objective, 'is_diagonal_majorizer', False))
        exact_node_metric = bool(getattr(self, 'image_exact_local_preconditioned', False))
        local_preconditioned = (image_enabled and (
            (self.image_local_preconditioned and diagonal_image)
            or (exact_node_metric and not diagonal_image)))
        update_step_size = step_size
        if local_preconditioned:
            # For each quadratic edge, (a +/- b)^2 <= 2(a^2+b^2).
            # Thus diag(rho+2*degree*sum(beta)+lambda*mass) majorizes
            # the geometric Hessian. For the exact image operator, Jensen's
            # inequality for normalized nonnegative b gives
            # B^T W B <= diag(B^T W 1), too: no diagonal objective replacement.
            # The metric is fixed within this field solve. A positive scalar
            # per node leaves its Frobenius PSD/trace projection unchanged.
            node_bound = rho + 2*degree*(self.beta_s+self.beta_t+self.beta_q)
            node_bound = node_bound + self.lambda_img*image_objective.column_mass
            if exact_node_metric and not diagonal_image:
                if not bool((torch.isfinite(node_bound) & (node_bound > 0)).all()):
                    raise ValueError('Invalid exact-image node metric')
            update_step_size = (.95/node_bound.clamp_min(1e-6))[:,None,None]
        extrapolated = field.clone()
        momentum_t = 1.0
        converged = False
        history = []
        residual = math.inf
        step_limit = self.solver_max_steps if max_steps is None else max(int(max_steps), 1)
        use_triton_operator = anchor.is_cuda and TRITON_AVAILABLE
        if getattr(self, 'require_accelerated', False) and (
            not use_triton_operator or anchor.dtype != torch.float32
            or reconstruct_psd is None or triton_edge_gradient is None
        ):
            raise RuntimeError('Required full PNF acceleration unavailable for this solve')
        if use_triton_operator:
            # Constant within this solve; retain the original operation order.
            gamma_scatter = gamma[:, None, None] * scatter
            gradient_buffer = torch.empty_like(anchor)
            gradient_operator = lambda f, s, a, g, r, c: self._gradient_and_energy_triton(
                f, s, a, g, r, c, gamma_scatter=gamma_scatter,
                gradient_buffer=gradient_buffer
            )
            edge_operator = "triton_atomic"
        elif anchor.is_cuda:
            gradient_operator = self._gradient_and_energy_gpu
            edge_operator = "gpu_vectorized"
        else:
            gradient_operator = self._gradient_and_energy
            edge_operator = "chunked_reference"
        image_operator_calls=dict(gradient=0,energy_only=0)
        if image_enabled:
            geometric_operator = gradient_operator
            def gradient_operator(f, s, a, g, r, collect):
                gradient, energies = geometric_operator(f, s, a, g, r, collect)
                if getattr(image_objective, 'is_diagonal_majorizer', False):
                    image_energy = image_objective.add_gradient(f, gradient, self.lambda_img, collect)
                else:
                    image_operator_calls['gradient']+=1
                    image_gradient, image_energy = image_objective.gradient_energy(f, collect)
                    gradient.add_(image_gradient, alpha=self.lambda_img)
                if collect:
                    energies['image'] = self.lambda_img * image_energy
                return gradient, energies
        psd_projection = lambda matrix, chunk: _project_psd_trace_one(
            matrix, chunk, self.spectral_backend, self.spectral_diagnostics)
        psd_operator = (
            "eigh_fused_reconstruction"
            if reconstruct_psd is not None and anchor.is_cuda and anchor.dtype == torch.float32
            else "eigh"
        )
        if self.spectral_backend=='jacobi':
            psd_operator='checked_jacobi_reference_fallback'
        launch_operator = "eager"
        verified_final = None
        prediction_record = dict(attempted=False,accepted=False)
        if self.predict_warm_start and prediction_previous is not None:
            from pnfsurf_optim import safe_prediction
            def objective(candidate):
                if image_enabled and self.image_mapping_stop:
                    # Prediction needs energy, not the expensive image adjoint.
                    _,energy=geometric_operator(candidate,scatter,anchor,gamma,rho,True)
                    if not diagonal_image:image_operator_calls['energy_only']+=1
                    energy['image']=self.lambda_img*image_objective.energy(candidate)
                else:
                    _,energy=gradient_operator(candidate,scatter,anchor,gamma,rho,True)
                return sum(energy.values())
            field,prediction_record=safe_prediction(field,prediction_previous,self.prediction_beta,
                lambda candidate: psd_projection(candidate,self.solver_chunk_size),objective)
            extrapolated=field.clone()
        for solver_step in range(1, step_limit + 1):
            collect = solver_step == 1 or solver_step % 10 == 0
            gradient, energies = gradient_operator(
                extrapolated, scatter, anchor, gamma, rho, collect
            )
            next_field = psd_projection(
                extrapolated - update_step_size * gradient, self.solver_chunk_size
            )
            delta = torch.linalg.vector_norm(next_field - field) / math.sqrt(max(9 * n, 1))
            residual = float((delta / step_size).item())
            if image_enabled and self.image_mapping_stop:
                # G_eta(Y) is available from the existing gradient/projection.
                # For this convex L-smooth quadratic, I-eta*grad is nonexpansive
                # (eta <= 1/L), hence ||G_eta(P_next)|| <= ||G_eta(Y)||.
                # Still verify the true feasible mapping before accepting exit.
                if local_preconditioned:
                    # This is only a variable-metric PRECHECK. A fresh scalar
                    # original-mapping evaluation below still decides exit.
                    residual = float((torch.linalg.vector_norm((next_field-extrapolated)/update_step_size)
                        / math.sqrt(max(9*n,1))).item())
                else:
                    residual = float((torch.linalg.vector_norm(next_field-extrapolated)
                        / (math.sqrt(max(9*n,1))*step_size)).item())

            next_t = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * momentum_t * momentum_t))
            momentum = (momentum_t - 1.0) / next_t
            extrapolated = next_field + momentum * (next_field - field)
            field = next_field
            momentum_t = next_t

            if collect and energies is not None:
                # Diagnostics never control the solve. Transfer together later;
                # the per-step residual/termination check above is unchanged.
                history.append((solver_step, energies, delta, residual))
            if residual <= self.solver_tolerance:
                if image_enabled:
                    # Consecutive FISTA iterates are not the gradient mapping.
                    # Verify stationarity at the feasible field before exit.
                    check_gradient, check_energy = gradient_operator(field,scatter,anchor,gamma,rho,
                        self.image_mapping_stop)
                    mapped = psd_projection(field-step_size*check_gradient,self.solver_chunk_size)
                    residual = float((torch.linalg.vector_norm(field-mapped)
                        / (math.sqrt(max(9*n,1))*step_size)).item())
                    if self.image_mapping_stop and residual <= self.solver_tolerance:
                        verified_final=(check_gradient,check_energy)
                if residual <= self.solver_tolerance:
                    converged = True
                    break

        materialized_history = []
        for step, energies, delta_tensor, step_residual in history:
            names = list(energies)
            scalars = torch.stack([energies[name] for name in names] + [delta_tensor]).tolist()
            entry = dict(zip(names, scalars[:-1]))
            entry.update(step=step, objective=float(sum(scalars[:-1])),
                         delta=scalars[-1], projected_gradient_residual=step_residual)
            materialized_history.append(entry)
        history = materialized_history
        if verified_final is None:
            final_gradient, final_energies = gradient_operator(field, scatter, anchor, gamma, rho, True)
        else:
            final_gradient, final_energies = verified_final
        if image_enabled:
            mapped = psd_projection(field-step_size*final_gradient,self.solver_chunk_size)
            residual = float((torch.linalg.vector_norm(field-mapped)
                / (math.sqrt(max(9*n,1))*step_size)).item())
            converged = residual <= self.solver_tolerance
        final_values = {name: float(value.item()) for name, value in final_energies.items()}
        final_values["objective"] = float(sum(final_values.values()))
        record = {
            "solver": "projected_fista",
            "edge_operator": getattr(self,'_last_geometry_gradient_backend',edge_operator)
                             if use_triton_operator else edge_operator,
            "launch_operator": launch_operator,
            "base_operator": "triton_fused" if use_triton_operator else "torch",
            "energy_workspace": "allocated_only_when_collected" if use_triton_operator else "reference",
            "psd_operator": psd_operator,
            "spectral_backend": self.spectral_backend,
            "prediction": prediction_record,
            "image_operator_calls": image_operator_calls,
            "steps": solver_step,
            "converged": converged,
            "tolerance": self.solver_tolerance,
            "projected_gradient_residual": residual,
            "step_size": float(step_size.item()),
            "lipschitz_bound": float(lipschitz.item()),
            "energy": final_values,
            "history": history,
            "local_image_preconditioned": local_preconditioned,
            "preconditioner": "node_scalar_hessian_majorizer" if local_preconditioned else None,
        }
        if image_enabled:
            record.update(objective_version=image_objective.metadata['version'],
                image_objective=image_objective.metadata, lambda_img=self.lambda_img,
                geometric_lipschitz_bound=float(geometric_lipschitz),
                image_lipschitz_bound=float(self.lambda_img*image_objective.lipschitz),
                strong_convexity_modulus=float(rho.min()),
                residual_definition='RMS feasible projected-gradient mapping',
                stopping_precheck=('variable_metric_precheck_original_mapping_verified' if local_preconditioned
                    else 'extrapolated_prox_gradient' if self.image_mapping_stop
                    else 'consecutive_iterate_difference'),
                momentum_restarted=True)
            if local_preconditioned and not diagonal_image:
                record.update(exact_image_node_preconditioned=True,
                    preconditioner_objective='unchanged_coupled_exact_image',
                    preconditioner_projection='node_scalar_frobenius_psd_trace_one',
                    stopping_objective='unchanged_original_scalar_gradient_mapping')
        if exact_image_objective is not None:
            from pnf_image_majorizer import verify_majorizer_step
            _, reference_energies = geometric_operator(image_objective.reference,scatter,anchor,gamma,rho,True)
            exact_before = sum(reference_energies.values()) + self.lambda_img * image_objective.e0
            audited = (self.image_majorizer_updates - 1) % self.image_exact_audit_every == 0
            exact_residual = None
            if audited:
                exact_gradient, exact_image_energy = exact_image_objective.gradient_energy(field, True)
                geom_gradient, _ = geometric_operator(field,scatter,anchor,gamma,rho,False)
                geom_gradient.add_(exact_gradient, alpha=self.lambda_img)
                mapped = psd_projection(field-step_size*geom_gradient,self.solver_chunk_size)
                exact_residual = float(torch.linalg.vector_norm(field-mapped)
                    / (math.sqrt(max(9*n,1))*step_size))
            else:
                exact_image_energy = exact_image_objective.energy(field)
            geom_final = sum(v for k,v in final_energies.items() if k!='image')
            exact_after = geom_final + self.lambda_img * exact_image_energy
            surrogate_after = sum(final_energies.values())
            guard = verify_majorizer_step(exact_before, exact_after, surrogate_after)
            record.update(residual_objective='diagonal_surrogate_not_exact_coupled_objective',
                exact_projected_gradient_residual=exact_residual, exact_residual_audited=audited,
                exact_objective_converged=(exact_residual <= self.solver_tolerance) if audited else None,
                image_mm_guard=guard, exact_image_energy=float(exact_image_energy))
        return field.detach(), record

    @torch.no_grad()
    def refresh(
        self,
        gaussians,
        iteration: int,
        visibility: Optional[torch.Tensor],
        projected_depth: Optional[torch.Tensor],
        cameras=None,
        render_pipe=None,
    ) -> Dict[str, object]:
        if not self.uses_graph:
            return {"enabled": self.active, "graph": False}
        if iteration < self.start_iteration:
            raise RuntimeError("PNF refresh requested before --pnfsurf_start_iter")

        started = time.perf_counter()
        xyz = gaussians.get_xyz.detach()
        axes = F.normalize(gaussians.get_smallest_axis().detach(), dim=-1, eps=1e-8)
        if self.freeze_geometry_reference:
            if self.frozen_axes is None or self.frozen_axes.shape != axes.shape:
                # Densification ends before the standard 15k PNF start, so
                # this snapshot is a stable pre-coupling curvature reference.
                self.frozen_axes = axes.detach().clone()
        opacity = gaussians.get_opacity.detach().squeeze(-1).clamp(0.0, 1.0)
        n = xyz.shape[0]
        if self.radiance_enabled and cameras is None:
            raise ValueError('PNFSurf field update requires ordered training cameras')
        if visibility is not None:
            self.visibility_cache = visibility.detach()
        if projected_depth is not None:
            self.projected_depth_cache = projected_depth.detach()
        if visibility is None:
            visibility = self.visibility_cache
        if projected_depth is None:
            projected_depth = self.projected_depth_cache
        rebuild_topology = (
            not self.refresh_every_iteration
            or self.topology_needs_rebuild(xyz, iteration)
            or self.edge_visibility_factor is None
            or self.edge_src is None
            or self.edge_src.numel() == 0
            or (self.radiance_enabled and self.observations_need_refresh(gaussians, iteration, cameras))
        )
        if rebuild_topology:
            (
                src,
                dst,
                preliminary_weight,
                direction,
                visibility_count,
                edge_delta,
            ) = self._undirected_visibility_graph(
                xyz, axes, opacity, visibility, projected_depth
            )
        else:
            src, dst = self.edge_src, self.edge_dst
            edge_delta = xyz[dst] - xyz[src]
            edge_distance = torch.linalg.vector_norm(edge_delta, dim=-1).clamp_min(1e-8)
            direction = edge_delta / edge_distance[:, None]
            scene_scale = edge_distance.median().clamp_min(1e-8)
            spatial = torch.exp(-0.5 * (edge_distance / scene_scale).square())
            axis_compatibility = (axes[src] * axes[dst]).sum(dim=-1).square().clamp(0.0, 1.0)
            opacity_edge = torch.sqrt(opacity[src] * opacity[dst]).clamp(0.0, 1.0)
            preliminary_weight = self.edge_visibility_factor * spatial * axis_compatibility * opacity_edge
            visibility_count = (
                visibility.sum(dim=0).to(xyz.dtype)
                if visibility is not None
                else torch.ones((n,), device=xyz.device, dtype=xyz.dtype)
            )
        if src.numel() == 0:
            self.edge_radiance_factor = None
            self.edge_src = self.edge_dst = torch.empty((0,), device=xyz.device, dtype=torch.long)
            self.edge_weight = torch.empty((0,), device=xyz.device, dtype=xyz.dtype)
            self.edge_smooth_weight = torch.empty((0,), device=xyz.device, dtype=xyz.dtype)
            self.edge_geometry_smooth_weight = torch.empty((0,), device=xyz.device, dtype=xyz.dtype)
            self.edge_geometry_curvature = torch.empty((0,), device=xyz.device, dtype=xyz.dtype)
            self.node_geometry_weight = torch.zeros((n,), device=xyz.device, dtype=xyz.dtype)
            self.edge_direction = torch.empty((0, 3), device=xyz.device, dtype=xyz.dtype)
            self.graph_node_count = n
            self.graph_reference_xyz = xyz.detach().clone()
            self.graph_build_iteration = int(iteration)
            self.last_refresh_iteration = int(iteration)
            self.topology_rebuild_count += int(rebuild_topology)
            elapsed = time.perf_counter() - started
            record = {
                "iteration": int(iteration),
                "nodes": int(n),
                "edges": 0,
                "graph_empty": True,
                "topology_rebuilt": bool(rebuild_topology),
                "topology_operator": "gpu_gated_cpu_exact_knn",
                "topology_rebuild_count": int(self.topology_rebuild_count),
                "seconds": float(elapsed),
                "mean_visibility_count": float(visibility_count.mean().item()),
            }
            self.refresh_records.append(record)
            print("[PNFSurf] strict graph has no valid edges; coupling skipped: " + json.dumps(record, sort_keys=True))
            if self.require_convergence or self.lambda_img>0:
                raise RuntimeError(
                    f"PNFSurf iteration {iteration} has an empty strict graph; "
                    "the required converged PNF solve cannot be performed"
                )
            self._topology_decision_key = None
            self._topology_decision_value = None
            return record

        if edge_delta is None:
            edge_delta = xyz[dst] - xyz[src]
            edge_distance = torch.linalg.vector_norm(edge_delta, dim=-1)
            scene_scale = edge_distance.median().clamp_min(1e-8)
        else:
            edge_distance = torch.linalg.vector_norm(edge_delta, dim=-1)
            scene_scale = edge_distance.median().clamp_min(1e-8)
        # Fixed robust statistics on the unchanged full graph; no inner IRLS.
        statistics_radiance = None
        statistic_weight = None
        from pnf_geometry_fusion import enabled as geometry_fused, supported as fusion_supported
        fuse_statistics=(geometry_fused('stats') and self.stats_backend=='joint'
                         and fusion_supported(xyz,axes,preliminary_weight,contiguous=False))
        if self.robust_covariance:
            if self.radiance_enabled:
                statistics_radiance = self._update_radiance_statistics(
                    gaussians,cameras,visibility,src,dst,rebuild_topology)
            if not fuse_statistics:
                from pnfsurf_optim import robust_stat_weights
                statistic_weight = robust_stat_weights(preliminary_weight,statistics_radiance,
                    xyz,src,dst,scene_scale,getattr(gaussians,'_pnfsurf_field',None),
                    self.residual_strength,self.solver_chunk_size)
        moments = None
        fused_axis_dispersion = None
        if self.stats_backend == 'legacy':
            scatter, degree = self._scatter_matrix(
                xyz, src, dst, scene_scale, edge_delta=edge_delta)
        elif self.stats_backend == 'joint':
            if fuse_statistics:
                from pnf_geometry_fusion import statistics
                (scatter,degree,mean,second,effective),fused_axis_dispersion=statistics(
                    xyz,src,dst,scene_scale,preliminary_weight,statistics_radiance,
                    getattr(gaussians,'_pnfsurf_field',None),self.residual_strength,
                    weighted=self.robust_covariance,axes=axes,owner=self)
            else:
                from pnfsurf_optim import joint_moments
                scatter,degree,mean,second,effective=joint_moments(
                    xyz,src,dst,scene_scale,self.solver_chunk_size,statistic_weight)
            moments=(mean,second,effective)
        else:
            from pnfsurf_stats_ops import build_adjacency,csr_joint_moments
            key=(src.data_ptr(),dst.data_ptr(),src.numel(),n)
            if rebuild_topology or key!=self._stats_edge_key:
                self._stats_adjacency=build_adjacency(src,dst,n)
            self._stats_edge_key=key
            scatter,degree,mean,second,effective=csr_joint_moments(
                xyz,self._stats_adjacency,scene_scale,statistic_weight)
            moments=(mean,second,effective)
        pca_support = None
        if self.pca_mode != 'none' and self.pca_strength > 0:
            from pnfsurf_pca import pnf_statistics
            centered, pca_support, self.pca_summary = pnf_statistics(
                xyz, src, dst, scene_scale, scatter, degree,
                self.solver_chunk_size, self.pca_isotropy, self.pca_backend,
                moments,self.spectral_backend,self.spectral_diagnostics,
                need_covariance=self.pca_centered or self.stats_backend=='legacy')
            if self.pca_centered:
                # Only fixed linear geometry and anchor statistics change.
                # Positive rho and the PSD unit-trace feasible set stay intact.
                blend = self.pca_strength * pca_support
                scatter = (1 - blend[:, None, None]) * scatter + blend[:, None, None] * centered
        pca_tensor, pca_confidence = _soft_pca(scatter, self.soft_pca_temperature,
            self.spectral_backend,self.spectral_diagnostics)
        current_projector = _projective_tensor(axes)

        # A high PCA eigengap is not sufficient evidence that a node belongs
        # to a valid surface: isolated nodes and mixed-curvature neighborhoods
        # can also have a numerically stable tensor.  Build an independent
        # support confidence from graph degree and sign-invariant axis
        # dispersion, then use it to gate both the PNF solve and coupling.
        if fused_axis_dispersion is not None:
            axis_dispersion=fused_axis_dispersion
        else:
            dispersion_sum = torch.zeros((n,), device=xyz.device, dtype=xyz.dtype)
            dispersion_mass = torch.zeros((n,), device=xyz.device, dtype=xyz.dtype)
            for start in range(0, src.numel(), self.solver_chunk_size):
                stop = min(start + self.solver_chunk_size, src.numel())
                si, di = src[start:stop], dst[start:stop]
                edge_w = preliminary_weight[start:stop].clamp_min(0.0)
                compatibility = (axes[si] * axes[di]).sum(dim=-1).square().clamp(0.0, 1.0)
                dispersion = (1.0 - compatibility) * edge_w
                dispersion_sum.index_add_(0, si, dispersion)
                dispersion_sum.index_add_(0, di, dispersion)
                dispersion_mass.index_add_(0, si, edge_w)
                dispersion_mass.index_add_(0, di, edge_w)
            axis_dispersion = dispersion_sum / dispersion_mass.clamp_min(1e-6)
        degree_gate = (degree / self.degree_saturation).clamp(0.0, 1.0)
        if self.min_degree > 0:
            degree_gate = degree_gate * (degree >= self.min_degree).to(xyz.dtype)
        dispersion_confidence = torch.exp(-axis_dispersion / self.dispersion_temperature)
        graph_confidence = (degree_gate * dispersion_confidence).clamp(0.0, 1.0)
        if self.pca_confidence_enabled and pca_support is not None:
            normal_support=pca_support
            if self.split_confidence:
                from pnfsurf_optim import split_normal_support
                normal_support=split_normal_support(pca_support,getattr(gaussians,'_pnfsurf_field',None),degree)
            graph_confidence = graph_confidence * (1 - self.pca_strength + self.pca_strength * normal_support)

        if visibility is not None:
            view_count = max(int(visibility.shape[0]), 1)
            visibility_confidence = (visibility_count / min(view_count, 8)).clamp(0.0, 1.0)
        else:
            visibility_confidence = torch.ones_like(opacity)
        eta = (0.10 + 0.80 * opacity * visibility_confidence).clamp(0.10, 0.90)
        anchor = eta[:, None, None] * current_projector + (1.0 - eta[:, None, None]) * pca_tensor
        anchor = _project_psd_trace_one(anchor, self.solver_chunk_size,
            self.spectral_backend,self.spectral_diagnostics)

        node_reliability = (
            opacity * visibility_confidence * (0.25 + 0.75 * pca_confidence)
            * graph_confidence
        ).clamp(0.0, 1.0)
        weight = preliminary_weight * torch.sqrt(
            node_reliability[src].clamp_min(0.05) * node_reliability[dst].clamp_min(0.05)
        )
        if self.radiance_enabled:
            if statistics_radiance is not None:
                radiance_factor=statistics_radiance
            elif rebuild_topology:
                from pnfsurf_graph import radiance_affinity
                started_radiance = time.perf_counter()
                radiance_factor = radiance_affinity(
                    xyz, gaussians.get_features, gaussians.active_sh_degree,
                    cameras, visibility, src, dst, self.radiance_sigma,
                    self.solver_chunk_size, mode=self.radiance_mode)
                self.radiance_summary = dict(
                    mean=float(radiance_factor.mean().item()),
                    below_01=float((radiance_factor < 0.1).float().mean().item()),
                    minimum=float(radiance_factor.min().item()),
                    maximum=float(radiance_factor.max().item()))
                self.radiance_last_seconds = time.perf_counter() - started_radiance
                self.radiance_sh_degree = gaussians.active_sh_degree
                self.radiance_camera_key = self._radiance_camera_signature(cameras)
                self.radiance_refresh_count += 1
            else:
                radiance_factor = self.edge_radiance_factor
                if radiance_factor.shape != weight.shape:
                    raise RuntimeError('Stale PNFSurf edge-radiance cache')
            # Do not fold appearance into preliminary_weight: that quantity
            # is used below to recover the independent visibility/depth cache.
            weight = weight * radiance_factor
        positive = weight > 1e-8
        all_retained=bool(positive.all()) if self.stats_backend=='csr' else False
        if self.radiance_enabled:
            if not bool(positive.any()):
                raise RuntimeError('PNFSurf radiance graph lost all supported edges')
            self.edge_radiance_factor = radiance_factor[positive].detach()
        edge_delta = edge_delta[positive]
        preliminary_valid = preliminary_weight[positive]
        retained_edge_distance = edge_distance[positive]
        src, dst = src[positive], dst[positive]
        weight, direction = weight[positive], direction[positive]
        curvature_weight, robust_weight = self._edge_regularizer(axes, src, dst)
        edge_smooth_weight = (curvature_weight * robust_weight).detach()
        geometry_axes = self.frozen_axes if self.frozen_axes is not None else axes
        geometry_curvature_weight, geometry_robust_weight = self._edge_regularizer(
            geometry_axes, src, dst
        )
        edge_geometry_smooth_weight = (
            geometry_curvature_weight * geometry_robust_weight
        ).detach()
        edge_geometry_curvature = (
            1.0 - (geometry_axes[src] * geometry_axes[dst]).sum(dim=-1).square()
        ).clamp(0.0, 1.0).detach()
        if self.split_confidence and pca_support is not None:
            from pnfsurf_optim import boundary_smooth_support
            smoothing=boundary_smooth_support(pca_support,axes,src,dst,self.pca_strength)
            edge_smooth_weight=edge_smooth_weight*smoothing
            edge_geometry_smooth_weight=edge_geometry_smooth_weight*smoothing
        base_node_mass = torch.zeros((n,), device=xyz.device, dtype=xyz.dtype)
        geometry_node_mass = torch.zeros_like(base_node_mass)
        for start in range(0, src.numel(), self.solver_chunk_size):
            stop = min(start + self.solver_chunk_size, src.numel())
            si, di = src[start:stop], dst[start:stop]
            base = weight[start:stop]
            geometry = base * edge_geometry_smooth_weight[start:stop]
            base_node_mass.index_add_(0, si, base)
            base_node_mass.index_add_(0, di, base)
            geometry_node_mass.index_add_(0, si, geometry)
            geometry_node_mass.index_add_(0, di, geometry)
        node_geometry_weight = (
            geometry_node_mass / base_node_mass.clamp_min(1.0e-6)
        ).clamp(0.0, 1.0).detach()

        if rebuild_topology:
            # Preserve the visibility/depth gate from the last full topology
            # build, so subsequent position micro-updates can reweight the
            # same edges without recomputing the expensive camera gate.
            distance = retained_edge_distance.clamp_min(1e-8)
            retained_scene_scale = distance.median().clamp_min(1e-8)
            spatial = torch.exp(-0.5 * (distance / retained_scene_scale).square())
            axis_compatibility = (axes[src] * axes[dst]).sum(dim=-1).square().clamp(0.0, 1.0)
            opacity_edge = torch.sqrt(opacity[src] * opacity[dst]).clamp(0.0, 1.0)
            self.edge_visibility_factor = (
                preliminary_valid / (spatial * axis_compatibility * opacity_edge).clamp_min(1e-8)
            ).detach()
            self.graph_reference_xyz = xyz.detach().clone()
            self.graph_build_iteration = int(iteration)
            self.topology_rebuild_count += 1
        else:
            self.edge_visibility_factor = self.edge_visibility_factor[positive].detach()

        self.edge_src, self.edge_dst = src, dst
        self.edge_weight, self.edge_direction = weight.detach(), direction.detach()
        self.edge_smooth_weight = edge_smooth_weight
        self.edge_geometry_smooth_weight = edge_geometry_smooth_weight
        self.edge_geometry_curvature = edge_geometry_curvature
        self.node_geometry_weight = node_geometry_weight
        self.scene_scale = float(scene_scale.item())
        self.graph_node_count = n
        if self.stats_backend=='csr':
            if not all_retained:
                self._stats_adjacency=build_adjacency(src,dst,n)
            self._stats_edge_key=(src.data_ptr(),dst.data_ptr(),src.numel(),n)

        gamma = self.gamma_weight * (0.25 + 0.75 * pca_confidence) * graph_confidence
        rho = self.anchor_weight * (
            self.anchor_min + (1.0 - self.anchor_min) * (0.25 + 0.75 * node_reliability)
        )
        # Warm-start every refresh from the field attached to the current
        # Gaussian set.  If clone/split/prune changed the point count, the
        # shape check below falls back to the previous field only when it is
        # still compatible; no PNF target is used to generate new points.
        warm_start = getattr(gaussians, "_pnfsurf_field", None)
        if warm_start is None or warm_start.shape != anchor.shape:
            warm_start = self.field if self.field is not None and self.field.shape == anchor.shape else None
        # A topology rebuild changes the optimization problem itself.  It must
        # receive a full solve even when surviving nodes provide a compatible
        # warm start.  The short realtime solve is reserved for fixed-edge
        # reweight updates only.
        solver_steps = (
            self.solver_max_steps
            if warm_start is None or rebuild_topology
            else self.realtime_solver_steps
        )
        image_objective = None
        if self.lambda_img > 0 and self.image_mode != 'temporal_mm':
            if render_pipe is None:
                raise ValueError('Rendering-aware PNF requires the training rendering pipeline')
            from pnf_rendering import build_rendering_objective
            image_objective = build_rendering_objective(gaussians,cameras,render_pipe,
                self.image_min_alpha,self.image_gpu_budget_mb,evaluation_backend=self.image_operator,
                weight_cache_mb=self.image_weight_cache_mb)
        if self.lambda_img > 0 and self.image_mode == 'temporal_mm':
            from pnf_image_temporal import solve_temporal
            if render_pipe is None:raise ValueError('Temporal image approximation needs a rendering pipeline')
            field,solver_record=solve_temporal(self,gaussians,cameras,render_pipe,iteration,rebuild_topology,
                scatter,anchor,gamma,rho,warm_start,solver_steps,
                self.prediction_previous if (not rebuild_topology or os.environ.get('PNFSURF_RUN_REBUILD_PREDICT','0')=='1') else None)
        else:
            field, solver_record = self._solve_pnf(
                scatter, anchor, gamma, rho,
                initial_field=warm_start,
                max_steps=solver_steps,
                prediction_previous=self.prediction_previous if not rebuild_topology else None,
                image_objective=image_objective,
            )
        del image_objective
        solver_mode = "realtime" if (warm_start is not None and not rebuild_topology) else "full"
        if self.require_convergence and not solver_record["converged"]:
            raise RuntimeError(
                f"PNFSurf {solver_mode} solve did not converge at iteration {iteration}: "
                f"residual={solver_record['projected_gradient_residual']:.8g}, "
                f"tolerance={self.solver_tolerance:.8g}, steps={solver_record['steps']}"
            )

        field = 0.5 * (field + field.transpose(-1, -2))
        field = torch.nan_to_num(field, nan=0.0, posinf=1.0, neginf=-1.0)
        eye = torch.eye(field.shape[-1], device=field.device, dtype=field.dtype)
        if self.lambda_img == 0:
            field = field + eye * 1e-6
        if self.stats_backend!='legacy' and self.spectral_backend=='torch' and not self.hard_field:
            values=_chunked_eigvalsh(field)
        else:
            values, vectors = _chunked_eigh(field,backend=self.spectral_backend,diagnostics=self.spectral_diagnostics)
        confidence = (
            (values[..., 2] - values[..., 1]).clamp(0.0, 1.0)
            * graph_confidence
        )
        if self.hard_field:
            field = _projective_tensor(vectors[..., 2])

        gaussians.set_pnfsurf_field(field, confidence)
        self.prediction_previous = (
            warm_start.detach().clone()
            if self.predict_warm_start and warm_start is not None and not rebuild_topology else None)
        self.tangent_confidence = (
            confidence*(1-self.pca_strength+self.pca_strength*pca_support)
            if self.split_confidence and pca_support is not None else None)
        self.field = field
        self.field_confidence = confidence.detach()
        self.node_count = n
        self.last_refresh_iteration = iteration
        elapsed = time.perf_counter() - started
        record = {
            "iteration": int(iteration),
            "nodes": int(n),
            "edges": int(src.numel()),
            "all_edges_used_for_tangent": self.tangent_max_edges <= 0,
            "seconds": float(elapsed),
            "scene_scale": self.scene_scale,
            "mean_degree": float(degree.mean().item()),
            "isolated_nodes": int((degree == 0).sum().item()),
            "mean_visibility_count": float(visibility_count.mean().item()),
            "mean_pca_confidence": float(pca_confidence.mean().item()),
            "mean_graph_confidence": float(graph_confidence.mean().item()),
            "mean_axis_dispersion": float(axis_dispersion.mean().item()),
            "low_degree_nodes": int((degree < self.min_degree).sum().item()),
            "mean_field_eigengap": float(confidence.mean().item()),
            "mean_edge_weight": float(weight.mean().item()),
            "mean_edge_smooth_weight": float(edge_smooth_weight.mean().item()),
            "mean_edge_geometry_weight": float(edge_geometry_smooth_weight.mean().item()),
            "mean_node_geometry_weight": float(node_geometry_weight.mean().item()),
            "topology_rebuilt": bool(rebuild_topology),
            "topology_operator": ("gpu_exact_bvh_knn" if getattr(self,'gpu_knn_diagnostic',None)
                                  else "gpu_gated_cpu_exact_knn"),
            "gpu_knn_diagnostic": getattr(self,'gpu_knn_diagnostic',None),
            "topology_rebuild_count": int(self.topology_rebuild_count),
            "solver": solver_record,
            "solver_mode": solver_mode,
            "realtime_update": bool(warm_start is not None and not rebuild_topology),
        }
        if self.pnfsurf:
            record['method'] = 'PNFSurf'
            record['geometry_fusion'] = dict(statistics=fuse_statistics,
                gradient_backend=solver_record.get('edge_operator'),
                tangent_calls=getattr(self,'_fused_tangent_calls',0))
            record['pca_pnf'] = dict(mode=self.pca_mode, strength=self.pca_strength,
                                    backend=self.pca_backend, **self.pca_summary)
            record['radiance'] = dict(enabled=self.radiance_enabled,
                mode=self.radiance_mode, algorithm_version=self.radiance_algorithm_version,
                sigma=self.radiance_sigma, refresh_count=self.radiance_refresh_count,
                refreshed=bool(rebuild_topology and self.radiance_enabled),
                seconds=self.radiance_last_seconds if rebuild_topology else 0.,
                **self.radiance_summary)
        self.refresh_records.append(record)
        record['pnf_optimizations'] = self.optimization_config()
        if (not self.refresh_every_iteration) or iteration == self.start_iteration or iteration % 100 == 0:
            print("[PNFSurf] PNF refresh: " + json.dumps(record, sort_keys=True))
        self._topology_decision_key = None
        self._topology_decision_value = None
        return record

    def optimization_config(self):
        return dict(stats_backend=self.stats_backend,spectral_backend=self.spectral_backend,
            robust_covariance=self.robust_covariance,residual_strength=self.residual_strength,
            split_confidence=self.split_confidence,predict_warm_start=self.predict_warm_start,
            prediction_beta=self.prediction_beta,spectral_checks=dict(self.spectral_diagnostics))

    def tangent_gaussians(self,gaussians):
        if not self.split_confidence or self.tangent_confidence is None:
            return gaussians
        if self.tangent_confidence.shape!=gaussians._pnfsurf_confidence.shape or not self.has_current_field(gaussians):
            return gaussians
        from pnfsurf_optim import TangentConfidenceView
        return TangentConfidenceView(gaussians,self.tangent_confidence)

    @torch.no_grad()
    def _update_radiance_statistics(self,gaussians,cameras,visibility,src,dst,rebuild):
        if not rebuild:
            factor=self.edge_radiance_factor
            if factor is None or factor.shape!=src.shape:
                raise RuntimeError('Stale robust-statistics radiance cache')
            return factor
        from pnfsurf_graph import radiance_affinity
        started=time.perf_counter()
        factor=radiance_affinity(gaussians.get_xyz,gaussians.get_features,
            gaussians.active_sh_degree,cameras,visibility,src,dst,self.radiance_sigma,
            self.solver_chunk_size,mode=self.radiance_mode)
        self.radiance_summary=dict(mean=float(factor.mean()),below_01=float((factor<.1).float().mean()),
            minimum=float(factor.min()),maximum=float(factor.max()))
        self.radiance_last_seconds=time.perf_counter()-started
        self.radiance_sh_degree=gaussians.active_sh_degree
        self.radiance_camera_key=self._radiance_camera_signature(cameras)
        self.radiance_refresh_count+=1
        return factor

    @torch.no_grad()
    def refresh_if_needed(
        self,
        gaussians,
        iteration: int,
        visibility: Optional[torch.Tensor] = None,
        projected_depth: Optional[torch.Tensor] = None,
        cameras=None,
        render_pipe=None,
    ) -> Optional[Dict[str, object]]:
        if not self.needs_refresh(gaussians, iteration):
            return None
        return self.refresh(gaussians, iteration, visibility, projected_depth, cameras, render_pipe)

    def has_current_field(self, gaussians) -> bool:
        field = getattr(gaussians, "_pnfsurf_field", None)
        confidence = getattr(gaussians, "_pnfsurf_confidence", None)
        return (
            self.uses_graph
            and field is not None
            and confidence is not None
            and field.shape[0] == gaussians.get_xyz.shape[0]
            and confidence.shape[0] == gaussians.get_xyz.shape[0]
            and self.graph_node_count == gaussians.get_xyz.shape[0]
            and not bool(getattr(gaussians, "_pnfsurf_graph_stale", False))
        )

    def record_gradient_scale(
        self,
        iteration: int,
        base_norm: float,
        auxiliary_norm: float,
        scale: float,
    ) -> None:
        self.gradient_scale_records.append({
            "iteration": int(iteration),
            "base_geometry_gradient_norm": float(base_norm),
            "auxiliary_geometry_gradient_norm": float(auxiliary_norm),
            "scale": float(scale),
        })

    def axis_loss(self, gaussians) -> torch.Tensor:
        if not self.has_current_field(gaussians) or self.disable_axis:
            return gaussians.get_xyz.sum() * 0.0
        axes = F.normalize(gaussians.get_smallest_axis(), dim=-1, eps=1e-8)
        field = gaussians._pnfsurf_field
        alignment = torch.einsum("ni,nij,nj->n", axes, field, axes)
        confidence = gaussians._pnfsurf_confidence.detach()
        geometry_weight = self.node_geometry_weight
        if (
            self.freeze_geometry_reference
            and geometry_weight is not None
            and geometry_weight.shape == confidence.shape
        ):
            # This is intentionally independent of the latest PNF field. It
            # protects axes identified as curved or boundary-adjacent when
            # coupling first began.
            confidence = confidence * geometry_weight.detach()
        if self.disable_eigengap:
            confidence = torch.ones_like(confidence)
        else:
            confidence = confidence * (confidence >= self.confidence_threshold)
        support = getattr(gaussians, "_ambi_prior_support", None)
        if support is not None and support.shape != confidence.shape:
            support = None
        if self.prior_support_gate and self.prior_gate and support is not None:
            support = support.detach().to(confidence.device).clamp(0.0, 1.0)
            if self.global_prior_gate:
                confidence = confidence * support
            else:
                # Keep PNF global, but make unsupported nodes a weak target.
                confidence = confidence * (0.25 + 0.75 * support)
        # AmbiSuR-inspired detached dual-tail routing. The binary tail mask is
        # never differentiated; it only suppresses extra PNF force on
        # photometrically ambiguous, prior-unsupported nodes.
        if self.dual_tail_routing and hasattr(gaussians, "get_features"):
            features = gaussians.get_features.detach()
            if features.shape[1] > 1:
                energy = features[:, 1:, :].square().mean(dim=(1, 2)).sqrt()
                q10, q95 = torch.quantile(energy, torch.tensor([0.10, 0.95], device=energy.device))
                low = ((q10 - energy) / (q10.abs() + 1e-6)).clamp(0.0, 1.0)
                high = ((energy - q95) / (q95.abs() + 1e-6)).clamp(0.0, 1.0)
                ambiguity = torch.maximum(low, high)
                support_for_route = (support if support is not None else torch.zeros_like(ambiguity))
                confidence = confidence * (1.0 - 0.70 * ambiguity * (1.0 - support_for_route.detach()))
        return (confidence * (1.0 - alignment).clamp_min(0.0)).sum() / confidence.sum().clamp_min(1e-6)

    def tangent_loss(self, gaussians) -> torch.Tensor:
        if not self.has_current_field(gaussians) or self.disable_tan:
            return gaussians.get_xyz.sum() * 0.0
        src, dst, weights = self.edge_src, self.edge_dst, self.edge_weight
        if self.tangent_max_edges > 0 and src.numel() > self.tangent_max_edges:
            raise RuntimeError(
                "Tangent edge clipping is disabled for the full PNFSurf method; "
                "set --pnfsurf_tangent_max_edges 0."
            )
        from pnf_geometry_fusion import tangent_loss as fused_tangent_loss
        fused_result=fused_tangent_loss(self,gaussians)
        if fused_result is not None:
            self._fused_tangent_calls=getattr(self,'_fused_tangent_calls',0)+1
            return fused_result
        total = gaussians.get_xyz.new_zeros(())
        mass = gaussians.get_xyz.new_zeros(())
        xyz = gaussians.get_xyz
        field = gaussians._pnfsurf_field
        confidence = gaussians._pnfsurf_confidence.detach().clamp(0.0, 1.0)
        smooth_weight = self.edge_geometry_smooth_weight
        if smooth_weight is None or smooth_weight.shape != weights.shape:
            smooth_weight = torch.ones_like(weights)
        curvature = self.edge_geometry_curvature
        if curvature is None or curvature.shape != weights.shape:
            curvature = torch.zeros_like(weights)
        for start in range(0, src.numel(), self.solver_chunk_size):
            stop = min(start + self.solver_chunk_size, src.numel())
            si, di = src[start:stop], dst[start:stop]
            delta = (xyz[di] - xyz[si]) / self.scene_scale
            midpoint_field = 0.5 * (field[si] + field[di])
            residual = torch.einsum("ei,eij,ej->e", delta, midpoint_field, delta)
            if self.tangent_curvature_deadzone > 0.0:
                # A smooth curved surface has a second-order normal chord
                # component. Do not pull that valid residual into a plane.
                expected_curvature = self.tangent_curvature_deadzone * (
                    curvature[start:stop] * delta.square().sum(dim=-1)
                )
                residual = (residual - expected_curvature).clamp_min(0.0)
            edge_weight = weights[start:stop] * smooth_weight[start:stop]
            edge_weight = edge_weight * torch.sqrt(
                confidence[si].clamp_min(0.05) * confidence[di].clamp_min(0.05)
            )
            support = getattr(gaussians, "_ambi_prior_support", None)
            if support is not None and support.shape != confidence.shape:
                support = None
            if self.prior_support_gate and self.prior_gate and support is not None:
                support_edge = torch.minimum(
                    support[si], support[di]
                ).detach().clamp(0.0, 1.0)
                if self.global_prior_gate:
                    edge_weight = edge_weight * (
                        support_edge >= self.tangent_prior_threshold
                    ).to(edge_weight.dtype)
                else:
                    edge_weight = edge_weight * (0.25 + 0.75 * support_edge)
            # Charbonnier penalty preserves a continuous curved surface while
            # avoiding a large force from a single high-curvature chord.
            robust_residual = torch.sqrt(residual.square() + self.robust_delta**2) - self.robust_delta
            total = total + (edge_weight * robust_residual).sum()
            mass = mass + edge_weight.sum()
        result = total / mass.clamp_min(1e-6)
        return result

    def unsigned_pixel_loss(
        self,
        rendered_normal: torch.Tensor,
        depth_normal: torch.Tensor,
        weight: torch.Tensor,
    ) -> torch.Tensor:
        """Squared unsigned-normal ablation, not the full projective renderer."""
        normal = F.normalize(rendered_normal, dim=0, eps=1e-6)
        # Keep the rendered depth normal as a fixed target for this auxiliary
        # projector loss; otherwise both sides can move together and hide a
        # bad boundary correspondence.
        target = F.normalize(depth_normal.detach(), dim=0, eps=1e-6)
        agreement = (normal * target).sum(dim=0).square()
        valid = (depth_normal.square().sum(dim=0) > 1e-6).to(agreement.dtype)
        pixel_weight = weight * valid
        return ((1.0 - agreement) * pixel_weight).sum() / pixel_weight.sum().clamp_min(1e-6)

    def projective_pixel_loss(
        self,
        projective_map: torch.Tensor,
        depth_normal: torch.Tensor,
        alpha: torch.Tensor,
        edge_weight: torch.Tensor,
    ) -> torch.Tensor:
        # The depth-derived normal is the fixed geometric reference for this
        # auxiliary term.  Letting both the projector and its target receive
        # gradients allows an incorrect edge correspondence to reduce the
        # loss by moving both sides together.
        target = F.normalize(depth_normal.detach(), dim=0, eps=1e-6)
        agreement = torch.einsum("ihw,ijhw,jhw->hw", target, projective_map, target)
        with torch.no_grad():
            matrices = projective_map.permute(2, 3, 0, 1)
            eigenvalues = torch.linalg.eigvalsh(0.5 * (matrices + matrices.transpose(-1, -2)))
            eigengap = (eigenvalues[..., 2] - eigenvalues[..., 1]).clamp(0.0, 1.0)
            valid = (alpha.squeeze(0) > self.mv_min_alpha) & (
                depth_normal.square().sum(dim=0) > 1e-6
            )
            confidence = eigengap if not self.disable_eigengap else torch.ones_like(eigengap)
            pixel_weight = edge_weight * alpha.squeeze(0).clamp(0.0, 1.0) * confidence * valid
        return ((1.0 - agreement).clamp(0.0, 1.0) * pixel_weight).sum() / pixel_weight.sum().clamp_min(1e-6)

    def multiview_projective_loss(
        self,
        reference_map: torch.Tensor,
        nearest_map: torch.Tensor,
        reference_alpha: torch.Tensor,
        nearest_alpha: torch.Tensor,
        valid_indices: torch.Tensor,
        nearest_grid: torch.Tensor,
        reference_camera,
        nearest_camera,
        geometric_weight: torch.Tensor,
        photometric_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        reference = reference_map.permute(2, 3, 0, 1).reshape(-1, 3, 3)[valid_indices]
        sampled = F.grid_sample(
            nearest_map.reshape(1, 9, nearest_map.shape[-2], nearest_map.shape[-1]),
            nearest_grid.reshape(1, -1, 1, 2), mode="bilinear",
            padding_mode="zeros", align_corners=True,
        ).reshape(9, -1).transpose(0, 1).reshape(-1, 3, 3)
        if self.mv_stopgrad:
            # The reference view remains the student. Across viewpoint
            # sampling every camera alternates into that role, without a bad
            # correspondence moving both projectors in one backward pass.
            sampled = sampled.detach()
        sampled_alpha = F.grid_sample(
            nearest_alpha.unsqueeze(0), nearest_grid.reshape(1, -1, 1, 2),
            mode="bilinear", padding_mode="zeros", align_corners=True,
        ).reshape(-1)
        reference_alpha_flat = reference_alpha.reshape(-1)[valid_indices]

        ref_rotation = reference_camera.world_view_transform[:3, :3]
        nearest_rotation = nearest_camera.world_view_transform[:3, :3]
        reference_world = ref_rotation @ reference @ ref_rotation.transpose(-1, -2)
        nearest_world = nearest_rotation @ sampled @ nearest_rotation.transpose(-1, -2)
        agreement = (reference_world * nearest_world).sum(dim=(-1, -2))
        if self.mv_normalized_similarity:
            reference_norm = torch.linalg.vector_norm(reference_world, dim=(-1, -2))
            nearest_norm = torch.linalg.vector_norm(nearest_world, dim=(-1, -2))
            agreement = agreement / (reference_norm * nearest_norm).clamp_min(1.0e-6)
            agreement = agreement.clamp(-1.0, 1.0)

        with torch.no_grad():
            ref_values = torch.linalg.eigvalsh(0.5 * (reference + reference.transpose(-1, -2)))
            near_values = torch.linalg.eigvalsh(0.5 * (sampled + sampled.transpose(-1, -2)))
            confidence = torch.minimum(
                ref_values[:, 2] - ref_values[:, 1],
                near_values[:, 2] - near_values[:, 1],
            ).clamp(0.0, 1.0)
            if self.disable_eigengap:
                confidence = torch.ones_like(confidence)
            inside = (nearest_grid.abs() <= 1.0).all(dim=-1)
            pixel_weight = (
                geometric_weight * reference_alpha_flat.clamp(0.0, 1.0)
                * sampled_alpha.clamp(0.0, 1.0) * confidence * inside
            )
            if photometric_mask is not None:
                pixel_weight = pixel_weight * photometric_mask.detach().to(pixel_weight.dtype)
        return ((1.0 - agreement).clamp(0.0, 1.0) * pixel_weight).sum() / pixel_weight.sum().clamp_min(1e-6)

    def save_stats(self, model_path: str) -> None:
        if not self.active:
            return
        from pnf_image_temporal import OBJECTIVE_VERSION as temporal_objective_version
        path = Path(model_path) / ("pnfsurf_stats.json" if self.pnfsurf else "pnfsurf_legacy_stats.json")
        path.write_text(json.dumps({
            "method": "PNFSurf" if self.pnfsurf else "PNFSurf legacy",
            "algorithm_version": self.radiance_algorithm_version if self.pnfsurf else "pnfsurf_legacy",
            "objective_version": (temporal_objective_version if self.image_mode=='temporal_mm'
                else "pnfsurf_rendering_tangent_diagonal_mm_v1" if self.image_mode=='diagonal_mm'
                else "pnfsurf_rendering_convex_eq7_15_v1") if self.lambda_img>0 else "geometric_only",
            "radiance_enabled": self.radiance_enabled,
            "radiance_mode": self.radiance_mode if self.pnfsurf else None,
            "radiance_sigma": self.radiance_sigma if self.pnfsurf else None,
            "pca_integration": dict(mode=self.pca_mode, strength=self.pca_strength,
                                    isotropy=self.pca_isotropy, backend=self.pca_backend,
                                    geometry_reference='detached_centered_statistics_inside_each_pnf_solve',
                                    summary=self.pca_summary),
            "pnf_optimizations": self.optimization_config(),
            "radiance_update_policy": "all_common_training_views_at_topology_refresh",
            "start_iteration": self.start_iteration,
            "coupling_start_iteration": self.coupling_start_iteration,
            "refresh_iterations": list(self.refresh_iterations),
            "projective_start_iteration": self.projective_start_iteration,
            "refresh_every_iteration": self.refresh_every_iteration,
            "field_update_interval": self.field_update_interval,
            "loss_synchronized_with_field": self.sync_loss_with_field,
            "realtime_solver_steps": self.realtime_solver_steps,
            "topology_position_threshold": self.topology_position_threshold,
            "topology_max_interval": self.topology_max_interval,
            "graph_k": self.graph_k,
            "min_degree": self.min_degree,
            "degree_saturation": self.degree_saturation,
            "dispersion_temperature": self.dispersion_temperature,
            "allow_graph_fallback": self.allow_graph_fallback,
            "max_edges": self.max_edges,
            "tangent_max_edges": self.tangent_max_edges,
            "solver_max_steps": self.solver_max_steps,
            "solver_tolerance": self.solver_tolerance,
            "lambda_img": self.lambda_img,
            "image_mapping_stop": self.image_mapping_stop,
            "image_mode": self.image_mode,
            "image_mm_max_updates": self.image_mm_max_updates,
            "image_certificate_scale": self.image_certificate_scale,
            "image_node_tolerance": self.image_node_tolerance,
            "image_operator": self.image_operator,
            "image_weight_cache_mb": self.image_weight_cache_mb,
            "image_temporal_interval": self.image_temporal_interval,
            "image_temporal_guard": self.image_temporal_guard,
            "image_exact_audit_every": self.image_exact_audit_every,
            "image_min_alpha": self.image_min_alpha,
            "image_observations": "all_training_views_all_valid_full_resolution_pixels" if self.lambda_img>0 else "disabled",
            "acceleration_path": "gpu_gate_cpu_exact_knn",
            "require_convergence": self.require_convergence,
            "beta_s": self.beta_s,
            "beta_t": self.beta_t,
            "beta_q": self.beta_q,
            "depth_relative_threshold": self.depth_relative_threshold,
            "occlusion_aware_visibility": self.occlusion_aware_visibility,
            "visibility_prior_relative_threshold": self.visibility_prior_relative_threshold,
            "visibility_prior_abs_threshold": self.visibility_prior_abs_threshold,
            "visibility_prior_conf_quantile": self.visibility_prior_conf_quantile,
            "lambda_axis": self.lambda_axis,
            "lambda_tan": self.lambda_tan,
            "lambda_sv_proj": self.lambda_sv_proj,
            "lambda_mv_proj": self.lambda_mv_proj,
            "confidence_reweight_normals": self.confidence_reweight_normals,
            "confidence_floor": self.confidence_floor,
            "confidence_power": self.confidence_power,
            "prior_gate": self.prior_gate,
            "global_prior_gate": self.global_prior_gate,
            "dual_tail_routing": self.dual_tail_routing,
            "prior_support_gate": self.prior_support_gate,
            "tangent_prior_threshold": self.tangent_prior_threshold,
            "edge_aware": self.edge_aware,
            "depth_jump_threshold": self.depth_jump_threshold,
            "depth_jump_fraction": self.depth_jump_fraction,
            "depth_jump_min_views": self.depth_jump_min_views,
            "depth_abs_threshold": self.depth_abs_threshold,
            "curvature_temperature": self.curvature_temperature,
            "curvature_floor": self.curvature_floor,
            "robust_delta": self.robust_delta,
            "pixel_edge_quantile": self.pixel_edge_quantile,
            "pixel_depth_quantile": self.pixel_depth_quantile,
            "pixel_edge_dilation": self.pixel_edge_dilation,
            "pixel_edge_floor": self.pixel_edge_floor,
            "mv_min_alpha": self.mv_min_alpha,
            "freeze_geometry_reference": self.freeze_geometry_reference,
            "freeze_pixel_boundaries": self.freeze_pixel_boundaries,
            "tangent_curvature_deadzone": self.tangent_curvature_deadzone,
            "mv_normalized_similarity": self.mv_normalized_similarity,
            "mv_stopgrad": self.mv_stopgrad,
            "gradient_ratio": self.gradient_ratio,
            "gradient_ratio_interval": self.gradient_ratio_interval,
            "disable_graph": self.disable_graph,
            "disable_axis": self.disable_axis,
            "disable_tan": self.disable_tan,
            "disable_overlap": self.disable_overlap,
            "disable_eigengap": self.disable_eigengap,
            "hard_field": self.hard_field,
            "unsigned_only": self.unsigned_only,
            "gradient_scale_records": self.gradient_scale_records,
            "refresh_records": self.refresh_records,
        }, separators=(',', ':')))
