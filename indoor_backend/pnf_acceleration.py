"""Require the verified CUDA path for future PNFSurf training launches.

This audits real kernels, not just import success. It never changes optimizer,
field, graph, sampling, precision, or convergence hyperparameters.
"""
import hashlib
import json
import os
from pathlib import Path
import torch

PROFILE = 'verified_full_pnf_v2'


def require_verified_acceleration(field, model_path):
    if not field.active:
        return None
    import projective_field as pf
    import pnfsurf_gpu_ops as ops
    from pnfsurf_psd_ops import reconstruct_psd
    if not torch.cuda.is_available() or not ops.TRITON_AVAILABLE:
        raise RuntimeError('Full PNF acceleration requested: CUDA and Triton are required; no silent fallback')
    if pf.triton_base_gradient is None or pf.triton_edge_gradient is None or pf.reconstruct_psd is None:
        raise RuntimeError('Full PNF acceleration requested: a verified fused operator failed to load')
    with torch.no_grad():
        # Fixed deterministic inputs: do not consume the experiment RNG stream.
        x = torch.eye(3, device='cuda', dtype=torch.float32).repeat(2, 1, 1)
        rho = torch.ones(2, device='cuda')
        result = torch.empty_like(x)
        if not ops.triton_base_gradient(x, x, rho, x, result):
            raise RuntimeError('Triton base-gradient kernel did not execute')
        torch.testing.assert_close(result, x, rtol=0, atol=0)
        src = torch.tensor([0], device='cuda', dtype=torch.long)
        dst = torch.tensor([1], device='cuda', dtype=torch.long)
        weight = torch.ones(1, device='cuda')
        direction = torch.tensor([[1., 0., 0.]], device='cuda')
        ran = ops.triton_edge_gradient(x, src, dst, weight, weight, direction,
                                      result, .2, .1, .1, False)
        if ran is None or not torch.isfinite(result).all():
            raise RuntimeError('Triton edge-gradient kernel did not execute correctly')
        eigenvalues, eigenvectors = torch.linalg.eigh(x)
        projected = reconstruct_psd(eigenvalues, eigenvectors)
        torch.testing.assert_close(projected, x / 3., atol=1e-6, rtol=1e-6)
        torch.cuda.synchronize()
    from pnf_graph_acceleration import enabled as fused_graph_enabled, preflight as graph_preflight
    graph_validation = graph_preflight() if fused_graph_enabled() else dict(enabled=False)
    from pnf_observation_acceleration import enabled as observation_fast, preflight as observation_preflight
    observation_validation=observation_preflight() if observation_fast() else dict(enabled=False)
    from pnf_knn_gpu import enabled as gpu_knn_enabled, preflight as gpu_knn_preflight
    from pnf_render_batch import enabled as batch_enabled, preflight as batch_preflight
    gpu_knn_validation=gpu_knn_preflight() if gpu_knn_enabled() else dict(enabled=False)
    batch_validation=batch_preflight() if batch_enabled() and field.lambda_img>0 else dict(enabled=False)
    from pnf_knn_gpu import incremental_preflight
    incremental_validation=(incremental_preflight() if os.environ.get('PNFSURF_RUN_INCREMENTAL_KNN','0')=='1'
                            else dict(enabled=False))
    from pnf_geometry_fusion import preflight as geometry_preflight
    geometry_validation=geometry_preflight()
    root = Path(__file__).resolve().parent
    sources = ['ambisur_integration.py', 'pnf_ambisur_alpha.h',
               'train.py', 'projective_field.py', 'pnfsurf_gpu_ops.py', 'pnfsurf_psd_ops.py',
               'pnf_acceleration.py', 'pnfsurf_graph.py', 'pnf_runtime_acceleration.py',
               'pnf_graph_acceleration.py', 'pnf_graph_acceleration.cu',
               'pnf_observation_acceleration.py','pnf_observation_ops.cu','pnf_refresh_fused.cu']
    sources += ['pnfsurf_pca.py','pnfsurf_optim.py','pnfsurf_stats_ops.py','pnfsurf_spectral.py']
    sources += ['pnfsurf_radiance_acceleration.py', 'pnfsurf_radiance_acceleration.cu']
    sources += ['pnf_refresh_schedule.py']
    sources += ['pnf_knn_gpu.py','pnf_knn_gpu.cu','pnf_render_batch.py','pnf_render_batch.cu']
    sources += ['pnf_memory_policy.py','pnfsurf_topology_state.py']
    sources += ['pnf_refresh_memory.py','pnfsurf_evidence.py']
    sources += ['pnf_geometry_fusion.py','pnf_geometry_statistics.py','pnf_geometry_gradient.py',
                'pnf_geometry_atomic.py','pnf_geometry_atomic.cu']
    if field.lambda_img>0:
        sources += ['pnf_rendering.py','pnf_render_ops.cu','pnf_render_fused.cu','pnf_image_majorizer.py','pnf_image_certified.py']
        if os.environ.get('PNFSURF_RUN_COMPACT_OBSERVATIONS','1')!='0':
            sources += ['pnf_observation_compact.py']
            sources += [str(p.relative_to(root)) for p in sorted(
                (root/'submodules/pnfsurf-observation-compact').rglob('*'))
                if p.is_file() and p.suffix in ('.cu','.cpp','.h')]
        if field.image_operator=='cached_cuda_warp':
            sources += ['pnf_render_cached.py','pnf_render_cached.cu']
        if field.image_mode=='temporal_mm':
            sources += ['pnf_image_temporal.py']
            if os.environ.get('PNFSURF_RUN_PROXY_RECOVERY','0')=='1':
                sources += ['pnf_proxy_recovery.py']
    from pnf_runtime_acceleration import runtime_policy
    report = dict(profile=PROFILE, preflight_passed=True, runtime_resource_policy=runtime_policy(field.field_update_interval),
        method='PNFSurf' if field.pnfsurf else 'PNFSurf legacy',
        torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
        enabled=['gpu_exact_bvh_knn' if gpu_knn_enabled() else 'gpu_gated_cpu_exact_knn', 'triton_base_gradient', 'triton_edge_gradient',
                 'eigh_fused_reconstruction', 'reused_gradient_buffer', 'cached_gamma_scatter',
                 'chunked_psd_output_buffer', 'deferred_diagnostic_transfers',
                 'no_unused_energy_allocations', 'topology_observation_cache'],
        fused_graph_validation=graph_validation,
        observation_validation=observation_validation,
        gpu_knn_validation=gpu_knn_validation,batch_replay_validation=batch_validation,
        incremental_knn_validation=incremental_validation,
        geometry_fusion_validation=geometry_validation,
        training_schedule=dict(pnf_field_interval=field.field_update_interval,
            pnf_loss_synchronized_with_field=field.sync_loss_with_field,
            schedule_origin_iteration=field.start_iteration,base_losses_every_iteration=True,
            loss_coefficients='original coefficients on active PNF steps'),
        r11_execution={key:os.environ.get(key,'0') for key in ('PNFSURF_RUN_MEMORY_RECLAIM',
            'PNFSURF_RUN_STREAM_BATCH','PNFSURF_RUN_STREAM_BATCH_SIZE','PNFSURF_RUN_INCREMENTAL_KNN','PNFSURF_RUN_REBUILD_PREDICT')},
        radiance_cache=field.radiance_enabled,
        radiance_mode=field.radiance_mode,
        inner_rendering_objective=dict(enabled=field.lambda_img>0,lambda_img=field.lambda_img,
            backend='fixed_tile_replay',observation_scope='all_training_views_full_resolution',
            evaluation_backend=field.image_operator,image_mode=field.image_mode,
            approximated_image_energy=field.image_mode in ('diagonal_mm','temporal_mm'),
            lagged_image_statistics=field.image_mode=='temporal_mm',
            image_temporal_max_age=getattr(field,'image_temporal_interval',32),
            image_temporal_guard=getattr(field,'image_temporal_guard','strict'),
            local_surrogate_with_original_certificate=field.image_mode=='certified_mm',
            gpu_cache_budget_mb=field.image_gpu_budget_mb,
            weight_cache_budget_mb=getattr(field,'image_weight_cache_mb',12288),
            weight_cache_scope='current_frozen_subproblem_only',
            weight_cache_precision='fp32_exact_all_contributions'),
        spectral_backend=field.spectral_backend,
        pnf_optimization_config=field.optimization_config(),
        cuda_graph=dict(enabled=False, projection_capture_supported=False,
                        reason='Exact eigh capture failed; measured gradient-only replay did not improve latency',
                        evidence='reports/pnfsurf_acceleration_20261014/cuda_graph_projection.json; cuda_graph_gradient.json'),
        precision=('CUDA float32 with checked Jacobi and per-matrix torch fallback; no precision reduction'
                   if field.spectral_backend == 'jacobi' else 'Existing CUDA float32 with exact eigh; no precision reduction'),
        convergence_tolerance=field.solver_tolerance, solver_max_steps=field.solver_max_steps,
        parameters_changed=False,
        numerical_inference_changed=os.environ.get('PNFSURF_RUN_TOPOLOGY_PROXY','0')=='1',
        r12_execution={key:os.environ.get(key,'0') for key in
            ('PNFSURF_RUN_TOPOLOGY_PROXY','PNFSURF_RUN_TOPOLOGY_EXACT_INTERVAL')},
        r13_execution=dict(adaptive_recovery=os.environ.get('PNFSURF_RUN_PROXY_RECOVERY','0')=='1',
            field_update_interval=field.field_update_interval,thresholds_relaxed=False),
        r14_execution=dict(preallocated_visibility=True,previous_local_tables_released=True,
            phase_aware_cache=os.environ.get('PNFSURF_RUN_LOWMEM_REFRESH','0')=='1',
            image_cache_cap_mb=int(os.environ.get('PNFSURF_RUN_IMAGE_CACHE_MAX_MB','16384')),
            recovery_checkpoint_every=int(os.environ.get('PNFSURF_RUN_RECOVERY_CHECKPOINT_EVERY','0')),
            projection_arithmetic_changed=False,views_subsampled=False,precision_changed=False),
        source_sha256={name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in sources})
    output = Path(model_path) / 'acceleration_manifest.json'
    temp = output.with_suffix('.json.tmp')
    temp.write_text(json.dumps(report, indent=2)+'\n')
    temp.replace(output)
    print('[PNF acceleration] ' + PROFILE + ': verified kernels required; manifest=' + str(output), flush=True)
    return report
