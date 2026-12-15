"""Default mesh stages selected by the TnT or Mip360 dataset profile."""
import argparse
from pathlib import Path

from .settings import load, settings


def mip_parameters(job, extraction, quality):
    from .mip360 import reference_parameters

    cameras = load(Path(job["model"]) / "cameras.json")
    split = job["split"]
    names = sorted(camera["img_name"] for camera in cameras)
    if names[::8] != split["test"] or not split["test"] or sorted(split["train"] + split["test"]) != names:
        raise ValueError("The registered Mip360 training split differs from the model cameras")
    heldout = set(split["test"])
    training = [camera for camera in cameras if camera["img_name"] not in heldout]
    params = reference_parameters(training)
    params.update(
        voxel_size=params["original_voxel_size"] * quality["voxel_factor"],
        render_resolution_divisor=extraction["resolution_divisor"],
        halo_voxels=quality["halo_voxels"],
        volume_unit_resolution=quality["volume_unit_resolution"],
        depth_sampling_stride=quality["depth_sampling_stride"],
    )
    params["sdf_trunc"] = params["voxel_size"] * quality["sdf_trunc_scale"]
    return training, params


def postprocess(source, out, cache, metadata, center, radius, voxel, quality):
    import numpy as np
    from .floaters import clean_file, save
    from .gaps import append_exact, repair_file as bridge
    from .holes import boundary_loops, observed_depth, read_compact, supported_batch, triangulate

    policy = quality["hole_completion"]
    radius *= policy["working_radius_factor"]
    patched = out / "patched.ply"
    if not (out / "holes.done.json").exists():
        _, faces, xyz, _ = read_compact(source)
        loops = boundary_loops(xyz, faces, center, radius) if policy["enabled"] else []
        pending = []
        accepted = []
        tested = 0

        def flush():
            nonlocal tested
            measurements = supported_batch([p[1] for p in pending], cache, metadata, voxel, policy)
            accepted.extend(p[0] for p, (valid, _) in zip(pending, measurements) if valid)
            tested += len(pending)
            pending.clear()

        for loop in sorted(loops, key=len, reverse=True):
            proposal = triangulate(loop, xyz, voxel, radius, policy)
            if proposal is not None:
                pending.append(proposal)
                if (len(pending) >= policy["batch_proposals"]
                        or sum(len(p[1]) for p in pending) >= policy["batch_samples"]):
                    flush()
        flush()
        observed_depth.cache_clear()
        triangles = np.concatenate(accepted) if accepted else np.empty((0, 3), dtype=np.int32)
        # A retry can encounter the output from a worker stopped before its receipt.
        patched.unlink(missing_ok=True)
        append_exact(source, patched, triangles)
        save(out / "holes.done.json", dict(tested=tested, faces_added=len(triangles)))
    floaters = quality["floaters"]
    gap = quality["gap_completion"]

    def clean(mesh, destination):
        if not destination.with_suffix(".cleanup.json").is_file():
            destination.unlink(missing_ok=True)
        clean_file(mesh, destination, floaters["minimum_component_triangles"], scratch=out / "sort")

    if gap["enabled"]:
        if gap["after_fragment_cleanup"] and floaters["enabled"]:
            cleaned = out / "cleaned_before_gaps.ply"
            clean(patched, cleaned)
            patched = cleaned
        gap_mesh = out / "connected.ply"
        if not (out / "gaps.json").is_file():
            gap_mesh.unlink(missing_ok=True)
        bridge(patched, gap_mesh, cache, metadata, voxel, center, radius, out / "gaps.json",
               support_policy=policy)
        patched = gap_mesh

    final = out / quality["final_filename"]
    if floaters["enabled"]:
        clean(patched, final)
    elif not final.is_file():
        append_exact(patched, final, [])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--phase", choices=("depth", "consistency", "fuse", "merge", "repair", "metrics"), required=True)
    cli = parser.parse_args()
    job = load(cli.job)
    profile = job["profile"]
    dataset, branch = profile["dataset"], profile["backbone"]
    extraction, quality = settings(profile)
    out = Path(job["mesh_work"])
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "depth"
    final_mesh = out / quality["final_filename"]
    if dataset == "mip360":
        from runtime import config_namespace
        from . import mip360

        model = Path(job["model"])
        cameras, params = mip_parameters(job, extraction, quality)
        options = config_namespace(model / "cfg_args")
        manifest = dict(scene=profile["scene"], branches={branch: dict(
            source=str(model / f'point_cloud/iteration_{extraction["checkpoint"]}/point_cloud.ply'),
            sigma=options.get("ambisur_trunc_sigma", 4.),
            disable_trunc=options.get("ambisur_disable_trunc", False))})
        if cli.phase == "depth":
            mip360.render_cache(branch, manifest, out, cache, params, cameras)
        elif cli.phase == "fuse":
            mip360.fuse(branch, manifest, out, cache, params)
        elif cli.phase == "merge":
            if not (out / "fine.complete.json").exists():
                (out / "mesh_fine_all_components.ply").unlink(missing_ok=True)
                mip360.merge(branch, manifest, out, params)
        elif cli.phase == "repair":
            import numpy as np

            postprocess(out / "mesh_fine_all_components.ply", out, cache,
                        load(cache / "complete.json")["views"], np.asarray(params["center"]),
                        params["estimated_radius"], params["voxel_size"], quality)
        else:
            parser.error("This stage is not used for Mip360")
    else:
        from . import tnt

        if cli.phase == "depth":
            tnt.render_depths(profile, Path(job["model"]), cache, extraction)
        elif cli.phase == "consistency":
            from .depth_consistency import prepare

            prepare(cache, out / "consistency", out / "status.json", extraction["depth_consistency"])
        elif cli.phase == "fuse":
            mode = extraction.get("depth_consistency")
            fusion_depth = out / "consistency" / mode if mode else cache
            final_mesh.unlink(missing_ok=True)
            for name in ("repaired.ply", "unrepaired.ply", "mesh_postprocess.json"):
                (out / name).unlink(missing_ok=True)
            tnt.fuse(fusion_depth, extraction, final_mesh)
        elif cli.phase == "metrics":
            from .floaters import save

            save(out / "metrics.json", tnt.metric(Path(job["source"]), final_mesh, out / "evaluation"))
        else:
            parser.error("This stage is not used for TnT")


if __name__ == "__main__":
    main()
