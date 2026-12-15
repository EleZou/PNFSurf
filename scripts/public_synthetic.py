"""Acquire the public inputs used to produce NeRF-Synthetic evaluation PLYs."""

import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from scripts.common import ROOT, digest
from scripts.download_assets import download
from scripts.hfs_reference import convert_hfs


def fetch_source(target, asset, override):
    if target.is_file():
        if target.stat().st_size == asset["bytes"] and digest(target) == asset["sha256"]:
            return target
        with TemporaryDirectory(prefix=".repair-", dir=target.parent) as tmp:
            replacement = download(Path(tmp) / target.name, asset, asset["urls"], override)
            replacement.replace(target)
        return target
    return download(target, asset, asset["urls"], override)


def public_candidates(cache, scenes, sources):
    downloads = cache / "downloads/nerf_synthetic_references"
    hfs = sources["hfs"]
    blend_archive = sources["blend_archive"]
    blend_scenes = [scene for scene in scenes if scene not in hfs]
    if any(scene not in blend_archive["members"] for scene in blend_scenes):
        raise ValueError("No public reference source for the selected scene.")
    if blend_scenes and (sys.platform != "linux" or platform.machine().lower() != "x86_64"):
        raise ValueError("The Blender reference export requires Linux x86-64. An existing PLY directory can be supplied with --synthetic-gt.")

    with TemporaryDirectory(prefix=".synthetic-", dir=cache) as tmp:
        work = Path(tmp)
        for scene in scenes:
            if scene not in hfs:
                continue
            asset = hfs[scene]
            obj = fetch_source(downloads / f"{scene}_new.obj", asset, "synthetic-obj")
            candidate = work / f"{scene}.ply"
            with obj.open("rb") as source:
                convert_hfs(source, candidate)
            yield scene, candidate

        if not blend_scenes:
            return
        scene_zip = fetch_source(downloads / "blend_files_fixed.zip", blend_archive, "synthetic-gt")
        runtime = sources["blender_linux_x64"]
        runtime_tar = fetch_source(downloads / "blender-2.82a-linux64.tar.xz", runtime, "synthetic-gt")
        # download() verifies the official tarball before any of its files are unpacked.
        try:
            subprocess.run(["tar", "-xJf", runtime_tar, "--no-same-owner", "--no-same-permissions", "-C", work], check=True)
        except (OSError, subprocess.CalledProcessError) as error:
            raise ValueError("Could not unpack Blender 2.82a. Install tar and xz-utils or supply --synthetic-gt.") from error
        blender = work / "blender-2.82a-linux64/blender"
        exporter = ROOT / "scripts/export_synthetic_blend.py"
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
        with ZipFile(scene_zip) as archive:
            for scene in blend_scenes:
                blend = work / f"{scene}.blend"
                with archive.open(f"blend_files_fixed/{scene}.blend") as src, blend.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
                if digest(blend) != blend_archive["members"][scene]:
                    raise ValueError(f"SHA-256 mismatch for the public {scene} Blender scene.")
                candidate = work / f"{scene}.ply"
                command = [blender, "--background", "--factory-startup", "--disable-autoexec", "--threads", "1",
                           blend, "--python-exit-code", "1", "--python", exporter, "--", candidate]
                try:
                    subprocess.run(command, env=env, cwd=work, stdout=sys.stderr, check=True)
                except (OSError, subprocess.CalledProcessError) as error:
                    raise ValueError(f"Blender 2.82a could not export {scene}. See the Linux dependencies in DATASETS.md.") from error
                yield scene, candidate
