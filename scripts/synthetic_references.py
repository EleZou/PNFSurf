"""Prepare the NeRF-Synthetic evaluation meshes from Wavefront OBJ or existing PLY files."""

import argparse
from contextlib import nullcontext
import hashlib
import lzma
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import struct
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from scripts.common import ROOT, digest, lock, read, write
from scripts.reference_ply import FACE, VERTEX, ply_header
from scripts.hfs_reference import convert_hfs
from scripts.public_synthetic import public_candidates


def triangle_digest(path):
    """Hash ordered float32 triangle corners, independent of vertex indexing and unused vertices."""
    result = hashlib.sha256()
    with path.open("rb") as mesh:
        header = [mesh.readline(256) for _ in range(10)]
        nv = int(header[3].removeprefix(b"element vertex "))
        nf = int(header[7].removeprefix(b"element face "))
        count_type = "uint" if header[8] == b"property list uint int vertex_indices\n" else "uchar"
        face_record = struct.Struct("<I3i") if count_type == "uint" else FACE
        if nv <= 0 or nf <= 0 or b"".join(header) != ply_header(nv, nf, count_type):
            raise ValueError("Unsupported reference PLY layout")
        if path.stat().st_size != mesh.tell() + nv * VERTEX.size + nf * face_record.size:
            raise ValueError("Invalid reference PLY length")
        vertices = mesh.read(nv * VERTEX.size)
        if any(not all(map(math.isfinite, xyz)) for xyz in VERTEX.iter_unpack(vertices)):
            raise ValueError("Nonfinite reference vertex")
        for block in iter(lambda: mesh.read(face_record.size * 32768), b""):
            corners = bytearray()
            for size, a, b, c in face_record.iter_unpack(block):
                if size != 3 or min(a, b, c) < 0 or max(a, b, c) >= nv:
                    raise ValueError("Invalid reference triangle")
                for index in (a, b, c):
                    start = index * VERTEX.size
                    corners.extend(vertices[start:start + VERTEX.size])
            result.update(corners)
    return result.hexdigest()


def verify_mesh(path, scene, assets):
    actual = digest(path)
    if actual == assets["nerf_synthetic_gt_sha256"][scene]:
        return actual
    error = f"{scene}: geometry differs from the release reference. Check the OBJ version and coordinates."
    try:
        triangles = triangle_digest(path)
    except (ValueError, OverflowError, struct.error) as cause:
        raise ValueError(error) from cause
    if triangles != assets["nerf_synthetic_gt_triangles_sha256"][scene]:
        raise ValueError(error)
    return actual


def obj_to_ply(source, candidate, *, keep_polygons=False):
    """Convert geometry in source order, leaving the OBJ and its auxiliary files untouched."""
    nv = nf = 0
    largest_index = -1
    original = hashlib.sha256()
    with (candidate.parent / "vertices.bin").open("w+b") as vertices, \
            (candidate.parent / "faces.bin").open("w+b") as faces:
        continued = bytearray()
        for number, raw in enumerate(source, start=1):
            original.update(raw)
            if number == 1:
                raw = raw.removeprefix(b"\xef\xbb\xbf")
            line = raw.partition(b"#")[0].strip()
            if line.endswith(b"\\"):
                continued.extend(line[:-1] + b" ")
                continue
            if continued:
                line = bytes(continued) + line
                continued.clear()
            fields = line.split()
            if not fields:
                continue
            try:
                if fields[0] == b"v":
                    if len(fields) < 4:
                        raise ValueError("missing vertex coordinates")
                    xyz = tuple(map(float, fields[1:4]))
                    if not all(map(math.isfinite, xyz)):
                        raise ValueError("nonfinite vertex")
                    if len(fields) == 5 and float(fields[4]) != 1.0:
                        raise ValueError("unsupported homogeneous vertex weight")
                    vertices.write(VERTEX.pack(*xyz))
                    nv += 1
                elif fields[0] == b"f":
                    if len(fields) < 4:
                        raise ValueError("face has fewer than three vertices")
                    indices = []
                    for corner in fields[1:]:
                        value = int(corner.partition(b"/")[0])
                        if value == 0 or value < -nv:
                            raise ValueError("invalid OBJ vertex index")
                        indices.append(value - 1 if value > 0 else nv + value)
                    largest_index = max(largest_index, max(indices))
                    if keep_polygons:
                        faces.write(struct.pack("<I", len(indices)))
                        faces.write(struct.pack(f"<{len(indices)}i", *indices))
                        nf += 1
                    else:
                        for j in range(1, len(indices) - 1):
                            faces.write(FACE.pack(3, indices[0], indices[j], indices[j + 1]))
                            nf += 1
            except (ValueError, OverflowError, struct.error) as error:
                raise ValueError(f"Invalid OBJ geometry at line {number}: {error}") from error
        if continued or not nv or not nf or largest_index >= nv:
            raise ValueError("Incomplete OBJ mesh or face referencing a missing vertex")
        with candidate.open("wb") as dest:
            dest.write(ply_header(nv, nf, "uint" if keep_polygons else "uchar"))
            for stream in (vertices, faces):
                stream.seek(0)
                shutil.copyfileobj(stream, dest, length=1024 * 1024)
    return original.hexdigest()


def scene_sources(names, scenes, known_scenes, *, allow_missing=False):
    matches = {scene: [] for scene in scenes}
    for name in names:
        path = PurePosixPath(name)
        if path.suffix.lower() != ".obj" or any(p.startswith(".") or p == "__MACOSX" for p in path.parts):
            continue
        # Prefer the filename, then its nearest containing scene directory.
        for part in (path.stem, *reversed(path.parent.parts)):
            tokens = set(re.findall(r"[a-z0-9]+", part.lower()))
            detected = tokens.intersection(known_scenes)
            if detected:
                if len(detected) > 1 and detected.intersection(scenes):
                    raise ValueError(f"Ambiguous scene name in {name}")
                for scene in detected.intersection(scenes):
                    matches[scene].append(name)
                break
    for scene, sources in matches.items():
        if allow_missing and not sources:
            continue
        if len(sources) != 1:
            raise ValueError(f"{scene}: found {len(sources)} matching OBJ files. Use <scene>.obj or <scene>/mesh.obj once per scene.")
    return {scene: sources[0] for scene, sources in matches.items() if sources}


def import_scene(stream, target, scene, assets):
    target.parent.mkdir(parents=True, exist_ok=True)
    receipt = target.with_name(".obj_import.json")
    existing = None
    if target.is_file():
        try:
            existing = verify_mesh(target, scene, assets)
        except ValueError:
            # Replace a damaged cache entry only after its replacement passes verification.
            pass
    if existing and receipt.is_file():
        try:
            previous = read(receipt)
        except ValueError:
            previous = {}
        fingerprint = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            fingerprint.update(chunk)
        if previous == {"obj_sha256": fingerprint.hexdigest(), "ply_sha256": existing}:
            return existing
        stream.seek(0)
    with TemporaryDirectory(prefix=".obj-", dir=target.parent) as work:
        candidate = Path(work) / "mesh.ply"
        source_hash = obj_to_ply(stream, candidate)
        hfs = assets.get("nerf_synthetic_reference_sources", {}).get("hfs", {}).get(scene, {})
        if source_hash == hfs.get("sha256"):
            stream.seek(0)
            convert_hfs(stream, candidate)
        try:
            result = verify_mesh(candidate, scene, assets)
        except ValueError as error:
            raise ValueError(f"Could not import {scene}. {error}") from error
        if existing is None:
            candidate.replace(target)
        else:
            result = existing
        write(receipt, {"obj_sha256": source_hash, "ply_sha256": result})
        return result


def unpack_reference(source, target, expected):
    """Install the bundled PLY only after its original file hash matches."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".ply-", dir=target.parent) as work:
        candidate = Path(work) / "mesh.ply"
        try:
            with lzma.open(source, "rb") as mesh, candidate.open("wb") as output:
                shutil.copyfileobj(mesh, output, length=1024 * 1024)
        except (EOFError, lzma.LZMAError) as error:
            raise ValueError(f"Damaged bundled reference: {source}") from error
        if digest(candidate) != expected:
            raise ValueError(f"SHA-256 mismatch for bundled reference: {source}")
        candidate.replace(target)
    return expected


def prepare_references(cache, scenes, assets, obj_source=None, ply_source=None):
    scenes = sorted(set(scenes))
    target = ply_source or cache / "nerf_synthetic_GT"
    verified = {}
    with lock(cache / ".synthetic-reference.lock"):
        source = obj_source
        if source is None:
            if ply_source is None:
                candidates = (cache / "nerf_synthetic_OBJ", cache / "nerf_synthetic_reference_obj.zip")
                source = next((p for p in candidates if p.exists()), None)
            for scene in scenes:
                path = target / scene / "mesh.ply"
                bundled = ROOT / "assets/nerf_synthetic_GT" / scene / "mesh.ply.xz"
                use_bundle = ply_source is None and bundled.is_file()
                if path.is_file():
                    try:
                        verified[scene] = verify_mesh(path, scene, assets)
                        continue
                    except ValueError:
                        if ply_source is not None or (source is None and not use_bundle and "nerf_synthetic_reference_sources" not in assets):
                            raise
                if use_bundle:
                    verified[scene] = unpack_reference(bundled, path, assets["nerf_synthetic_gt_sha256"][scene])
            scenes = [s for s in scenes if s not in verified]
            if not scenes:
                return target, verified
        if source is None and ply_source is None and "nerf_synthetic_reference_sources" in assets:
            install_public(cache, target, scenes, assets, verified)
            return target, verified
        if source is None or not source.exists():
            raise ValueError(f"Missing NeRF-Synthetic reference for {scenes[0]}. Supply --synthetic-obj or --synthetic-gt. See DATASETS.md.")
        is_zip = source.is_file() and source.suffix.lower() == ".zip"
        known_scenes = assets["nerf_synthetic_gt_sha256"].keys()
        try:
            with (ZipFile(source) if is_zip else nullcontext()) as archive:
                if archive is not None:
                    chosen = scene_sources(archive.namelist(), scenes, known_scenes, allow_missing=obj_source is None)
                elif source.is_dir():
                    names = (p.relative_to(source.parent).as_posix() for p in source.rglob("*") if p.is_file())
                    selected = scene_sources(names, scenes, known_scenes, allow_missing=obj_source is None)
                    chosen = {s: source.parent / n for s, n in selected.items()}
                elif source.suffix.lower() == ".obj" and len(scenes) == 1:
                    chosen = {scenes[0]: source}
                else:
                    raise ValueError("Use an OBJ directory, ZIP archive, or one OBJ with --scene.")
                for scene, name in chosen.items():
                    with (archive.open(name) if archive is not None else name.open("rb")) as stream:
                        verified[scene] = import_scene(stream, target / scene / "mesh.ply", scene, assets)
        except BadZipFile as error:
            raise ValueError(f"Invalid OBJ ZIP archive: {source.name}") from error
        missing = [scene for scene in scenes if scene not in verified]
        if missing:
            install_public(cache, target, missing, assets, verified)
    return target, verified


def install_public(cache, target, scenes, assets, verified):
    sources = assets.get("nerf_synthetic_reference_sources")
    if not sources:
        raise ValueError(f"Missing NeRF-Synthetic reference for {scenes[0]}. Supply --synthetic-gt or --synthetic-obj.")
    candidates = public_candidates(cache, scenes, sources)
    try:
        for scene, candidate in candidates:
            actual = verify_mesh(candidate, scene, assets)
            destination = target / scene / "mesh.ply"
            destination.parent.mkdir(parents=True, exist_ok=True)
            candidate.replace(destination)
            verified[scene] = actual
    finally:
        candidates.close()


def main():
    parser = argparse.ArgumentParser(description="Convert one OBJ to a PLY with the original polygon faces.")
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".obj-", dir=args.output.parent) as work:
            candidate = Path(work) / "mesh.ply"
            with args.source.open("rb") as source:
                obj_to_ply(source, candidate, keep_polygons=True)
            try:
                os.link(candidate, args.output)
            except FileExistsError:
                if digest(candidate) != digest(args.output):
                    raise ValueError(f"Output already exists with different contents: {args.output}") from None
        print(args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
