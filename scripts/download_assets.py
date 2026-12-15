"""Fetch the data and weights used by the PNFSurf reproduction commands."""

import io
import shutil
import subprocess
import tarfile
from http.client import IncompleteRead
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile

from scripts.common import digest, lock, require


def checked(path, *hashes):
    value = digest(require(path))
    if value not in hashes:
        raise ValueError(f"SHA-256 mismatch for {path}. See Data in README.md for the supported files.")
    return value


def download(target, asset, urls, local_flag):
    """Resume the download and move it into the cache after verification."""
    if target.is_file():
        checked(target, asset["sha256"])
        return target
    curl = shutil.which("curl")
    if not curl:
        raise ValueError(f"Install curl or supply the local input with --{local_flag}.")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f".{target.name}.part")
    size = asset["bytes"]
    for url in urls:
        if partial.exists() and partial.stat().st_size > size:
            partial.unlink()
        if not partial.exists() or partial.stat().st_size < size:
            print(f"Downloading {target.name} from {urlsplit(url).hostname}", flush=True)
            command = [curl, "--fail", "--location", "--silent", "--show-error",
                       "--retry", "2", "--connect-timeout", "10",
                       "--speed-limit", "1024", "--speed-time", "60",
                       "--continue-at", "-", "--output", partial, "--", url]
            status = subprocess.run(command).returncode
            if status in (33, 36) and partial.is_file() and partial.stat().st_size:
                partial.unlink()
                subprocess.run(command)
        if partial.is_file() and partial.stat().st_size == size:
            if digest(partial) == asset["sha256"]:
                partial.replace(target)
                return target
            partial.unlink()
        elif partial.is_file() and partial.stat().st_size > size:
            partial.unlink()
    raise ValueError(f"Could not download and verify {target.name}. Retry or use --{local_flag}.")


class HttpZipReader(io.RawIOBase):
    """Seekable reader for the official DTU archives, which support byte ranges."""

    def __init__(self, url, size):
        super().__init__()
        self.url = url
        self.size = size
        self.position = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        offset += {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        if offset < 0:
            raise OSError("Invalid ZIP seek")
        self.position = offset
        return offset

    def readinto(self, buffer):
        start = self.position
        length = min(len(buffer), self.size - start)
        if length <= 0:
            return 0
        end = start + length - 1
        expected = f"bytes {start}-{end}/{self.size}"
        request = Request(self.url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
        last_error = None
        for _ in range(3):
            try:
                with urlopen(request, timeout=30) as response:
                    if response.status != 206 or response.headers.get("Content-Range") != expected:
                        raise OSError(f"Server did not return the requested byte range {expected}")
                    data = response.read(length)
                if len(data) != length:
                    raise OSError("Incomplete ZIP byte range")
                buffer[:length] = data
                self.position += length
                return length
            except (OSError, IncompleteRead) as exc:
                last_error = exc
        raise OSError(f"Could not read {expected} from {self.url}") from last_error


def extract_member(archive, asset, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.part")
    try:
        with archive.open(asset["member"]) as source, temporary.open("wb") as output:
            shutil.copyfileobj(source, output, length=1024 * 1024)
        checked(temporary, asset["sha256"])
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def dtu_training(cache, local_archive, assets):
    archive = assets["dtu_training"]
    root = cache / "DTU_2dgs"
    marker = root / ".archive.sha256"
    with lock(cache / ".dtu-training.lock"):
        if marker.is_file() and marker.read_text().strip() == archive["sha256"]:
            if local_archive:
                checked(local_archive, archive["sha256"])
            return root
        if root.exists():
            raise ValueError(f"Found an existing DTU directory at {root}. Pass it with --dtu-data or use a new --data-dir.")
        filename = local_archive or download(cache / "downloads/dtu.tar.gz", archive, archive["urls"], "dtu-archive")
        if local_archive:
            checked(filename, archive["sha256"])
        print("Extracting the calibrated DTU scenes", flush=True)
        with TemporaryDirectory(prefix=".dtu-", dir=cache) as tmp:
            staging = Path(tmp) / "DTU_2dgs"
            scenes = archive["scenes"]
            with tarfile.open(filename, "r|gz") as data:
                for member in data:
                    parts = PurePosixPath(member.name).parts
                    if len(parts) < 3 or parts[0] != "DTU" or parts[1] not in scenes:
                        continue
                    scene, relative = parts[1], parts[2:]
                    if relative[0] == "images":
                        wanted = len(relative) == 2 and relative[-1].endswith(".png")
                    elif relative[:2] == ("sparse", "0"):
                        wanted = len(relative) == 3 and relative[-1] in {
                            "cameras.bin", "images.bin", "cameras.txt", "images.txt"}
                    else:
                        wanted = relative == ("cameras.npz",)
                    if not wanted:
                        continue
                    if not member.isfile() or ".." in relative:
                        raise ValueError(f"Invalid DTU archive entry {member.name}")
                    target = staging.joinpath(scene, *relative)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with data.extractfile(member) as source, target.open("wb") as output:
                        shutil.copyfileobj(source, output, length=1024 * 1024)
            for scene, count in scenes.items():
                folder = staging / scene
                require(folder / "cameras.npz")
                if len(list((folder / "images").glob("*.png"))) != count:
                    raise ValueError(f"Incomplete images for {scene}")
                for name in ("cameras.bin", "images.bin"):
                    require(folder / "sparse/0" / name)
            (staging / marker.name).write_text(archive["sha256"] + "\n", encoding="ascii")
            staging.replace(root)
    return root


def dtu_evaluation(cache, scenes, evaluate, assets):
    root = cache / "DTU_eval"
    evaluation = assets["dtu_evaluation"]
    selected = set()
    for scene in scenes:
        scan = int(scene[4:])
        selected.add(f"ObsMask/ObsMask{scan}_10.mat")
        if evaluate:
            selected.update((f"ObsMask/Plane{scan}.mat", f"Points/stl/stl{scan:03d}_total.ply"))
    with lock(cache / ".dtu-evaluation.lock"):
        for name, archive in evaluation.items():
            files = {path: asset for path, asset in archive["files"].items() if path in selected}
            missing = {path: asset for path, asset in files.items() if not (root / path).is_file()}
            if not missing:
                continue
            local = cache / "downloads" / name
            try:
                source = (local.open("rb") if local.is_file()
                          else io.BufferedReader(HttpZipReader(archive["url"], archive["bytes"]), 2 * 1024 * 1024))
                with source, ZipFile(source) as data:
                    for path, asset in sorted(missing.items()):
                        print(f"Retrieving DTU {path}", flush=True)
                        extract_member(data, asset, root / path)
            except (OSError, ValueError, KeyError, BadZipFile) as error:
                raise ValueError(f"Could not retrieve {name}. Retry or use --dtu-eval. {error}") from error
    return root


def hf_urls(endpoint, path):
    endpoint = endpoint.rstrip("/")
    host = urlsplit(endpoint)
    if host.scheme not in {"http", "https"} or not host.hostname:
        raise ValueError("--hf-endpoint must be an HTTP(S) URL.")
    return [f"{base}/{path}" for base in dict.fromkeys((endpoint, "https://hf-mirror.com"))]


def prepare_assets(args, entries, assets):
    """Resolve explicit paths first and fetch the remaining assets for the selected stages."""
    raw = args.prepared is None
    evaluate = args.until == "all"
    cache = args.data_dir
    selected = {}
    verified = {}
    for profile, _, _ in entries:
        selected.setdefault(profile["dataset"], set()).add(profile["scene"])
    synthetic_scenes = selected.get("nerf_synthetic")
    if synthetic_scenes and evaluate:
        from scripts.synthetic_references import prepare_references

        args.synthetic_gt, verified["synthetic_gt"] = prepare_references(
            cache, synthetic_scenes, assets, args.synthetic_obj, args.synthetic_gt)
    if raw:
        if args.da3_model is None:
            root = cache / "models/DA3NESTED-GIANT-LARGE"
            with lock(cache / ".da3.lock"):
                for name, sha256 in assets["da3_files_sha256"].items():
                    path = f"{assets['da3_model']}/resolve/{assets['da3_revision']}/{name}"
                    download(root / name, {"sha256": sha256, "bytes": assets["da3_file_sizes"][name]},
                             hf_urls(args.hf_endpoint, path), "da3-model")
            args.da3_model = root
        else:
            for name, sha256 in assets["da3_files_sha256"].items():
                checked(args.da3_model / name, sha256)
        verified["da3"] = assets["da3_files_sha256"]
    if "dtu" in selected:
        if (raw or evaluate) and args.dtu_data is None:
            args.dtu_data = dtu_training(cache, args.dtu_archive, assets)
        if (raw or evaluate) and args.dtu_eval is None:
            args.dtu_eval = dtu_evaluation(cache, selected["dtu"], evaluate, assets)
    if synthetic_scenes and raw:
        public = assets["nerf_synthetic_public"]
        if args.synthetic_zip is None:
            with lock(cache / ".synthetic-images.lock"):
                args.synthetic_zip = download(cache / "downloads/nerf_synthetic.zip", public,
                                              hf_urls(args.hf_endpoint, public["path"]), "synthetic-zip")
            verified["synthetic_zip"] = public["sha256"]
        else:
            verified["synthetic_zip"] = checked(args.synthetic_zip, assets["nerf_synthetic_zip_sha256"],
                                                 public["sha256"])
    return verified
