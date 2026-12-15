import hashlib
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

from scripts.common import ROOT
from scripts.download_assets import prepare_assets
from scripts.synthetic_references import ply_header, prepare_references


class SyntheticReferencesTest(unittest.TestCase):
    vertices = b"v 0 0 0\nv 1 0 0\nv 0 1 0\n"
    obj = vertices + b"f 1 2 3\n"

    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.cache = self.root / "cache"
        positions = struct.pack("<9f", 0, 0, 0, 1, 0, 0, 0, 1, 0)
        self.ply = ply_header(3, 1) + positions + struct.pack("<B3i", 3, 0, 1, 2)
        self.checksum = hashlib.sha256(self.ply).hexdigest()
        self.assets = {"nerf_synthetic_gt_sha256": {"chair": self.checksum},
                       "nerf_synthetic_gt_triangles_sha256": {"chair": hashlib.sha256(positions).hexdigest()}}

    def test_evaluated_run_imports_obj_and_checks_an_explicit_replacement(self):
        source = self.root / "chair.obj"
        source.write_bytes(self.obj)
        args = SimpleNamespace(prepared=self.root, until="all", data_dir=self.cache, download_only=False,
                               synthetic_obj=source, synthetic_gt=None)
        profiles = [({"dataset": "nerf_synthetic", "scene": "chair"}, None, None)]
        self.assertEqual(prepare_assets(args, profiles, self.assets)["synthetic_gt"], {"chair": self.checksum})
        published = args.synthetic_gt / "chair/mesh.ply"
        self.assertEqual(published.read_bytes(), self.ply)
        for changed in (self.obj.replace(b"v 1 0 0", b"v 2 0 0"), self.obj.replace(b"1 2 3", b"1 3 2")):
            with self.subTest(changed=changed):
                source.write_bytes(changed)
                with self.assertRaisesRegex(ValueError, "differs from the release reference"):
                    prepare_references(self.cache, ["chair"], self.assets, obj_source=source)
                self.assertEqual(published.read_bytes(), self.ply)

    def test_reindexed_vertices_match_the_ordered_triangles(self):
        source = self.root / "obj" / "chair"
        source.mkdir(parents=True)
        obj = b"v 0 1 0\nv 1 0 0\nv 0 0 0\nf -1 -2 -3\n"
        (source / "mesh.obj").write_bytes(obj)
        target, actual = prepare_references(self.cache, ["chair"], self.assets, obj_source=source.parent)
        self.assertNotEqual(actual["chair"], self.checksum)
        self.assertEqual(prepare_references(self.cache, ["chair"], self.assets, ply_source=target)[1], actual)

    def test_public_source_download_cache_and_verified_repair(self):
        source = self.root / "upstream.obj"
        source.write_bytes(self.obj)
        pin = {"urls": [source.as_uri()], "bytes": len(self.obj), "sha256": hashlib.sha256(self.obj).hexdigest()}
        self.assets["nerf_synthetic_reference_sources"] = {"hfs": {"chair": pin}, "blend_archive": {"members": {}}}
        root, checked = prepare_references(self.cache, ["chair"], self.assets)
        self.assertEqual(checked, {"chair": self.checksum})
        mesh = root / "chair/mesh.ply"
        downloaded = self.cache / "downloads/nerf_synthetic_references/chair_new.obj"
        self.assertEqual(downloaded.read_bytes(), self.obj)
        self.assertEqual(mesh.read_bytes(), self.ply)
        mesh.write_bytes(b"truncated")
        downloaded.write_bytes(b"truncated")
        self.assertEqual(prepare_references(self.cache, ["chair"], self.assets)[1], checked)
        source.unlink()
        downloaded.unlink()
        self.assertEqual(prepare_references(self.cache, ["chair"], self.assets)[1], checked)
        self.assertEqual(mesh.read_bytes(), self.ply)

    def test_cached_zip_recovers_corrupted_output(self):
        self.cache.mkdir()
        with ZipFile(self.cache / "nerf_synthetic_reference_obj.zip", "w") as archive:
            archive.writestr("download/Chair/mesh.obj", self.obj)
            archive.writestr("__MACOSX/Chair/mesh.obj", b"")
        target, _ = prepare_references(self.cache, ["chair"], self.assets)
        published = target / "chair/mesh.ply"
        published.write_bytes(b"incomplete PLY")
        self.assertEqual(prepare_references(self.cache, ["chair"], self.assets)[1], {"chair": self.checksum})
        self.assertEqual(published.read_bytes(), self.ply)

    def test_standalone_conversion_preserves_a_polygon(self):
        source = self.root / "quad.obj"
        output = self.root / "quad.ply"
        source.write_bytes(b"\xef\xbb\xbf" + self.vertices + b"v 1 1 0\nf 1/1 2/2 4/4 3/3\n")
        command = [sys.executable, "-B", "-m", "scripts.synthetic_references", str(source), str(output)]
        subprocess.run(command, cwd=ROOT, check=True, capture_output=True)
        header, body = output.read_bytes().split(b"end_header\n", 1)
        self.assertIn(b"element face 1\nproperty list uint int vertex_indices", header)
        self.assertEqual(struct.unpack_from("<I4i", body, 4 * 12), (4, 0, 1, 3, 2))


if __name__ == "__main__":
    unittest.main()
