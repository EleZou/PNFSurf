"""Run inside the pinned Blender build to export evaluated geometry in world coordinates."""

from pathlib import Path
import sys

import bpy
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.reference_ply import ply_header


def export_mesh(output):
    vertices = []
    faces = []
    offset = 0
    for instance in bpy.context.evaluated_depsgraph_get().object_instances:
        obj = instance.object
        if obj.type != "MESH":
            continue
        mesh = obj.data
        mesh.calc_loop_triangles()
        if not mesh.loop_triangles:
            continue
        local = np.empty(3 * len(mesh.vertices), dtype=np.float32)
        mesh.vertices.foreach_get("co", local)
        matrix = np.asarray(instance.matrix_world, dtype=np.float64)
        world = (local.reshape(-1, 3).astype(np.float64) @ matrix[:3, :3].T + matrix[:3, 3]).astype("<f4")
        indices = np.empty(3 * len(mesh.loop_triangles), dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", indices)
        triangles = indices.reshape(-1, 3)
        a, b, c = (world[triangles[:, i]].astype(np.float64) for i in range(3))
        keep = np.any(np.cross(b - a, c - a) != 0, axis=1)
        vertices.append(world)
        faces.append(triangles[keep] + offset)
        offset += len(world)
    with output.open("wb") as stream:
        stream.write(ply_header(offset, sum(map(len, faces))))
        for block in vertices:
            stream.write(block.tobytes())
        for block in faces:
            records = np.empty(len(block), dtype=[("size", "u1"), ("indices", "<i4", 3)])
            records["size"] = 3
            records["indices"] = block
            stream.write(records.tobytes())


if __name__ == "__main__":
    export_mesh(Path(sys.argv[sys.argv.index("--") + 1]))
