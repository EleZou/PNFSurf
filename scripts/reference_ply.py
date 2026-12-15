"""Binary PLY layout of the NeRF-Synthetic evaluation meshes."""

import struct

VERTEX = struct.Struct("<3f")
FACE = struct.Struct("<B3i")


def ply_header(vertices, faces, count_type="uchar"):
    comment = "https://github.com/mikedh/trimesh" if count_type == "uchar" else "Wavefront OBJ geometry"
    return (f"ply\nformat binary_little_endian 1.0\ncomment {comment}\n"
            f"element vertex {vertices}\nproperty float x\nproperty float y\nproperty float z\n"
            f"element face {faces}\nproperty list {count_type} int vertex_indices\nend_header\n").encode("ascii")
