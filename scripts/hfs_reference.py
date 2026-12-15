"""Read the pinned HFS Blender OBJ exports in evaluation triangle order."""

from array import array
import shutil

from scripts.reference_ply import FACE, VERTEX, ply_header


def material_triangles(polygons):
    """Tessellate faces in the order used by the reference OBJ importer."""
    sizes, corners, layouts = polygons
    all_quads = len(layouts) == 1 and min(sizes) == max(sizes) == 4
    index = 0
    for size in sizes:
        a, b, c = corners[index:index + 3]
        yield a, b, c
        if size == 4 and not all_quads:
            yield c, corners[index + 3], a
        elif size > 4:
            for j in range(index + 2, index + size - 1):
                yield a, corners[j], corners[j + 1]
        index += size
    if all_quads:
        for index in range(0, len(corners), 4):
            yield corners[index + 2], corners[index + 3], corners[index]


def has_area(a, b, c):
    x, y, z = (b[i] - a[i] for i in range(3))
    u, v, w = (c[i] - a[i] for i in range(3))
    return y * w != z * v or z * u != x * w or x * v != y * u


def convert_hfs(source, output):
    # HFS supplies absolute OBJ indices and a single material per face.
    positions = []
    groups = {}
    material = b""
    group = None
    for line in source:
        if line.startswith(b"v "):
            xyz = VERTEX.pack(*map(float, line.split()[1:4]))
            positions.append(VERTEX.unpack(xyz))
        elif line.startswith(b"usemtl "):
            material = line.split(None, 1)[1].strip()
            group = groups.get(material)
        elif line.startswith(b"f "):
            if group is None:
                group = groups[material] = (array("H"), array("i"), set())
            tokens = line.split()[1:]
            corners = [int(token.partition(b"/")[0]) - 1 for token in tokens]
            group[0].append(len(corners))
            group[1].extend(corners)
            group[2].add(len(line.replace(b"/", b" ").split()))

    faces_path = output.with_suffix(".faces")
    count = 0
    with faces_path.open("wb") as faces:
        for polygons in reversed(groups.values()):
            for a, b, c in material_triangles(polygons):
                if has_area(positions[a], positions[b], positions[c]):
                    faces.write(FACE.pack(3, a, b, c))
                    count += 1
    with output.open("wb") as dest, faces_path.open("rb") as faces:
        dest.write(ply_header(len(positions), count))
        for xyz in positions:
            dest.write(VERTEX.pack(*xyz))
        shutil.copyfileobj(faces, dest)
