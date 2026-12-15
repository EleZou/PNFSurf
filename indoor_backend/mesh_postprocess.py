"""Connected-component filtering and repair for indoor TSDF meshes."""
from mesh_pipeline.repair import repair_file, repair_mesh
from indoor_backend.suite.repaired_metrics import indoor_component_limit


def post_process_mesh(mesh, cluster_to_keep=None):
    import numpy as np

    limit = indoor_component_limit() if cluster_to_keep is None else int(cluster_to_keep)
    if limit < 1:
        raise ValueError("The indoor component count must be positive")
    if not len(mesh.triangles):
        raise ValueError("TSDF extraction produced an empty mesh")

    labels, counts, _ = mesh.cluster_connected_triangles()
    sizes = np.asarray(counts, dtype=np.int64)
    # The existing fragment threshold keeps at least the largest component on small meshes.
    minimum_faces = min(50, sizes.max())
    eligible = np.flatnonzero(sizes >= minimum_faces)
    order = np.argsort(-sizes[eligible], kind="stable")
    keep = np.zeros(len(sizes), dtype=bool)
    keep[eligible[order[:limit]]] = True
    mesh.remove_triangles_by_mask(~keep[np.asarray(labels)])
    mesh.remove_unreferenced_vertices()
    mesh.remove_degenerate_triangles()
    return mesh
