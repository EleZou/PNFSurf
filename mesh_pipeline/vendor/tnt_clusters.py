#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import numpy as np

def post_process_mesh(mesh, cluster_to_keep=1, cluster_start=1):
    """Apply the official cluster thresholds in place to the fusion mesh."""
    labels, sizes, _ = mesh.cluster_connected_triangles()
    labels = np.asarray(labels)
    sizes = np.asarray(sizes)
    ordered = np.sort(sizes)
    minimum = max(ordered[-min(cluster_to_keep, len(sizes))], 50)
    maximum = ordered[-min(cluster_start, len(sizes))]
    counts = sizes[labels]
    mesh.remove_triangles_by_mask((counts < minimum) | (counts > maximum))
    mesh.remove_unreferenced_vertices()
    mesh.remove_degenerate_triangles()
    return mesh

