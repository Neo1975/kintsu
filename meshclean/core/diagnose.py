"""Controlli essenziali. La diagnosi completa arriva con la fase M1."""

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def signed_volume(mesh: trimesh.Trimesh) -> float:
    a, b, c = (np.asarray(mesh.vertices)[mesh.faces[:, i]] for i in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)


def check(mesh: trimesh.Trimesh) -> dict:
    """Spigoli di bordo e non-manifold, componenti connesse, area, volume."""
    faces = np.asarray(mesh.faces, dtype=np.int64)
    n = len(mesh.vertices)
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    keys = edges.min(axis=1) * n + edges.max(axis=1)
    keys.sort()
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    counts = np.diff(np.r_[starts, len(keys)])

    unique = keys[starts]
    graph = coo_matrix((np.ones(len(unique), dtype=np.int8), (unique // n, unique % n)), shape=(n, n))
    labels = connected_components(graph, directed=False)[1]
    used = np.bincount(faces.ravel(), minlength=n) > 0
    boundary = int((counts == 1).sum())
    return {
        "vertices": n,
        "triangles": len(faces),
        "boundary_edges": boundary,
        "non_manifold_edges": int((counts > 2).sum()),
        "closed": boundary == 0,
        "components": int(np.count_nonzero(np.bincount(labels[faces[:, 0]]))),
        "area_mm2": float(mesh.area),
        "volume_mm3": signed_volume(mesh),
        "size_mm": [float(x) for x in np.ptp(np.asarray(mesh.vertices)[used], axis=0)],
    }
