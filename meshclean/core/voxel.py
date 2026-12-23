"""Voxel remesh con OpenVDB: mesh -> level set -> quad -> triangoli."""

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .errors import MeshcleanError

try:
    import openvdb as vdb
except ImportError:  # nome usato dalle versioni vecchie
    import pyopenvdb as vdb

# Sotto questa frazione dell'area iniziale la superficie si considera sparita.
MIN_AREA_RATIO = 0.1
HALF_WIDTH = 3.0  # semilarghezza della banda del level set, in voxel


def estimate_triangles(area_mm2: float, voxel_mm: float) -> int:
    return int(2 * area_mm2 / voxel_mm**2)


def voxel_for_triangles(area_mm2: float, triangles: int) -> float:
    return float(np.sqrt(2 * area_mm2 / triangles))


def remove_specks(mesh: trimesh.Trimesh, voxel_mm: float) -> tuple[trimesh.Trimesh, int]:
    """Toglie i granelli: componenti entro 2 voxel per lato, tranne la più grande.

    Nascono da singoli nodi della griglia con il segno sbagliato, sia come frammenti
    staccati sia come minuscole cavità. Un nodo isolato non può superare i 2 voxel.
    """
    vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    n = len(vertices)
    rows, cols = faces[:, [0, 1]].ravel(), faces[:, [1, 2]].ravel()
    graph = coo_matrix((np.ones(len(rows), dtype=np.int32), (rows, cols)), shape=(n, n))
    count, labels = connected_components(graph, directed=False)
    if count == 1:
        return mesh, 0
    low, high = np.full((count, 3), np.inf), np.full((count, 3), -np.inf)
    np.minimum.at(low, labels, vertices)
    np.maximum.at(high, labels, vertices)
    extent = (high - low).max(axis=1)
    keep = extent > 2 * voxel_mm
    keep[np.argmax(extent)] = True
    kept_vertices = keep[labels]
    index = np.cumsum(kept_vertices) - 1
    faces = index[faces[kept_vertices[faces[:, 0]]]]
    return trimesh.Trimesh(vertices[kept_vertices], faces, process=False), int((~keep).sum())


def voxel_remesh(mesh: trimesh.Trimesh, voxel_mm: float) -> tuple[trimesh.Trimesh, dict]:
    """Ricostruisce la superficie. La mesh di partenza deve essere chiusa.

    Se è aperta OpenVDB non trova un interno: la superficie sparisce e restano solo
    briciole ad area nulla, che però risultano chiuse e manifold.
    """
    grid = vdb.FloatGrid.createLevelSetFromPolygons(
        np.ascontiguousarray(mesh.vertices, dtype=np.float32),
        triangles=np.ascontiguousarray(mesh.faces, dtype=np.uint32),
        transform=vdb.createLinearTransform(voxelSize=voxel_mm),
        halfWidth=HALF_WIDTH,
    )
    points, triangles, quads = grid.convertToPolygons()
    # OpenVDB orienta le facce verso l'interno: si inverte l'ordine dei vertici.
    quads = quads[:, ::-1].astype(np.int64)
    triangles = triangles[:, ::-1].astype(np.int64)
    # Ogni quad si divide lungo la diagonale più corta.
    a, b, c, d = (points[quads[:, i]] for i in range(4))
    split_ac = ((a - c) ** 2).sum(axis=1) <= ((b - d) ** 2).sum(axis=1)
    faces = np.concatenate([
        triangles,
        np.where(split_ac[:, None], quads[:, [0, 1, 2]], quads[:, [0, 1, 3]]),
        np.where(split_ac[:, None], quads[:, [0, 2, 3]], quads[:, [1, 2, 3]]),
    ])
    result = trimesh.Trimesh(points, faces, process=False)
    if len(faces) == 0 or result.area < MIN_AREA_RATIO * mesh.area:
        raise MeshcleanError(
            "Il voxel remesh ha fatto sparire la superficie. Di solito significa che la mesh è aperta "
            "(vedi gli spigoli di bordo) oppure più sottile del voxel. Nessun file scritto."
        )
    result, specks = remove_specks(result, voxel_mm)
    metrics = {"voxel_mm": voxel_mm, "specks_removed": specks, "active_voxels": int(grid.activeVoxelCount()), "quads": len(quads)}
    return result, metrics
