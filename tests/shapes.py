"""Forme sintetiche con fori noti, costruite da una funzione distanza."""

import numpy as np
import openvdb as vdb
import trimesh


def from_distance(function, low, high, voxel):
    """Superficie a distanza zero, su una griglia che copre la scatola low-high."""
    axes = [np.arange(a - 3 * voxel, b + 3 * voxel, voxel) for a, b in zip(low, high)]
    values = np.clip(function(*np.meshgrid(*axes, indexing="ij")), -3 * voxel, 3 * voxel).astype(np.float32)
    grid = vdb.FloatGrid(3 * voxel)
    grid.copyFromArray(values)
    grid.gridClass = vdb.GridClass.LEVEL_SET  # da qui dipende il verso delle facce
    points, triangles, quads = grid.convertToPolygons()
    faces = np.concatenate([triangles, quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]]).astype(np.int64)[:, ::-1]
    return trimesh.Trimesh(points * voxel + [a[0] for a in axes], faces, process=False)


def drilled_plate(holes, size=(30, 12, 3), voxel=0.1):
    """Lastra con fori verticali: elenco di (x, y, diametro)."""
    half = np.array(size) / 2

    def distance(x, y, z):
        solid = np.max([abs(x) - half[0], abs(y) - half[1], abs(z) - half[2]], axis=0)
        for cx, cy, diameter in holes:
            solid = np.maximum(solid, diameter / 2 - np.hypot(x - cx, y - cy))
        return solid

    return from_distance(distance, -half, half, voxel)
