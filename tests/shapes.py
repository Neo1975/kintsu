"""Forme sintetiche con fori noti, costruite da una funzione distanza."""

import numpy as np
import openvdb as vdb
import trimesh
from scipy.ndimage import gaussian_filter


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


def relief_plate(top=None, bottom=None, size=(40, 30, 4), step=0.25):
    """Lastra appoggiata a quota zero. top e bottom ricevono x e y e danno il rilievo da aggiungere alle due facce."""
    x, y = np.meshgrid(*(np.arange(0, side + step / 2, step) for side in size[:2]))
    rows, columns = x.shape
    node = np.arange(x.size).reshape(x.shape)
    a, b, c, d = (part.ravel() for part in (node[:-1, :-1], node[:-1, 1:], node[1:, 1:], node[1:, :-1]))
    upper = np.concatenate([np.column_stack([a, b, c]), np.column_stack([a, c, d])])
    edge = np.concatenate([node[0, :-1], node[:-1, -1], node[-1, :0:-1], node[:0:-1, 0]])
    after = np.roll(edge, -1)
    count = rows * columns
    walls = np.concatenate([np.column_stack([edge + count, after + count, after]), np.column_stack([edge + count, after, edge])])
    heights = [level + (relief(x, y) if relief else 0 * x) for level, relief in ((size[2], top), (0, bottom))]
    points = np.concatenate([np.column_stack([x.ravel(), y.ravel(), z.ravel()]) for z in heights])
    return trimesh.Trimesh(points, np.concatenate([upper, upper[:, ::-1] + count, walls]), process=False)


def ball_with_handles(voxel=0.12):
    """Sfera con un ponte da 0,6 mm, un tunnel curvo da 0,7 mm e un anello interrotto per 0,1 mm.

    I fori sono due, il tunnel e il ponte: l'anello ne diventa uno solo se la fessura si fonde.
    """
    def distance(x, y, z):
        ball = np.sqrt(x * x + y * y + z * z) - 8
        bridge = np.sqrt((np.hypot(x - 8, z) - 4) ** 2 + y * y) - 0.3
        tunnel = np.sqrt((np.hypot(x + 8, y) - 5) ** 2 + (z - 1) ** 2) - 0.35
        ring = np.sqrt((np.hypot(y, z - 9) - 3) ** 2 + x * x) - 0.6
        ring = np.maximum(ring, -np.maximum(abs(y) - 0.05, 9 - z))
        return np.maximum(np.minimum(np.minimum(ball, bridge), ring), -tunnel)

    return from_distance(distance, [-9] * 3, [13, 9, 13], voxel)


def moebius_strip(steps=40):
    """Nastro di Moebius: ha un solo bordo e nessun lato, quindi non si può chiudere in un solido."""
    angle = np.linspace(0, 2 * np.pi, steps, endpoint=False)
    rows = [np.column_stack([(10 + w * np.cos(angle / 2)) * np.cos(angle), (10 + w * np.cos(angle / 2)) * np.sin(angle),
                             w * np.sin(angle / 2)]) for w in (-2, 2)]
    i = np.arange(steps)
    j = i + 1
    # Dopo un giro i due bordi si scambiano.
    low = np.where(j < steps, j, steps)
    high = np.where(j < steps, j + steps, 0)
    faces = np.concatenate([np.column_stack([i, low, high]), np.column_stack([i, high, i + steps])])
    return trimesh.Trimesh(np.concatenate(rows), faces, process=False)


def touching_blocks(angle=1.5, gap=0.2, noise=0.15, seed=7, voxel=0.1):
    """Due lastre accostate lungo x, con la parete ondulata: la seconda è inclinata di angle gradi.

    Per y = 0 distano in media gap mm, poi si allontanano: in mezzo si toccano a tratti.
    """
    random, slope = np.random.default_rng(seed), np.tan(np.radians(angle))

    def distance(x, y, z):
        wave = gaussian_filter(random.normal(size=x.shape[1:]), 0.5 / voxel)
        space = gap + slope * y + noise * wave / wave.std()
        x, y, z = x + 0.031, y + 0.017, z + 0.023  # pareti esattamente sulla griglia darebbero vertici doppi
        outside = np.maximum(np.maximum(-y, y - 10), abs(z) - 4)
        first = np.maximum(outside, np.maximum(x, -2 - x))
        second = np.maximum(outside, np.maximum(space - x, x - 2 - gap - slope * y))
        return np.minimum(first, second)

    return from_distance(distance, [-2, 0, -4], [3, 10, 4], voxel)
