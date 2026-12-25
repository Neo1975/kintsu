"""Superficie a quad e operazioni di base su di essa."""

from dataclasses import dataclass

import numpy as np
import trimesh

from .deviation import build_tree
from .diagnose import self_intersections
from .fill import unit
from .topology import build_edges, compact, sums


@dataclass
class QuadMesh:
    vertices: np.ndarray
    quads: np.ndarray

    def triangles(self) -> trimesh.Trimesh:
        """La stessa superficie a triangoli: i triangoli i e i + Q sono il quad i."""
        return trimesh.Trimesh(self.vertices, split(self.quads), process=False)

    def rounded(self) -> "QuadMesh":
        """Con le coordinate a 32 bit, come nel file scritto: dove due pareti quasi si toccano può nascere un incrocio."""
        return QuadMesh(self.vertices.astype(np.float32).astype(np.float64), self.quads)

    def normals(self) -> np.ndarray:
        """Normali dei vertici."""
        a, b, c, d = (self.vertices[self.quads[:, corner]] for corner in range(4))
        return unit(sums(self.quads.ravel(), np.repeat(np.cross(c - a, d - b), 4, axis=0), len(self.vertices)))


class Links:
    """Vertici uniti da un lato: ogni lato compare nei due versi, una volta per ognuna delle sue facce."""

    def __init__(self, base: QuadMesh):
        pairs = np.concatenate([base.quads[:, [corner, (corner + 1) % 4]] for corner in range(4)])
        self.near, self.far = np.concatenate([pairs, pairs[:, ::-1]]).T
        self.size = len(base.vertices)
        self.degree = np.maximum(np.bincount(self.near, minlength=self.size), 1)[:, None]

    def average(self, values: np.ndarray) -> np.ndarray:
        """Per ogni vertice, la media dei valori di quelli a cui è unito."""
        return sums(self.near, values[self.far], self.size) / self.degree

    def sides(self, vertices: np.ndarray) -> np.ndarray:
        """Lunghezza media dei lati di ogni vertice."""
        lengths = np.linalg.norm(vertices[self.near] - vertices[self.far], axis=1)
        return np.bincount(self.near, weights=lengths, minlength=self.size) / self.degree[:, 0]


def split(quads: np.ndarray) -> np.ndarray:
    return np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])


def subdivide(base: QuadMesh) -> QuadMesh:
    """Divide ogni quad in quattro, senza cambiare la superficie. I vertici di prima restano ai primi posti."""
    vertices, quads = base.vertices, base.quads
    sides = np.sort(np.concatenate([quads[:, [corner, (corner + 1) % 4]] for corner in range(4)]), axis=1)
    ends, middle = np.unique(sides, axis=0, return_inverse=True)
    middle = len(vertices) + middle.reshape(4, -1)
    center = len(vertices) + len(ends) + np.arange(len(quads))
    smaller = [np.column_stack([quads[:, corner], middle[corner], center, middle[corner - 1]]) for corner in range(4)]
    # Un quad non è piano: è piegato lungo la diagonale di split, e il centro deve stare lì.
    return QuadMesh(np.vstack([vertices, vertices[ends].mean(axis=1), vertices[quads[:, [0, 2]]].mean(axis=1)]), np.concatenate(smaller))


def crossed_quads(base: QuadMesh, near: np.ndarray | None = None) -> np.ndarray:
    """Quad attraversati da altri. near: quad attorno a cui guardare, se il resto è già a posto."""
    quads = base.quads
    if near is not None:
        # Due quad che si attraversano hanno i centri più vicini della loro diagonale maggiore.
        corners = base.vertices[quads]
        centers = corners.mean(axis=1)
        radius = 2 * np.sqrt(((corners - centers[:, None]) ** 2).sum(axis=2).max())
        cells = np.unique(np.floor(centers[near] / radius).astype(np.int64), axis=0)
        reached = (cells[:, None] + np.indices((3, 3, 3)).reshape(3, -1).T - 1).reshape(-1, 3)
        near = np.flatnonzero(in_cells(np.floor(centers / radius).astype(np.int64), reached))
        quads = quads[near]
    vertices, faces = compact(base.vertices, split(quads))
    faces = np.ascontiguousarray(faces)
    found = self_intersections(vertices, faces, build_edges(faces, len(vertices)), build_tree(vertices, faces))
    crossed = np.unique(found["crossed_faces"] % len(quads))
    return crossed if near is None else near[crossed]


def in_cells(cells: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """Quali righe di cells, a tre colonne intere, compaiono in wanted."""
    low = cells.min(axis=0) - 1
    size = cells.max(axis=0) - low + 2
    wanted = wanted[((wanted >= low) & (wanted < low + size)).all(axis=1)]
    flat = lambda places: np.ravel_multi_index((places - low).T, size)
    return np.isin(flat(cells), flat(wanted))
