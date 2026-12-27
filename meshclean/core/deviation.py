"""Scostamento tra due superfici, nei due versi, su punti distribuiti sull'area."""

from functools import cached_property

import igl
import numpy as np
import trimesh

from .diagnose import as_arrays
from .topology import cross_products

SAMPLES = 200_000
# Distanza dalla superficie a cui si guarda se un punto è coperto da altro materiale.
OUTSIDE_OFFSET = 1e-5


def sample(vertices: np.ndarray, faces: np.ndarray, count: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Punti distribuiti sull'area e indice della loro faccia. A parità di mesh sono sempre gli stessi."""
    count = count or SAMPLES
    weights = np.linalg.norm(cross_products(vertices, faces), axis=1)
    random = np.random.default_rng(0)
    cumulative = np.cumsum(weights)
    # Un punto per ogni fetta uguale di area: copre meglio di punti del tutto casuali.
    slices = (np.arange(count) + random.random(count)) / count
    picked = np.minimum(np.searchsorted(cumulative, slices * cumulative[-1], side="right"), len(faces) - 1)
    u, v = random.random((2, count))
    outside = u + v > 1
    u[outside], v[outside] = 1 - u[outside], 1 - v[outside]
    a, b, c = (vertices[faces[picked, i]] for i in range(3))
    return a + u[:, None] * (b - a) + v[:, None] * (c - a), picked


def distances(points: np.ndarray, vertices: np.ndarray, faces: np.ndarray, tree: igl.AABB) -> np.ndarray:
    return np.sqrt(np.maximum(np.asarray(tree.squared_distance(vertices, faces, points)[0]).ravel(), 0))


def build_tree(vertices: np.ndarray, faces: np.ndarray) -> igl.AABB:
    tree = igl.AABB()
    tree.init(vertices, faces)
    return tree


class Reference:
    """Superficie originale: punti e albero si preparano una volta e servono a tutti i tentativi."""

    def __init__(self, mesh: trimesh.Trimesh, only_outside: bool = False):
        """only_outside esclude le parti coperte da altro materiale."""
        self.vertices, self.faces = as_arrays(mesh)
        self.tree = build_tree(self.vertices, self.faces)
        self.points, picked = sample(self.vertices, self.faces)
        if only_outside:
            normals = cross_products(self.vertices, self.faces)[picked]
            normals /= np.maximum(np.linalg.norm(normals, axis=1), np.finfo(float).tiny)[:, None]
            offset = OUTSIDE_OFFSET * np.linalg.norm(np.ptp(self.vertices, axis=0))
            covered = np.asarray(igl.fast_winding_number(self.vertices, self.faces, self.points + offset * normals)) > 0.5
            if not covered.all():
                self.points = self.points[~covered]

    @cached_property
    def normals(self) -> np.ndarray:
        """Normali delle facce, di lunghezza 1."""
        normals = cross_products(self.vertices, self.faces)
        return normals / np.maximum(np.linalg.norm(normals, axis=1), np.finfo(float).tiny)[:, None]

    def nearest(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per ogni punto: distanza dalla superficie, faccia più vicina e punto più vicino."""
        if not len(points):
            return np.zeros(0), np.zeros(0, dtype=np.int64), np.zeros((0, 3))
        squared, found, closest = self.tree.squared_distance(self.vertices, self.faces, np.ascontiguousarray(points))
        return np.sqrt(np.maximum(np.asarray(squared).ravel(), 0)), np.asarray(found).ravel(), np.asarray(closest).reshape(-1, 3)

    def compare(self, mesh: trimesh.Trimesh) -> dict:
        return self.locate(mesh, np.inf)[0]

    def locate(self, mesh: trimesh.Trimesh, limit_mm: float) -> tuple[dict, np.ndarray]:
        """Scostamento, e i punti che superano limit_mm."""
        vertices, faces = as_arrays(mesh)
        points, _ = sample(vertices, faces)
        there = distances(self.points, vertices, faces, build_tree(vertices, faces))
        back = distances(points, self.vertices, self.faces, self.tree)
        top = self.points[there.argmax()] if there.max() >= back.max() else points[back.argmax()]
        percentiles = [float(np.percentile(values, 99)) for values in (there, back)]
        deviation = {
            "p99_mm": max(percentiles),
            "original_to_result_p99_mm": percentiles[0],
            "result_to_original_p99_mm": percentiles[1],
            "mean_mm": float(max(there.mean(), back.mean())),
            "max_mm": float(max(there.max(), back.max())),
            "max_at_mm": top.tolist(),
        }
        return deviation, np.concatenate([self.points[there > limit_mm], points[back > limit_mm]])
