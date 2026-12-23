"""Struttura di spigoli e componenti, comune a normalizzazione e diagnosi."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


@dataclass
class Edges:
    """Spigoli unici. I mezzi spigoli i, i + F e i + 2F appartengono alla faccia i."""

    ends: np.ndarray  # (E, 2) indici dei vertici, il minore per primo
    counts: np.ndarray  # facce su ogni spigolo
    starts: np.ndarray  # inizio di ogni spigolo in order
    order: np.ndarray  # mezzi spigoli, raggruppati per spigolo
    forward: np.ndarray  # per mezzo spigolo: percorso dal vertice minore al maggiore
    n_faces: int

    def faces_of(self, selected: np.ndarray, slot: int) -> np.ndarray:
        """Faccia numero slot (da 0) di ognuno degli spigoli selezionati."""
        return self.order[self.starts[selected] + slot] % self.n_faces


def build_edges(faces: np.ndarray, n_vertices: int) -> Edges:
    faces = np.asarray(faces, dtype=np.int64)
    a = faces.T.ravel()
    b = faces[:, [1, 2, 0]].T.ravel()
    keys = np.minimum(a, b) * n_vertices + np.maximum(a, b)
    order = np.argsort(keys, kind="stable")
    keys = keys[order]
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    unique = keys[starts]
    return Edges(
        ends=np.column_stack([unique // n_vertices, unique % n_vertices]),
        counts=np.diff(np.r_[starts, len(keys)]),
        starts=starts,
        order=order,
        forward=a < b,
        n_faces=len(faces),
    )


def label_graph(pairs: np.ndarray, n: int) -> tuple[int, np.ndarray]:
    """Componenti connesse di un grafo di n nodi, dati gli archi."""
    graph = coo_matrix((np.ones(len(pairs), dtype=np.int32), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    return connected_components(graph, directed=False)


def compact(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Elimina i vertici che nessuna faccia usa."""
    used = np.zeros(len(vertices), dtype=bool)
    used[faces] = True
    if used.all():
        return vertices, faces
    return vertices[used], (np.cumsum(used) - 1)[faces]


def cross_products(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Normale di ogni faccia, lunga il doppio dell'area."""
    a, b, c = (vertices[faces[:, i]] for i in range(3))
    return np.cross(b - a, c - a)
