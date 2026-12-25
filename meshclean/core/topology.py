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


def sums(index: np.ndarray, values: np.ndarray, size: int) -> np.ndarray:
    """Somma le righe di values che hanno lo stesso indice."""
    values = np.asarray(values, dtype=np.float64)
    return np.column_stack([np.bincount(index, weights=column, minlength=size) for column in values.reshape(len(index), -1).T])


def label_graph(pairs: np.ndarray, n: int) -> tuple[int, np.ndarray]:
    """Componenti connesse di un grafo di n nodi, dati gli archi."""
    graph = coo_matrix((np.ones(len(pairs), dtype=np.int32), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    return connected_components(graph, directed=False)


def corner_fans(edges: Edges) -> tuple[int, np.ndarray]:
    """Ventaglio di ogni angolo di faccia: le facce attorno a un vertice unite da spigoli.

    Un vertice con più ventagli è strozzato, cioè due punte di superficie si toccano solo lì.
    """
    n = 3 * edges.n_faces  # un nodo per angolo: il mezzo spigolo h parte dall'angolo h
    same_edge = np.ones(n, dtype=bool)
    same_edge[edges.starts] = False
    second = np.flatnonzero(same_edge)
    left, right = edges.order[second - 1], edges.order[second]

    def corner(half, at_low):
        return np.where(edges.forward[half] == at_low, half, (half + edges.n_faces) % n)

    pairs = np.concatenate([np.column_stack([corner(left, end), corner(right, end)]) for end in (True, False)])
    return label_graph(pairs, n)


def count_fans(faces: np.ndarray, edges: Edges, n_vertices: int) -> np.ndarray:
    """Numero di ventagli di ogni vertice."""
    count, labels = corner_fans(edges)
    vertex = np.empty(count, dtype=np.int64)
    vertex[labels] = np.asarray(faces).T.ravel()
    return np.bincount(vertex, minlength=n_vertices)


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


def vertex_sum(values: np.ndarray, faces: np.ndarray, n: int) -> np.ndarray:
    """Somma su ogni vertice i vettori delle facce che lo toccano."""
    corners = faces.ravel()
    return np.column_stack([np.bincount(corners, weights=np.repeat(values[:, axis], 3), minlength=n) for axis in range(3)])
