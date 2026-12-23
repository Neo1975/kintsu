"""Verso delle facce e gusci: normali concordi e rivolte all'esterno, cavità, gusci interni."""

import igl
import numpy as np

from .topology import Edges, build_edges, cross_products, label_graph

# Distanza dalla superficie a cui si valuta il winding number, come frazione della diagonale.
PROBE_OFFSET = 1e-5


def make_consistent(faces: np.ndarray, edges: Edges) -> tuple[np.ndarray, np.ndarray, int]:
    """Rende concordi le facce vicine. Restituisce facce, guscio di ognuna, gusci non orientabili.

    Un guscio è un gruppo di facce unite da spigoli con esattamente due facce.
    """
    n = len(faces)
    pairs = np.flatnonzero(edges.counts == 2)
    first, second = edges.order[edges.starts[pairs]], edges.order[edges.starts[pairs] + 1]
    # Due facce concordi percorrono lo spigolo comune in versi opposti.
    clash = edges.forward[first] == edges.forward[second]
    first, second = first % n, second % n
    _, shell = label_graph(np.column_stack([first, second]), n)
    if not clash.any():
        return faces, shell, 0
    # Ogni faccia ha due nodi: com'è (i) e rovesciata (i + n). Gli archi uniscono gli stati compatibili.
    other, mirror = second + clash * n, second + ~clash * n
    _, state = label_graph(np.concatenate([np.column_stack([first, other]), np.column_stack([first + n, mirror])]), 2 * n)
    impossible = state[:n] == state[n:]  # per esempio un nastro di Moebius
    flip = (state[:n] > state[n:]) & ~impossible
    # Dei due versi possibili si tiene quello che rovescia meno facce.
    size = np.bincount(shell)
    flip ^= (2 * np.bincount(shell, weights=flip) > size)[shell] & ~impossible
    faces = np.where(flip[:, None], faces[:, ::-1], faces)
    return faces, shell, len(np.unique(shell[impossible]))


def shell_volumes(vertices: np.ndarray, faces: np.ndarray, normals: np.ndarray, shell: np.ndarray) -> np.ndarray:
    """Volume con segno di ogni guscio, riferito al proprio centro per reggere piccoli buchi."""
    count = np.bincount(shell)
    middle = vertices[faces].mean(axis=1)
    center = np.column_stack([np.bincount(shell, weights=middle[:, i]) for i in range(3)]) / count[:, None]
    heights = ((middle - center[shell]) * normals).sum(axis=1)
    return np.bincount(shell, weights=heights) / 6


def probe_front(vertices: np.ndarray, faces: np.ndarray, normals: np.ndarray, shell: np.ndarray) -> np.ndarray:
    """Winding number davanti alle sei facce estreme di ogni guscio: matrice (gusci, 6).

    Vale 0 nel vuoto, 1 dentro un altro solido, -1 se il guscio è rovesciato. Le facce
    estreme servono per i gusci compenetrati, che hanno solo una parte dentro l'altro.
    """
    middle = vertices[faces].mean(axis=1)
    length = np.linalg.norm(normals, axis=1)
    # Le facce ad area nulla non hanno una normale: si scelgono solo se non c'è altro.
    usable = length > 0
    order = np.argsort(shell, kind="stable")
    starts = np.flatnonzero(np.r_[True, np.diff(shell[order]) > 0])
    chosen = []
    for axis in range(3):
        for sign in (1, -1):
            value = np.where(usable, sign * middle[:, axis], -np.inf)
            top = np.maximum.reduceat(value[order], starts)
            hits = np.flatnonzero(value == top[shell])
            pick = np.empty(len(starts), dtype=np.int64)
            pick[shell[hits]] = hits
            chosen.append(pick)
    chosen = np.concatenate(chosen)
    offset = PROBE_OFFSET * np.linalg.norm(np.ptp(vertices, axis=0))
    direction = normals[chosen] / np.maximum(length[chosen], np.finfo(float).tiny)[:, None]
    points = middle[chosen] + offset * direction
    values = igl.fast_winding_number(vertices, faces.astype(np.int64), points)
    return np.asarray(values).reshape(6, -1).T


def orient(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, dict]:
    """Normali concordi e rivolte all'esterno. Le pareti delle cavità restano rivolte verso il vuoto."""
    original = faces
    faces, shell, impossible = make_consistent(faces, build_edges(faces, len(vertices)))
    normals = cross_products(vertices, faces)
    volumes = shell_volumes(vertices, faces, normals, shell)
    if volumes.sum() < 0:
        faces, normals, volumes = faces[:, ::-1], -normals, -volumes
    if (volumes < 0).any():
        # Volume negativo: o è una cavità, o è un guscio rovesciato.
        inverted = (volumes < 0) & (probe_front(vertices, faces, normals, shell).min(axis=1) < -0.5)
        faces = np.where(inverted[shell][:, None], faces[:, ::-1], faces)
    # Dopo un'inversione la faccia inizia da un altro vertice: si confronta il verso, non l'ordine.
    start = np.argmax(faces == original[:, [0]], axis=1)
    following = faces[np.arange(len(faces)), (start + 1) % 3]
    return np.ascontiguousarray(faces), {
        "flipped_faces": int((following != original[:, 1]).sum()),
        "non_orientable_shells": impossible,
    }


def count_shells(vertices: np.ndarray, faces: np.ndarray, normals: np.ndarray, edges: Edges) -> dict:
    """Cavità e gusci interni di una mesh già orientata.

    cavities: gusci rivolti verso l'interno, cioè vuoti racchiusi nel solido.
    inner_shells: solidi interamente dentro un altro solido. inner_faces: le loro facce.
    """
    _, shell, impossible = make_consistent(faces, edges)
    result = {"cavities": 0, "inner_shells": 0, "non_orientable_shells": impossible, "inner_faces": np.zeros(0, dtype=np.int64)}
    volumes = shell_volumes(vertices, faces, normals, shell)
    if len(volumes) > 1:
        inside = probe_front(vertices, faces, normals, shell).min(axis=1) > 0.5
        result["cavities"] = int((volumes < 0).sum())
        inner = (volumes > 0) & inside
        result["inner_shells"] = int(inner.sum())
        result["inner_faces"] = np.flatnonzero(inner[shell])
    return result
