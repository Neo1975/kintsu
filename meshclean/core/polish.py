"""Ritocchi dopo una riduzione delle facce, per aderire meglio alla superficie originale.

Chi toglie gli spigoli guarda i vertici: ogni tanto lascia due triangoli con la diagonale sbagliata, che
tagliano un angolo o si ripiegano, e si scostano molto anche se i loro vertici sono al posto giusto. Qui si gira
la diagonale quando l'altra aderisce meglio, e dove non basta si aggiunge un vertice sulla superficie originale.
"""

from dataclasses import dataclass

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from .deviation import Reference, build_tree, sample
from .diagnose import as_arrays, self_intersections
from .topology import build_edges

# Una faccia sana guarda circa dove guarda l'originale: coseno minimo tra le normali.
MIN_COSINE = 0.2
# Altezza minima di una faccia sana, in lati: più in basso è una scheggia.
MIN_HEIGHT = 1e-3
FLIP_ROUNDS, SPLIT_ROUNDS, LAST_ROUNDS, UNFOLD_ROUNDS = 4, 2, 2, 4
# Punti di una faccia in cui si misura la distanza: il centro, oppure tanti sparsi all'interno.
CENTER = np.full((1, 3), 1 / 3)
INSIDE = np.concatenate([CENTER, np.array([(i, j, 8 - i - j) for i in range(1, 7) for j in range(1, 8 - i)]) / 8])
# Quante volte si annullano le modifiche che creano incroci prima di rinunciare a tutte.
UNDO_ROUNDS = 3
# Quante volte si riprova con prudenza attorno agli incroci rimasti, e quanto attorno, in volte il limite.
CAREFUL_ROUNDS, CAREFUL_AROUND = 3, 5


@dataclass
class Edits:
    """Modifiche indipendenti, una per riga: le facce che cambiano, come diventano, e che cosa si aggiunge."""

    rows: np.ndarray  # (K, 1 o 2) facce sostituite
    faces: np.ndarray  # (K, 1 o 2, 3) come diventano
    extra: np.ndarray  # (K, 0 o 2, 3) facce aggiunte
    points: np.ndarray  # (K o 0, 3) vertici aggiunti: quello della riga k ha indice N + k
    gain: np.ndarray | None = None  # (K,) di quanto si avvicina, solo per le diagonali

    def apply(self, vertices: np.ndarray, faces: np.ndarray, keep: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vertici, facce e modifica da cui viene ogni faccia, -1 se non è cambiata."""
        index = np.flatnonzero(keep)
        changed, source = faces.copy(), np.full(len(faces), -1)
        changed[self.rows[index]], source[self.rows[index]] = self.faces[index], index[:, None]
        extra = self.extra[index]
        source = np.concatenate([source, np.repeat(index, extra.shape[1])])
        changed = np.concatenate([changed, extra.reshape(-1, 3)])
        if len(self.points):
            renamed = np.arange(len(vertices) + len(keep))
            renamed[len(vertices) + index] = len(vertices) + np.arange(len(index))
            vertices, changed = np.concatenate([vertices, self.points[index]]), renamed[changed]
        return vertices, changed, source


def diamonds(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Coppie di facce vicine con lo stesso verso: le facce, e i vertici a, b, c, d. Lo spigolo comune è a-b."""
    edges = build_edges(faces, len(vertices))
    pair = np.flatnonzero(edges.counts == 2)
    halves = np.column_stack([edges.order[edges.starts[pair]], edges.order[edges.starts[pair] + 1]])
    forward = edges.forward[halves]
    pair, halves = pair[forward[:, 0] != forward[:, 1]], halves[forward[:, 0] != forward[:, 1]]
    # Prima la faccia che percorre lo spigolo dal vertice minore al maggiore.
    halves = np.where(edges.forward[halves[:, :1]], halves, halves[:, ::-1])
    rows = halves % len(faces)
    across = faces[rows, (halves // len(faces) + 2) % 3]
    keys = edges.ends @ [len(vertices), 1]
    return rows, np.column_stack([edges.ends[pair], across]), keys


def judge(corners: np.ndarray, reference: Reference, spots: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per ogni faccia (N, 3 punti) la distanza del più lontano tra i punti spots, e se è sana.

    È sana se non è una scheggia e guarda dove guarda l'originale, misurato nel primo dei punti.
    """
    points = np.einsum("sk,nkx->nsx", spots, corners)
    distance, found, _ = reference.nearest(points.reshape(-1, 3))
    distance, found = distance.reshape(len(corners), len(spots)), found.reshape(len(corners), len(spots))
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    length = np.linalg.norm(normal, axis=1)
    side = ((corners - np.roll(corners, 1, axis=1)) ** 2).sum(axis=2).max(axis=1)
    toward = (normal * reference.normals[found[:, 0]]).sum(axis=1)
    return distance.max(axis=1), (toward > MIN_COSINE * length) & (length > MIN_HEIGHT * side)


def independent(rows: np.ndarray, score: np.ndarray, n_faces: int) -> np.ndarray:
    """Indici delle modifiche migliori che non toccano la stessa faccia."""
    order = np.argsort(-score, kind="stable")
    rank = np.full(n_faces, len(order))
    for slot in range(rows.shape[1]):
        np.minimum.at(rank, rows[order, slot], np.arange(len(order)))
    return order[(rank[rows[order]] == np.arange(len(order))[:, None]).all(axis=1)]


def flips(vertices: np.ndarray, faces: np.ndarray, reference: Reference, gain_mm: float, spots=CENTER, only=None) -> Edits | None:
    """Diagonali da girare: quelle in cui l'altra si avvicina all'originale di almeno gain_mm.

    Conta la distanza del punto medio della diagonale più quella delle due facce, nei punti spots: una faccia
    ripiegata su un bordo concavo ha tutti gli spigoli al posto giusto, e solo l'interno è lontano.
    Una faccia che non è sana vale come due volte gain_mm: su un piano può ribaltarsi senza scostarsi.
    only: facce da guardare. Senza, tutte.
    """
    rows, corners, keys = diamonds(vertices, faces)
    if only is not None:
        near = np.isin(rows, only).any(axis=1)
        rows, corners = rows[near], corners[near]
    used, place = np.unique(rows, return_inverse=True)
    inner, sane = judge(vertices[faces[used]], reference, spots)
    cost = (inner + 2 * gain_mm * ~sane)[place.reshape(rows.shape)].sum(axis=1)
    before = reference.nearest(vertices[corners[:, :2]].mean(axis=1))[0] + cost
    far = before > gain_mm
    rows, corners, before = rows[far], corners[far], before[far]
    gain = before - reference.nearest(vertices[corners[:, 2:]].mean(axis=1))[0]
    new = np.sort(corners[:, 2:], axis=1) @ [len(vertices), 1]
    good = np.flatnonzero((gain > gain_mm) & (corners[:, 2] != corners[:, 3]) & ~np.isin(new, keys))
    a, b, c, d = corners[good].T
    faces_new = np.stack([np.column_stack([a, d, c]), np.column_stack([b, c, d])], axis=1)
    for side in (0, 1):
        inner, sane = judge(vertices[faces_new[:, side]], reference, spots)
        gain[good] -= inner
        right = sane & (gain[good] > gain_mm)
        good, faces_new = good[right], faces_new[right]
    chosen = independent(rows[good], gain[good], len(faces))
    # Due modifiche lontane possono voler creare lo stesso spigolo: ne resta una.
    chosen = chosen[np.unique(new[good[chosen]], return_index=True)[1]]
    if not len(chosen):
        return None
    nothing = np.zeros((len(chosen), 0, 3), dtype=np.int64)
    return Edits(rows[good[chosen]], faces_new[chosen], nothing, np.zeros((0, 3)), gain[good[chosen]])


def unfold(vertices: np.ndarray, faces: np.ndarray, reference: Reference, limit_mm: float) -> Edits | None:
    """Diagonali da girare attorno alle facce che in qualche punto distano ancora più di limit_mm."""
    points, found = sample(vertices, faces)
    bad = np.unique(found[reference.nearest(points)[0] > limit_mm])
    return flips(vertices, faces, reference, limit_mm / 2, INSIDE, bad) if len(bad) else None


def fresh(points: np.ndarray, vertices: np.ndarray) -> np.ndarray:
    """Punti che non cadono su un vertice, né sullo stesso posto di un punto precedente: nell'STL diventerebbero uno solo."""
    together = np.concatenate([vertices, points]).astype(np.float32)
    first = np.zeros(len(together), dtype=bool)
    first[np.unique(together, axis=0, return_index=True)[1]] = True
    return first[len(vertices):]


def splits(vertices: np.ndarray, faces: np.ndarray, reference: Reference, limit_mm: float) -> Edits | None:
    """Spigoli il cui punto medio è oltre limit_mm: si dividono, e il punto nuovo va sulla superficie originale."""
    rows, corners, _ = diamonds(vertices, faces)
    distance, _, closest = reference.nearest(vertices[corners[:, :2]].mean(axis=1))
    far = np.flatnonzero(distance > limit_mm)
    far = far[fresh(closest[far], vertices)]
    chosen = far[independent(rows[far], distance[far], len(faces))]
    if not len(chosen):
        return None
    a, b, c, d = corners[chosen].T
    middle = len(vertices) + np.arange(len(chosen))
    first = np.stack([np.column_stack([a, middle, c]), np.column_stack([a, d, middle])], axis=1)
    second = np.stack([np.column_stack([middle, b, c]), np.column_stack([d, b, middle])], axis=1)
    return Edits(rows[chosen], first, second, closest[chosen].astype(np.float32).astype(np.float64))


def peaks(vertices: np.ndarray, faces: np.ndarray, reference: Reference, limit_mm: float) -> Edits | None:
    """Punti dell'originale che distano più di limit_mm: la faccia più vicina si divide in tre e li raggiunge."""
    squared, found, _ = build_tree(vertices, faces).squared_distance(vertices, faces, reference.points)
    distance, found = np.sqrt(np.maximum(np.asarray(squared).ravel(), 0)), np.asarray(found).ravel()
    far = np.flatnonzero(distance > limit_mm)
    far = far[fresh(reference.points[far], vertices)]
    chosen = far[independent(found[far, None], distance[far], len(faces))]
    if not len(chosen):
        return None
    a, b, c = faces[found[chosen]].T
    top = len(vertices) + np.arange(len(chosen))
    around = [np.column_stack(corners) for corners in ((a, b, top), (b, c, top), (c, a, top))]
    points = reference.points[chosen].astype(np.float32).astype(np.float64)
    return Edits(found[chosen, None], around[0][:, None], np.stack(around[1:], axis=1), points)


def crossed_faces(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    return self_intersections(vertices, faces, build_edges(faces, len(vertices)), build_tree(vertices, faces))["crossed_faces"]


def retouch(vertices: np.ndarray, faces: np.ndarray, reference: Reference, gain_mm: float, limit_mm: float, careful: np.ndarray, grow: bool) -> tuple:
    """Un giro di ritocchi.

    Le diagonali che servono molto passano anche se creano un incrocio, ma non vicino ai punti careful.
    """
    tree = cKDTree(careful) if len(careful) else None
    steps = (
        (flips, gain_mm, FLIP_ROUNDS), (splits, limit_mm, SPLIT_ROUNDS), (peaks, limit_mm, SPLIT_ROUNDS),
        (flips, gain_mm, LAST_ROUNDS), (unfold, limit_mm, UNFOLD_ROUNDS),
    )
    for find, amount, rounds in steps:
        for _ in range(rounds):
            edits = find(vertices, faces, reference, amount) if grow or find in (flips, unfold) else None
            if edits is None:
                break
            keep = np.ones(len(edits.rows), dtype=bool)
            urgent = edits.gain > limit_mm if edits.gain is not None else ~keep
            if tree is not None and urgent.any():
                urgent &= tree.query(vertices[edits.faces[:, 0]].mean(axis=1))[0] > CAREFUL_AROUND * limit_mm
            for _ in range(UNDO_ROUNDS):
                points, changed, source = edits.apply(vertices, faces, keep)
                guilty = source[crossed_faces(points, changed)]
                guilty = guilty[guilty >= 0]
                guilty = guilty[~urgent[guilty]]
                if not len(guilty):
                    break
                keep[guilty] = False
            else:
                break
            vertices, faces = points, changed
            if not keep.any():
                break
    return vertices, faces


def polish(mesh: trimesh.Trimesh, reference: Reference, gain_mm: float, limit_mm: float, allowed: int = 0, grow: bool = True) -> trimesh.Trimesh:
    """Gira le diagonali che così si avvicinano di gain_mm, poi aggiunge vertici dove si è ancora oltre limit_mm.

    allowed: facce incrociate ammesse. grow: può aggiungere vertici, e quindi facce.
    Due triangoli ripiegati uno accanto all'altro si sistemano solo insieme: dopo il primo c'è un incrocio, che
    sparisce con il secondo. Dove alla fine ne resta uno, si rifà senza passarci.
    """
    start, careful = as_arrays(mesh), np.zeros((0, 3))
    for _ in range(CAREFUL_ROUNDS):
        vertices, faces = retouch(*start, reference, gain_mm, limit_mm, careful, grow)
        crossed = crossed_faces(vertices, faces)
        if len(crossed) <= allowed:
            break
        careful = np.concatenate([careful, vertices[faces[crossed]].reshape(-1, 3)])
    return trimesh.Trimesh(vertices, faces, process=False)
