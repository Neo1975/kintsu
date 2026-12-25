"""Quad più fitti dove servono.

Instant Meshes fa solo quad tutti uguali. Perciò si gonfia il modello nelle zone ricche di dettaglio, si fa
il reticolo su quella forma e se ne riportano i vertici sul modello vero: lì i quad tornano più piccoli,
e la grandezza cambia senza salti.
"""

import igl
import numpy as np
import scipy.sparse as sparse
import trimesh
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from .deviation import build_tree, distances
from .diagnose import as_arrays
from .fill import unit
from .topology import cross_products, label_graph

# Quanto può variare il lato dei quad per effetto della curvatura: il più grande è questo numero di volte il più piccolo.
CURVATURE_SPAN = 9
# Quad che devono stare nello spessore di una parete, e massimo infittimento per questo motivo. Con quad
# più larghi della parete le due facce si toccano e il pezzo si perde.
WALL_QUADS = 3
MAX_WALL_GAIN = 3
# Dove la base precedente si scostava dal modello di un suo lato, i quad diventano più piccoli di 1 + questo numero.
MISSED_GAIN = 1
MAX_MISSED_SIDES = 1
# La grandezza cambia gradualmente, su questa distanza in lati dei quad. Da tarare, come i numeri sopra.
BLEND_SIDES = 2
# Passi per trovare la forma gonfiata, e distanza tra i pezzi separati, in lati: così non si toccano.
INFLATE_STEPS = 6
PIECE_GAP_SIDES = 8
# Due facce con le normali oltre questo coseno non sono i due lati di una parete.
WALL_COSINE = -0.5
# Dove la forma gonfiata si compenetra, un punto può appartenere a più pareti: quante posizioni si provano,
# in quanti giri, e quanto un lato deve allungarsi rispetto al previsto per dire che una è sbagliata.
CANDIDATES = 32
RESTORE_STEPS = 12
JUMP = 2.5
WRONG_SIDE_COST = 2.0
MAX_STRETCH_COST = 4.0


def sums(index: np.ndarray, values: np.ndarray, size: int) -> np.ndarray:
    """Somma le righe di values che hanno lo stesso indice."""
    values = np.asarray(values, dtype=np.float64)
    return np.column_stack([np.bincount(index, weights=column, minlength=size) for column in values.reshape(len(index), -1).T])


class Inflated:
    """Il modello gonfiato: mesh è la nuova forma, restore riporta i punti su quella vera."""

    def __init__(self, mesh: trimesh.Trimesh, side_mm: float, guide: trimesh.Trimesh | None = None):
        """side_mm: lato medio dei quad. guide: base precedente, per infittire dove si scostava."""
        self.vertices, self.faces = as_arrays(mesh)
        self.cross = cross_products(self.vertices, self.faces)
        area = np.linalg.norm(self.cross, axis=1) / 2
        self.area = np.bincount(self.faces.ravel(), weights=np.repeat(area / 3, 3), minlength=len(self.vertices))
        # Pesi a cotangenti, limitati: i triangoli stretti ne darebbero di negativi o enormi.
        weights = np.clip(np.asarray(igl.cotmatrix_entries(self.vertices, self.faces)), 1e-3, 10).ravel()
        links = sparse.coo_matrix((weights, (self.faces[:, [1, 2, 0]].ravel(), self.faces[:, [2, 0, 1]].ravel())), (len(self.vertices),) * 2).tocsr()
        links = (links + links.T).tocoo()
        self.near, self.far, self.weight = links.row, links.col, links.data
        self.laplacian = sparse.diags(np.bincount(self.near, weights=self.weight)) - links
        self.scale = self.measure(side_mm, guide)
        self.mesh = trimesh.Trimesh(self.spread_pieces(self.inflate(), PIECE_GAP_SIDES * side_mm), self.faces, process=False)

    def measure(self, side_mm: float, guide: trimesh.Trimesh | None) -> np.ndarray:
        """Ingrandimento di ogni vertice: maggiore dove la superficie è curva, sottile o mal seguita da guide."""
        smooth = splu((sparse.diags(self.area) + (BLEND_SIDES * side_mm) ** 2 * self.laplacian).tocsc())
        normals = unit(sums(self.faces.ravel(), np.repeat(self.cross, 3, axis=0), len(self.vertices)))
        bend = np.bincount(self.near, weights=self.weight * ((normals[self.near] - normals[self.far]) ** 2).sum(axis=1)) / 2
        # A parità di errore, il lato di un quad è inverso alla radice della curvatura. bend dà il suo quadrato.
        gain = np.log(np.maximum(np.sqrt(np.maximum(smooth.solve(bend), 0)) * side_mm, 1e-6)) / 2
        gain -= np.average(gain, weights=self.area)
        limit = np.log(CURVATURE_SPAN) / 2
        walls = np.minimum(WALL_QUADS * side_mm / self.walls(side_mm), MAX_WALL_GAIN)
        corner_area = np.repeat(np.linalg.norm(self.cross, axis=1), 3)
        walls = np.bincount(self.faces.ravel(), weights=np.repeat(walls, 3) * corner_area) / np.bincount(self.faces.ravel(), weights=corner_area)
        gain = np.maximum(np.clip(gain, -limit, limit), np.log(np.maximum(walls, 1e-6)))
        if guide is not None:
            surface = as_arrays(guide)
            # In lati dei suoi quad, che possono essere più grandi: due triangoli per quad.
            guide_side = np.sqrt(2 * guide.area / len(guide.faces))
            missed = distances(self.vertices, *surface, build_tree(*surface)) / guide_side
            gain += np.log1p(MISSED_GAIN * np.minimum(missed, MAX_MISSED_SIDES))
        scale = np.exp(smooth.solve(self.area * gain))
        # L'area totale non cambia, e con lei il numero di quad.
        return scale / np.sqrt(np.average(scale**2, weights=self.area))

    def walls(self, side_mm: float) -> np.ndarray:
        """Spessore del materiale sotto ogni faccia. Infinito se di fronte non c'è una parete."""
        normals = unit(self.cross)
        centers = self.vertices[self.faces].mean(axis=1) - 1e-3 * side_mm * normals
        hit, depth, _ = (np.asarray(found) for found in build_tree(self.vertices, self.faces).intersect_ray_first(self.vertices, self.faces, centers, -normals))
        wall = (hit >= 0) & ((normals * normals[hit]).sum(axis=1) < WALL_COSINE)
        return np.where(wall, np.maximum(depth, 1e-6 * side_mm), np.inf)

    def inflate(self) -> np.ndarray:
        """Posizioni in cui ogni spigolo è lungo quanto chiede scale, e le zone vicine ruotano poco tra loro."""
        near, far, size = self.near, self.far, len(self.vertices)
        wanted = (self.vertices[near] - self.vertices[far]) * (self.weight * (self.scale[near] + self.scale[far]) / 2)[:, None]
        solver = splu((self.laplacian + 1e-9 * self.laplacian.diagonal().mean() * sparse.eye(size)).tocsc())
        turns = np.broadcast_to(np.eye(3), (size, 3, 3))
        for step in range(INFLATE_STEPS):
            target = np.einsum("kab,kb->ka", (turns[near] + turns[far]) / 2, wanted)
            points = solver.solve(sums(near, target, size))
            if step < INFLATE_STEPS - 1:
                edges = points[near] - points[far]
                u, _, vt = np.linalg.svd(sums(near, edges[:, :, None] * wanted[:, None, :], size).reshape(-1, 3, 3))
                u[:, :, 2] *= np.linalg.det(u @ vt)[:, None]
                turns = u @ vt
        return points

    def spread_pieces(self, points: np.ndarray, gap: float) -> np.ndarray:
        """Mette in fila i pezzi separati: gonfiandosi potrebbero finire uno dentro l'altro."""
        count, label = label_graph(np.concatenate([self.faces[:, :2], self.faces[:, 1:]]), len(points))
        low, high = np.full((count, 3), np.inf), np.full((count, 3), -np.inf)
        np.minimum.at(low, label, points)
        np.maximum.at(high, label, points)
        shift = -low
        shift[1:, 0] += np.cumsum(high[:-1, 0] - low[:-1, 0] + gap)
        return points + shift[label]

    def restore(self, points: np.ndarray, fans: np.ndarray) -> np.ndarray:
        """Riporta sul modello vero i vertici di un reticolo fatto sulla forma gonfiata.

        fans: le facce, come ventagli di triangoli (a, b, centro). Il centro torna a metà dei suoi angoli.
        """
        corners, sides = np.unique(fans[:, :2], return_inverse=True)
        sides = sides.reshape(-1, 2)
        size, places = len(corners), points[corners]
        links = np.unique(np.sort(sides, axis=1), axis=0)
        near, far = np.concatenate([links, links[:, ::-1]]).T
        degree = np.bincount(near, minlength=size)
        lengths = np.linalg.norm(places[near] - places[far], axis=1)
        reach = np.bincount(near, weights=lengths, minlength=size) / degree

        # Posizioni possibili: il punto più vicino sulla superficie, poi i vertici attorno.
        inflated, cross = np.asarray(self.mesh.vertices), cross_products(np.asarray(self.mesh.vertices), self.faces)
        gap, face, nearest = (np.asarray(found) for found in build_tree(inflated, self.faces).squared_distance(inflated, self.faces, places))
        face = face.ravel()
        shares = igl.barycentric_coordinates(nearest, *(inflated[self.faces[face, corner]] for corner in range(3)))
        first = (self.vertices[self.faces[face]] * np.asarray(shares)[:, :, None]).sum(axis=1)
        around, vertex = cKDTree(inflated).query(places, min(CANDIDATES, len(inflated)))
        options = np.concatenate([first[:, None], self.vertices[vertex]], axis=1)
        scales = np.column_stack([self.scale[self.faces[face, 0]], self.scale[vertex]])

        # Costa di più ciò che è lontano o guarda dall'altra parte; a parità, meglio il punto sulla superficie.
        normals = unit(sums(sides.T.ravel(), np.tile(cross_products(points, fans), (2, 1)), size))
        outward = unit(sums(self.faces.ravel(), np.repeat(cross, 3, axis=0), len(inflated)))
        facing = np.column_stack([(cross[face] * normals).sum(axis=1), (outward[vertex] * normals[:, None]).sum(axis=2)])
        cost = np.column_stack([np.sqrt(gap.ravel()), around]) / reach[:, None] + WRONG_SIDE_COST * (facing < 0)
        cost[:, 1:] += 0.02

        rows, random = np.arange(size), np.random.default_rng(0)
        chosen = np.zeros(size, dtype=np.int64)

        def state():
            now, scale = options[rows, chosen], scales[rows, chosen]
            expected = 2 * lengths / (scale[near] + scale[far])
            return now, expected, np.linalg.norm(now[near] - now[far], axis=1) > JUMP * expected

        for _ in range(RESTORE_STEPS):
            now, expected, jumps = state()
            if not jumps.any():
                break
            moving = np.zeros(size, dtype=bool)
            moving[near[jumps]] = True
            some = moving[near]
            stretch = np.linalg.norm(options[near[some]] - now[far[some]][:, None], axis=2) / expected[some, None]
            total = cost + sums(near[some], np.minimum(np.abs(stretch - 1), MAX_STRETCH_COST), size) / degree[:, None]
            # Non tutti insieme: due vicini continuerebbero a scambiarsi di posto.
            moving &= random.random(size) < 0.7
            chosen[moving] = total.argmin(axis=1)[moving]

        # Chi resta fuori posto segue i vicini.
        now, _, jumps = state()
        lost = 2 * np.bincount(near, weights=jumps, minlength=size) >= degree
        while True:
            use = ~lost[far]
            count = np.bincount(near[use], minlength=size)
            ready = lost & (count > 0)
            if not ready.any():
                break
            now[ready] = sums(near[use], now[far[use]], size)[ready] / count[ready, None]
            lost &= ~ready

        result = points.copy()
        result[corners] = now
        count = np.bincount(fans[:, 2], minlength=len(points))
        centers = count > 0
        result[centers] = sums(fans[:, 2], result[fans[:, 0]], len(points))[centers] / count[centers, None]
        return result
