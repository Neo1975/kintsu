"""Spianatura: toglie le ondulazioni leggere, entro uno spostamento massimo e senza toccare gli spigoli.

Le facce si raggruppano in tessere di circa un millimetro. Su queste si cercano le zone piane, i cui
vertici vanno sul loro piano, e si calcolano le normali senza ondulazioni delle superfici curve.
Un solo sistema lineare trova poi lo spostamento più graduale che rispetta le une e le altre.
"""

from dataclasses import dataclass
from functools import cached_property

import igl
import numpy as np
import trimesh
from scipy.sparse import csr_matrix, diags
from scipy.spatial import cKDTree

from . import diagnose
from .deviation import build_tree
from .topology import build_edges, cross_products, label_graph

# Lato delle tessere, in mm e in spigoli mediani: vale il maggiore.
TILE_MM = 1.0
TILE_EDGES = 3.0

# Una zona piana cresce finché le normali restano entro questo angolo dal suo piano.
MIN_ANGLE, MAX_ANGLE = np.radians([2.5, 8])
# L'angolo ammesso segue quello tipico della zona, così un raccordo ai bordi resta fuori.
ANGLE_SPREAD = 2.0
GROW_STEPS = 8
MIN_TILES = 6
# Una zona più piccola o stretta di così non si distingue da una superficie curva: mm2, mm e tessere.
MIN_SIZE = (40.0, 5.0)
MIN_TILES_ACROSS = 4
# Se però basta spostarla di pochissimo, il dubbio non conta.
ALMOST_FLAT_MM = 0.015
MIN_SIZE_FLAT = (15.0, 2.0)
# Se dal centro al bordo la superficie gira in modo regolare più di così, è curva e non ondulata.
MAX_BEND = np.radians(0.7)
# Quota dell'area di una zona che deve stare entro il limite di spostamento.
MIN_WITHIN = 0.95
# Una faccia appartiene al piano se la sua normale sta entro questi angoli, secondo quanto è mossa la zona.
FACE_ANGLES = np.radians([3, 15])
FACE_SPREAD = 2.5
# Quota di un'isola dentro una zona piana che può essere fuori posto.
MAX_WRONG = 0.1
# Un piano quasi orizzontale diventa orizzontale, se basta spostarlo entro il limite.
NEARLY_LEVEL = np.radians(1.5)

# Superfici curve: raggio della media tra le normali, e scarto oltre cui si guarda un'altra superficie.
SMOOTH_MM = 3.0
SMOOTH_ANGLE = 0.25
SMOOTH_REACH = 2.2
SMOOTH_NEAR = 96
TREND_DAMPING = 0.02
TREND_STEPS = 4
# Quanto è mossa la mesh si legge nella parte più liscia: il resto sono forme volute. Lo scarto ammesso ne è un multiplo.
TYPICAL_SHARE = 0.1
TREND_SPREAD = 3.0
TREND_ANGLES = np.radians([0.75, 6])
# Raggio in cui si cercano i dettagli. Dove le normali si scostano il doppio dello scarto ammesso, o di questo, la superficie resta ferma.
DETAIL_MM = 1.5
DETAIL_ANGLE = np.radians(3)
# Dove la superficie gira più di così da una tessera all'altra, queste sono troppo grandi per descriverla: si smette a 1,5 volte tanto.
MAX_TURN = 0.2
# Onde molto più lunghe di così non si correggono sulle superfici curve.
LONGEST_WAVE_MM = 30.0

# Distanza a cui si spegne lo spostamento attorno a una zona piana.
FADE_MM = 2.0
COTANGENTS = (0.05, 10)
HOLD = 1e3
MAX_ITERATIONS = 2000
PRECISION = 1e-4
# Attorno a un nuovo incrocio lo spostamento si annulla: raggio in limiti di spostamento, che cresce a ogni passata.
UNDO_RADIUS = 2.0
UNDO_GROWTH = 1.6
MAX_UNDO = 8
# Distanza dal piano che non si distingue da zero.
ON_PLANE_MM = 0.005


def unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1), np.finfo(float).tiny)[..., None]


def group_sum(labels: np.ndarray, values: np.ndarray, count: int) -> np.ndarray:
    return np.column_stack([np.bincount(labels, weights=column, minlength=count) for column in values.T]).astype(np.float64)


def quantile(values: np.ndarray, weights: np.ndarray, share: float) -> float:
    """Il valore sotto cui sta la quota di peso indicata."""
    order = np.argsort(values)
    total = np.cumsum(weights[order])
    return float(values[order[min(np.searchsorted(total, share * total[-1]), len(order) - 1)]])


def neighbors(graph: csr_matrix, nodes: np.ndarray) -> np.ndarray:
    return graph.indices[spans(graph.indptr[nodes], np.diff(graph.indptr)[nodes])]


def spans(start: np.ndarray, count: np.ndarray) -> np.ndarray:
    """Indici di tanti intervalli, uno dopo l'altro."""
    return np.repeat(start - np.cumsum(count) + count, count) + np.arange(count.sum())


class Surface:
    """Mesh con normali, aree, tessere e quanto serve al sistema lineare."""

    def __init__(self, mesh: trimesh.Trimesh):
        self.vertices, self.faces = diagnose.as_arrays(mesh)
        cross = cross_products(self.vertices, self.faces)
        self.areas = np.maximum(np.linalg.norm(cross, axis=1) / 2, 1e-12)
        self.normals = unit(cross)
        self.edges = build_edges(self.faces, len(self.vertices))
        lengths = np.linalg.norm(self.vertices[self.edges.ends[:, 0]] - self.vertices[self.edges.ends[:, 1]], axis=1)
        self.edge = max(float(np.median(lengths)), 1e-6)
        self.tile_mm = max(TILE_MM, TILE_EDGES * self.edge)
        two = self.edges.counts == 2
        self.pairs = np.column_stack([self.edges.faces_of(two, 0), self.edges.faces_of(two, 1)])
        self.make_tiles()

    def make_tiles(self) -> None:
        """Tessera: facce unite tra loro, nello stesso cubetto e rivolte circa dalla stessa parte."""
        self.centers = self.vertices[self.faces].mean(axis=1)
        cell = ((self.centers - self.vertices.min(axis=0)) / self.tile_mm).astype(np.int64)
        axis = np.abs(self.normals).argmax(axis=1)
        side = 2 * axis + (self.normals[np.arange(len(axis)), axis] > 0)
        key = (((cell[:, 0] << 20 | cell[:, 1]) << 20 | cell[:, 2]) << 3) | side
        a, b = self.pairs.T
        n, self.tile = label_graph(self.pairs[key[a] == key[b]], len(self.faces))
        self.n_tiles = n
        self.tile_area = np.bincount(self.tile, weights=self.areas, minlength=n)
        self.tile_center = group_sum(self.tile, self.areas[:, None] * self.centers, n) / self.tile_area[:, None]
        self.tile_normal = unit(group_sum(self.tile, self.areas[:, None] * self.normals, n))
        # Quanto le facce si allontanano dal centro della tessera, lungo ogni coppia di assi.
        away = self.centers - self.tile_center[self.tile]
        products = (away[:, :, None] * away[:, None, :]).reshape(-1, 9)
        self.tile_spread = (group_sum(self.tile, self.areas[:, None] * products, n) / self.tile_area[:, None]).reshape(-1, 3, 3)
        ends = np.unique(np.sort(self.tile[self.pairs], axis=1) @ [n, 1])
        a, b = ends // n, ends % n
        a, b = a[a != b], b[a != b]
        self.graph = csr_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), shape=(n, n))

    def spread(self, values: np.ndarray, steps: int) -> np.ndarray:
        """Media ripetuta con le tessere vicine, pesata con l'area."""
        total = self.tile_area + self.graph @ self.tile_area
        for _ in range(steps):
            weighted = self.tile_area[:, None] * values
            values = (weighted + self.graph @ weighted) / total[:, None]
        return values

    @cached_property
    def vertex_area(self) -> np.ndarray:
        return self.to_vertices(self.areas) / 3

    def to_vertices(self, values: np.ndarray) -> np.ndarray:
        """Somma su ogni vertice i valori delle facce che lo toccano."""
        return np.bincount(self.faces.ravel(), weights=np.repeat(values, 3), minlength=len(self.vertices))

    @cached_property
    def corner_weights(self) -> np.ndarray:
        """Peso del lato opposto a ogni angolo: metà della cotangente, limitata per i triangoli sottili."""
        found = np.empty(self.faces.shape)
        for corner in range(3):
            a, b, c = (self.vertices[self.faces[:, (corner + i) % 3]] for i in range(3))
            u, v = b - a, c - a
            found[:, corner] = (u * v).sum(axis=1) / np.maximum(np.linalg.norm(np.cross(u, v), axis=1), 1e-30)
        return np.clip(found, *COTANGENTS) / 2

    @cached_property
    def laplacian(self) -> csr_matrix:
        n = len(self.vertices)
        a, b = self.faces[:, [1, 2, 0]].ravel(), self.faces[:, [2, 0, 1]].ravel()
        weight = self.corner_weights.ravel()
        links = csr_matrix((np.r_[weight, weight], (np.r_[a, b], np.r_[b, a])), shape=(n, n))
        return diags(np.asarray(links.sum(axis=1)).ravel()).tocsr() - links


# --- zone piane --------------------------------------------------------------------------


@dataclass
class Plane:
    """Zona piana: i punti x del piano hanno normal @ x = level."""

    normal: np.ndarray
    level: float
    tiles: np.ndarray
    area: float
    needed_mm: float  # spostamento che la porta sul piano, tranne il 5% più lontano


def fit_plane(points: np.ndarray, weights: np.ndarray, facing: np.ndarray) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Piano ai minimi quadrati, con meno peso ai punti lontani. Restituisce anche assi e ampiezze della zona."""
    robust = weights
    for _ in range(4):
        center = robust @ points / robust.sum()
        spread, axes = np.linalg.eigh((robust[:, None] * (points - center)).T @ (points - center) / robust.sum())
        normal = axes[:, 0] if axes[:, 0] @ facing > 0 else -axes[:, 0]
        away = (points - center) @ normal
        scale = max(np.sqrt(weights @ away**2 / weights.sum()), 1e-6)
        robust = weights / (1 + (away / (1.5 * scale)) ** 2)
    return normal, float(normal @ center), axes[:, 1:], np.sqrt(np.maximum(spread[1:], 1e-12))


def bending(points: np.ndarray, weights: np.ndarray, normal: np.ndarray, axes: np.ndarray, spread: np.ndarray) -> tuple[float, np.ndarray]:
    """Di quanto gira la superficie dal centro al bordo, secondo il paraboloide che le somiglia di più, e le quote di questo."""
    half = np.sqrt(3) * spread  # mezzo lato di un rettangolo con la stessa ampiezza
    center = weights @ points / weights.sum()
    u, v = ((points - center) @ axes / half).T
    matrix = np.column_stack([np.ones(len(u)), u, v, u * u, u * v, v * v])
    root = np.sqrt(weights)
    found = np.linalg.lstsq(matrix * root[:, None], (points - center) @ normal * root, rcond=None)[0]
    bend = max(np.hypot(2 * found[3], found[4]) / half[0], np.hypot(found[4], 2 * found[5]) / half[1])
    return float(bend), center @ normal + matrix @ found


def find_planes(surface: Surface, limit_mm: float) -> tuple[list[Plane], list[Plane]]:
    """Zone piane da spianare, e quelle quasi piane che richiederebbero uno spostamento oltre il limite."""
    graph, centers, areas, n = surface.graph, surface.tile_center, surface.tile_area, surface.n_tiles
    smooth = unit(surface.spread(surface.tile_normal, 2))
    # Dove le normali vicine vanno d'accordo la media è quasi unitaria: si parte da lì.
    order = np.argsort(-np.linalg.norm(surface.spread(surface.tile_normal, 6), axis=1), kind="stable")
    free, tried, seen = np.ones(n, dtype=bool), np.zeros(n, dtype=bool), np.zeros(n, dtype=np.int64)
    planes, bent, stamp = [], [], 0

    def flood(seed, normal, level, angle):
        front, found = np.array([seed]), [np.array([seed])]
        seen[seed] = stamp
        while len(front):
            near = neighbors(graph, front)
            near = np.unique(near[(seen[near] != stamp) & free[near]])
            near = near[(smooth[near] @ normal > np.cos(angle)) & (np.abs(centers[near] @ normal - level) <= 2 * limit_mm)]
            seen[near] = stamp
            found.append(near)
            front = near
        return np.sort(np.concatenate(found))

    def width(tiles):
        """Larghezza tipica: in una striscia la distanza media dal bordo è un quarto della larghezza."""
        inside = np.zeros(n, dtype=bool)
        inside[tiles] = True
        border = np.unique(neighbors(graph, tiles))
        border = border[~inside[border]]
        if len(border) == 0:
            return np.inf
        distance = cKDTree(centers[border]).query(centers[tiles])[0] - surface.tile_mm / 2
        return 4 * float(areas[tiles] @ distance / areas[tiles].sum())

    for seed in order:
        if tried[seed]:
            continue
        normal, level, angle, tiles = smooth[seed], smooth[seed] @ centers[seed], MAX_ANGLE, None
        for _ in range(GROW_STEPS):
            stamp += 1
            grown = flood(seed, normal, level, angle)
            same = tiles is not None and np.array_equal(grown, tiles)
            tiles = grown
            tried[tiles] = True
            if same or len(tiles) < MIN_TILES:
                break
            normal, level, axes, spread = fit_plane(centers[tiles], areas[tiles], smooth[seed])
            turn = 2 - 2 * smooth[tiles] @ normal
            angle = np.clip(ANGLE_SPREAD * np.sqrt(areas[tiles] @ turn / areas[tiles].sum()), MIN_ANGLE, MAX_ANGLE)
        area = float(areas[tiles].sum())
        if len(tiles) < MIN_TILES or area < MIN_SIZE_FLAT[0]:
            continue
        away = np.abs(centers[tiles] @ normal - level)
        # Contano anche le distanze dentro le tessere: su un cilindro piccolo i loro centri possono essere allineati.
        inside = np.einsum("nij,i,j->n", surface.tile_spread[tiles], normal, normal)
        almost_flat = np.sqrt(areas[tiles] @ (away**2 + inside) / area) <= ALMOST_FLAT_MM
        min_area, min_width = MIN_SIZE_FLAT if almost_flat else (MIN_SIZE[0], max(MIN_SIZE[1], MIN_TILES_ACROSS * surface.tile_mm))
        if area < min_area or width(tiles) < min_width:
            continue
        # Ripartendo da qui accanto si ritroverebbe la stessa zona.
        tried[neighbors(graph, neighbors(graph, tiles))] = True
        bend, bowed = bending(centers[tiles], areas[tiles], normal, axes, spread)
        if bend > MAX_BEND:
            continue
        # Se è l'intera zona a incurvarsi oltre il limite, spianarne solo il centro lascerebbe un confine visibile.
        needed = max(quantile(away, areas[tiles], MIN_WITHIN), quantile(np.abs(bowed - level), areas[tiles], 0.99))
        plane = Plane(normal, level, tiles, area, needed)
        if needed > limit_mm:
            bent.append(plane)
        else:
            free[tiles] = False
            planes.append(plane)
    return planes, bent


def fill_islands(surface: Surface, face_plane: np.ndarray, normals: np.ndarray, levels: np.ndarray, limit_mm: float) -> None:
    """Le isole circondate da una sola zona, per esempio un'onda più ripida, ne fanno parte."""
    pairs = surface.pairs
    count, group = label_graph(pairs[(face_plane[pairs] < 0).all(axis=1)], len(surface.faces))
    rim = np.concatenate([pairs, pairs[:, ::-1]])
    rim = rim[(face_plane[rim[:, 0]] < 0) & (face_plane[rim[:, 1]] >= 0)]
    low, high = np.full(count, len(normals)), np.full(count, -1)
    np.minimum.at(low, group[rim[:, 0]], face_plane[rim[:, 1]])
    np.maximum.at(high, group[rim[:, 0]], face_plane[rim[:, 1]])
    inside = np.flatnonzero((face_plane < 0) & (low == high)[group])
    plane = high[group[inside]]
    near = plane_distance(surface, inside, normals[plane], levels[plane]) <= 2 * limit_mm
    fits = near & ((surface.normals[inside] * normals[plane]).sum(axis=1) > np.cos(FACE_ANGLES[1]))
    # Basta poco fuori posto: un triangolo sottile può avere una normale qualunque.
    whole = np.bincount(group[inside], weights=surface.areas[inside], minlength=count)
    wrong = np.bincount(group[inside], weights=surface.areas[inside] * ~fits, minlength=count)
    chosen = near & (wrong <= MAX_WRONG * whole)[group[inside]]
    face_plane[inside[chosen]] = plane[chosen]


def plane_distance(surface: Surface, chosen: np.ndarray, normals: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Distanza massima dei vertici di ogni faccia dal piano che le è assegnato."""
    corners = surface.vertices[surface.faces[chosen]]
    return np.abs(np.einsum("nij,nj->ni", corners, normals) - levels[:, None]).max(axis=1, initial=0)


def claim_faces(surface: Surface, planes: list[Plane], limit_mm: float) -> np.ndarray:
    """Piano di ogni faccia, o -1. Dalle tessere si passa alle facce, che seguono i bordi con precisione."""
    normals, levels = np.array([plane.normal for plane in planes]), np.array([plane.level for plane in planes])
    owner = np.full(surface.n_tiles, -1)
    for index, plane in enumerate(planes):
        owner[plane.tiles] = index
    own = np.flatnonzero(owner[surface.tile] >= 0)
    mine = owner[surface.tile[own]]
    turn = np.maximum(2 - 2 * (surface.normals[own] * normals[mine]).sum(axis=1), 0)
    typical = np.sqrt(np.bincount(mine, weights=surface.areas[own] * turn) / np.bincount(mine, weights=surface.areas[own]))
    lowest = np.cos(np.clip(FACE_SPREAD * typical, *FACE_ANGLES))

    # Le tessere sul bordo di una zona contengono anche facce del piano.
    a, b = surface.graph.nonzero()
    rim = (owner[a] < 0) & (owner[b] >= 0)
    ends = np.unique(np.column_stack([a[rim], owner[b[rim]]]), axis=0)
    by_tile = np.argsort(surface.tile, kind="stable")
    start = np.searchsorted(surface.tile[by_tile], np.arange(surface.n_tiles + 1))
    count = np.diff(start)[ends[:, 0]]
    chosen = np.r_[own, by_tile[spans(start[ends[:, 0]], count)]]
    plane = np.r_[mine, np.repeat(ends[:, 1], count)]
    cosine = (surface.normals[chosen] * normals[plane]).sum(axis=1)
    fits = (cosine > lowest[plane]) & (plane_distance(surface, chosen, normals[plane], levels[plane]) <= 2 * limit_mm)
    order = np.flatnonzero(fits)[np.argsort(cosine[fits], kind="stable")]
    face_plane = np.full(len(surface.faces), -1)
    face_plane[chosen[order]] = plane[order]  # se due piani si contendono una faccia vince il più allineato, scritto per ultimo
    fill_islands(surface, face_plane, normals, levels, limit_mm)
    return face_plane


@dataclass
class Targets:
    """Vincoli dei vertici sui piani: vertex deve muoversi di shift lungo normal. Sugli spigoli i vincoli sono più d'uno."""

    vertex: np.ndarray
    normal: np.ndarray
    away: np.ndarray  # spostamento che porterebbe sul piano
    shift: np.ndarray  # quello da applicare: meno sui rilievi oltre il limite
    face_plane: np.ndarray
    levelled: int = 0


def make_targets(surface: Surface, planes: list[Plane], limit_mm: float) -> Targets:
    """Porta ogni zona sul piano che passa meglio per i suoi vertici, reso orizzontale se manca poco."""
    if not planes:
        return Targets(np.zeros(0, dtype=np.int64), np.zeros((0, 3)), np.zeros(0), np.zeros(0), np.full(len(surface.faces), -1))
    face_plane = claim_faces(surface, planes, limit_mm)
    flat, count = np.flatnonzero(face_plane >= 0), len(planes)
    keys, corner = np.unique(surface.faces[flat] * count + face_plane[flat][:, None], return_inverse=True)
    vertex, plane, corner = keys // count, keys % count, corner.reshape(-1, 3)
    points, weights = surface.vertices[vertex], surface.vertex_area[vertex]
    normal, away, levelled = np.zeros((len(keys), 3)), np.zeros(len(keys)), 0
    by_plane = np.argsort(plane, kind="stable")
    for index, mine in enumerate(np.split(by_plane, np.searchsorted(plane[by_plane], np.arange(1, count)))):
        if len(mine) < 3:
            continue
        found, level, _, _ = fit_plane(points[mine], weights[mine], planes[index].normal)
        upright = np.array([0, 0, np.sign(found[2])])
        if found @ upright > np.cos(NEARLY_LEVEL):
            height = float(np.median(points[mine] @ upright))
            if np.quantile(np.abs(points[mine] @ upright - height), 0.99) <= limit_mm:
                found, level = upright, height
                levelled += 1
        normal[mine], away[mine] = found, level - points[mine] @ found
    shift = away * keep_bumps(np.concatenate([corner[:, :2], corner[:, 1:]]), away, limit_mm)
    return Targets(vertex, normal, away, shift, face_plane, levelled)


def keep_bumps(links: np.ndarray, shift: np.ndarray, limit_mm: float) -> np.ndarray:
    """Quota da applicare a ogni spostamento. Un rilievo oltre il limite è voluto: non gli si taglia solo la cima o il piede."""
    away = np.abs(shift)
    links = links[(away[links] > limit_mm / 2).all(axis=1) & (shift[links[:, 0]] * shift[links[:, 1]] > 0)]
    count, group = label_graph(links, len(shift))
    top = np.zeros(count)
    np.maximum.at(top, group, away)
    share = np.ones(len(shift))
    bump = (away > limit_mm / 2) & (top[group] > limit_mm)
    share[bump] = np.maximum(limit_mm - away[bump], 0) / away[bump]  # si raccorda a metà del limite
    return share


# --- superfici curve ---------------------------------------------------------------------


def local_trend(surface: Surface, normals: np.ndarray, reach_mm: float, angle: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Andamento delle normali attorno a ogni tessera, e quanto quelle vicine se ne discostano.

    È una funzione lineare della posizione: 4 righe, il valore al centro e la variazione per mm lungo x, y, z.
    Su piani, cilindri e sfere è esatta anche accanto a un bordo, dove una media vedrebbe vicini da un lato solo.
    Con angle si scartano i vicini che se ne discostano di più: seguono un'altra superficie.
    """
    n = surface.n_tiles
    centers, areas, normals = (values.astype(np.float32) for values in (surface.tile_center, surface.tile_area, normals))
    tree, trend, rough = cKDTree(surface.tile_center), np.empty((n, 4, 3)), np.empty(n)
    near = np.arange(1, min(SMOOTH_NEAR, n) + 1)
    for start in range(0, n, 10_000):
        rows = np.arange(start, min(start + 10_000, n))
        distance, index = tree.query(surface.tile_center[rows], near, distance_upper_bound=SMOOTH_REACH * reach_mm, workers=-1)
        missing = index == n
        index[missing], distance[missing] = 0, 0
        found, own = normals[index], normals[rows]
        cosine = np.einsum("nkj,nj->nk", found, own)
        nearby = areas[index] * np.exp(-((distance.astype(np.float32) / reach_mm) ** 2) / 2)
        nearby[missing | (cosine <= 0)] = 0
        # Posizione dei vicini nel piano tangente, in unità di reach_mm.
        away = (centers[index] - centers[rows][:, None]) / np.float32(reach_mm)
        away -= np.einsum("nkj,nj->nk", away, own)[..., None] * own[:, None]
        base = np.concatenate([np.ones(away.shape[:2] + (1,), dtype=np.float32), away], axis=2)
        weight = nearby * np.exp((cosine - 1) / SMOOTH_ANGLE**2) if angle else nearby
        for _ in range(TREND_STEPS if angle else 1):
            share = weight / np.maximum(weight.sum(axis=1), 1e-20)[:, None]
            weighted = (base * share[..., None]).transpose(0, 2, 1)
            square = np.matmul(weighted, base).astype(np.float64)
            square[:, range(4), range(4)] += [1e-9, TREND_DAMPING, TREND_DAMPING, TREND_DAMPING]
            factors = np.linalg.solve(square, np.matmul(weighted, found).astype(np.float64))
            left = found - np.matmul(base, factors.astype(np.float32))
            # Lungo la normale lo scarto viene dalla sola curvatura, anche se regolare: non conta.
            left = np.maximum((left**2).sum(axis=2) - np.einsum("nkj,nj->nk", left, own) ** 2, 0)
            if angle:
                weight = nearby * np.exp(-left / (2 * angle**2))
        trend[rows] = factors / np.array([1, reach_mm, reach_mm, reach_mm])[:, None]
        rough[rows] = np.sqrt((share * left).sum(axis=1))
    return trend, rough


def smooth_normals(surface: Surface, flat: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Normali delle facce senza le ondulazioni, quota della correzione da applicare (0 sui dettagli) e scarto ammesso.

    flat indica le facce delle zone piane, che si correggono a parte.
    È un filtro bilaterale sulle normali, come quello di Zheng e altri (2011), calcolato sulle tessere.
    """
    nearby, rough = local_trend(surface, surface.tile_normal, DETAIL_MM)
    turn = np.linalg.norm(nearby[:, 1:], axis=(1, 2)) * surface.tile_mm
    curved = np.bincount(surface.tile, weights=surface.areas * ~flat, minlength=surface.n_tiles)
    angle = float(np.clip(TREND_SPREAD * quantile(rough, curved, TYPICAL_SHARE), *TREND_ANGLES)) if curved.any() else TREND_ANGLES[0]
    trend = local_trend(surface, surface.tile_normal, SMOOTH_MM, angle)[0]
    plain = np.clip(2 - rough / min(angle, DETAIL_ANGLE), 0, 1) * np.clip(3 - turn / (MAX_TURN / 2), 0, 1)
    # Ogni faccia segue le tessere più vicine tra quelle rivolte come lei.
    near = np.arange(1, min(8, surface.n_tiles) + 1)
    distance, index = cKDTree(surface.tile_center).query(surface.centers, near, workers=-1)
    away = surface.centers[:, None] - surface.tile_center[index]
    expected = trend[index, 0] + np.einsum("nki,nkij->nkj", away, trend[index, 1:])
    cosine = np.einsum("nkj,nj->nk", surface.tile_normal[index], surface.normals)
    weight = np.exp(-((distance / (0.6 * surface.tile_mm)) ** 2) / 2 + (cosine - 1) / SMOOTH_ANGLE**2) + 1e-12
    weight /= weight.sum(axis=1)[:, None]
    share = np.einsum("nk,nk->n", weight, plain[index])
    wanted = unit(np.einsum("nk,nkj->nj", weight, expected))
    return unit(surface.normals + share[:, None] * (wanted - surface.normals)), share, angle


def turning_force(surface: Surface, wanted: np.ndarray) -> np.ndarray:
    """Termine noto di solve: quanto cambia ogni lato se la sua faccia ruota fino alla normale voluta."""
    normals = surface.normals
    axis, cosine = np.cross(normals, wanted), np.maximum((normals * wanted).sum(axis=1), 0)
    solid = (normals**2).sum(axis=1) > 0.5  # una faccia ad area nulla non ha una normale da correggere
    force = np.zeros_like(surface.vertices)
    for corner in range(3):
        i, j = surface.faces[:, (corner + 1) % 3], surface.faces[:, (corner + 2) % 3]
        side = surface.vertices[i] - surface.vertices[j]
        change = (cosine - 1)[:, None] * side + np.cross(axis, side) + axis * ((axis * side).sum(axis=1) / (1 + cosine))[:, None]
        change *= (surface.corner_weights[:, corner] * solid)[:, None]
        force += group_sum(i, change, len(force)) - group_sum(j, change, len(force))
    return force


# --- spostamento -------------------------------------------------------------------------


def solve(surface: Surface, targets: Targets, pull: np.ndarray, force: np.ndarray | None = None) -> np.ndarray:
    """Spostamento più graduale possibile che porta i vertici sui loro piani.

    Minimizza le differenze tra vertici vicini, più pull per il quadrato dello spostamento.
    Si risolve col gradiente coniugato, precondizionato vertice per vertice.
    """
    laplacian, n = surface.laplacian, len(surface.vertices)
    keep = pull * surface.vertex_area
    diagonal = laplacian.diagonal() + keep
    strong = HOLD * diagonal[targets.vertex]
    outer = strong[:, None, None] * targets.normal[:, :, None] * targets.normal[:, None, :]
    held = group_sum(targets.vertex, outer.reshape(-1, 9), n).reshape(-1, 3, 3)
    left = group_sum(targets.vertex, (strong * targets.shift)[:, None] * targets.normal, n)
    if force is not None:
        left += force
    inverse = np.linalg.inv(held + (diagonal + 1e-30)[:, None, None] * np.eye(3))
    moved = np.zeros((n, 3))
    ready = np.einsum("nij,nj->ni", inverse, left)
    step, size = ready, (left * ready).sum()
    first = size
    for _ in range(MAX_ITERATIONS):
        if size <= PRECISION**2 * first:
            break
        along = laplacian @ step + keep[:, None] * step + np.einsum("nij,nj->ni", held, step)
        length = size / (step * along).sum()
        moved += length * step
        left = left - length * along
        ready = np.einsum("nij,nj->ni", inverse, left)
        size, before = (left * ready).sum(), size
        step = ready + size / before * step
    return moved


def enforce_limit(surface: Surface, targets: Targets, moved: np.ndarray, limit_mm: float) -> np.ndarray:
    """Nessun vertice oltre il limite, e quelli interni a una zona piana esattamente sul piano."""
    count = np.bincount(targets.vertex, minlength=len(moved))
    free = count == 0
    along = (moved * vertex_normals(surface)).sum(axis=1)
    links = surface.edges.ends[free[surface.edges.ends].all(axis=1)]
    moved = moved * np.where(free, keep_bumps(links, along, limit_mm), 1)[:, None]
    moved *= np.minimum(1, limit_mm / np.maximum(np.linalg.norm(moved, axis=1), 1e-30))[:, None]
    single = np.flatnonzero(count[targets.vertex] == 1)
    vertex, normal = targets.vertex[single], targets.normal[single]
    exact = moved[vertex] + (targets.shift[single] - (moved[vertex] * normal).sum(axis=1))[:, None] * normal
    within = np.linalg.norm(exact, axis=1) <= limit_mm
    moved[vertex[within]] = exact[within]
    return moved


def vertex_normals(surface: Surface) -> np.ndarray:
    weighted = surface.areas[:, None] * surface.normals
    return unit(group_sum(surface.faces.ravel(), np.repeat(weighted, 3, axis=0), len(surface.vertices)))


def crossings(surface: Surface, vertices: np.ndarray) -> tuple[dict, igl.AABB]:
    tree = build_tree(vertices, surface.faces)
    return diagnose.self_intersections(vertices, surface.faces, surface.edges, tree), tree


def undo_crossings(surface: Surface, moved: np.ndarray, limit_mm: float) -> tuple[np.ndarray, int, dict, igl.AABB]:
    """Dove lo spostamento fa incrociare due facce, per esempio tra pareti quasi a contatto, lo annulla.

    Restituisce i vertici, quante facce si erano incrociate, il controllo degli incroci e l'albero della mesh finale.
    """
    radius, before, undone = UNDO_RADIUS * max(limit_mm, surface.edge), None, 0
    for step in range(MAX_UNDO + 1):
        # Precisione dell'STL: il controllo vale anche per il file scritto.
        vertices = (surface.vertices + moved).astype(np.float32).astype(np.float64)
        found, tree = crossings(surface, vertices)
        new = found["crossed_faces"]
        if len(new):
            if before is None:
                before = crossings(surface, surface.vertices)[0]["crossed_faces"]
            new = np.setdiff1d(new, before)
        if len(new) == 0:
            break
        undone = max(undone, len(new))
        if step == MAX_UNDO - 1:  # in ogni caso non si consegna una mesh peggiore di quella ricevuta
            moved = np.zeros_like(moved)
            continue
        points = np.unique(surface.faces[new])
        distance = cKDTree(surface.vertices[points]).query(surface.vertices, distance_upper_bound=2 * radius, workers=-1)[0]
        ease = np.clip(distance / radius - 1, 0, 1)
        moved = moved * (ease * ease * (3 - 2 * ease))[:, None]
        radius *= UNDO_GROWTH
    return vertices, undone, found, tree


@dataclass
class Flattened:
    """Mesh spianata. Facce e ordine dei vertici restano quelli di partenza."""

    mesh: trimesh.Trimesh
    shift: np.ndarray  # spostamento di ogni vertice verso l'esterno, in mm
    metrics: dict
    crossings: dict  # controllo delle facce incrociate
    tree: igl.AABB


def flatten(mesh: trimesh.Trimesh, limit_mm: float, curves: bool) -> Flattened:
    """Spiana le zone piane e, con curves, toglie le ondulazioni dalle superfici curve."""
    surface = Surface(mesh)
    planes, bent = find_planes(surface, limit_mm)
    targets = make_targets(surface, planes, limit_mm)
    flat = targets.face_plane >= 0
    pull, force, angle = np.full(len(surface.vertices), 1 / FADE_MM**2), None, None
    if curves:
        wanted, share, angle = smooth_normals(surface, flat)
        wanted[flat] = surface.normals[flat]  # queste facce sono già tenute ferme sul piano
        force = turning_force(surface, wanted)
        regular = surface.to_vertices(share * surface.areas / 3) / np.maximum(surface.vertex_area, 1e-30)
        pull = regular * (2 * np.pi / LONGEST_WAVE_MM) ** 2 + (1 - regular) / FADE_MM**2
    moved = enforce_limit(surface, targets, solve(surface, targets, pull, force), limit_mm)
    vertices, undone, crossed, tree = undo_crossings(surface, moved, limit_mm)
    moved = vertices - surface.vertices
    length, normals = np.linalg.norm(moved, axis=1), vertex_normals(surface)
    left = targets.away - (moved[targets.vertex] * targets.normal).sum(axis=1)
    # I rilievi oltre il limite restano interi: contarli farebbe sembrare ondulato un piano che non lo è.
    plain = targets.shift == targets.away
    before, after = (float(np.sqrt(np.mean(away[plain] ** 2))) if plain.any() else None for away in (targets.away, left))
    weights = surface.vertex_area[targets.vertex]
    on_plane = [float(weights[np.abs(away) <= ON_PLANE_MM].sum() / weights.sum()) if planes else None for away in (targets.away, left)]
    metrics = {
        "limit_mm": limit_mm,
        "curves": curves,
        "planes": len(planes),
        "planes_area_ratio": float(surface.areas[flat].sum() / surface.areas.sum()),
        "planes_levelled": targets.levelled,
        "planes_rms_before_mm": before,
        "planes_rms_after_mm": after,
        "on_plane_before_ratio": on_plane[0],
        "on_plane_after_ratio": on_plane[1],
        # Quasi piane, ma da spostare oltre il limite: restano com'erano.
        "bent_planes": [
            {"area_mm2": plane.area, "needed_mm": plane.needed_mm, "normal": plane.normal.tolist(), "center_mm": surface.tile_center[middle(surface, plane)].tolist()}
            for plane in sorted(bent, key=lambda plane: -plane.area)
        ],
        "smooth_angle_deg": None if angle is None else float(np.degrees(angle)),
        "untangled_faces": undone,
        "mean_mm": float(surface.vertex_area @ length / surface.vertex_area.sum()),
        "p99_mm": quantile(length, surface.vertex_area, 0.99),
        "max_mm": float(length.max()),
        "max_at_mm": vertices[length.argmax()].tolist(),
        "max_normal": normals[length.argmax()].tolist(),
    }
    return Flattened(trimesh.Trimesh(vertices, surface.faces, process=False), (moved * normals).sum(axis=1), metrics, crossed, tree)


def middle(surface: Surface, plane: Plane) -> int:
    """La tessera più vicina al centro della zona: il centro vero può cadere in un foro."""
    centers, areas = surface.tile_center[plane.tiles], surface.tile_area[plane.tiles]
    return plane.tiles[np.linalg.norm(centers - areas @ centers / areas.sum(), axis=1).argmin()]
