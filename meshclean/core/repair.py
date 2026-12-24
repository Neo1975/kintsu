"""Riparazione locale: scioglie gli incroci e chiude i fori passanti scelti, uno per uno.

Fuori dalle zone riparate la superficie resta identica. Quando una riparazione non riesce
senza creare altri difetti, la zona resta com'era e viene segnalata.
"""

import heapq
from itertools import chain

import igl
import numpy as np
import trimesh
from scipy.sparse import coo_matrix, csr_matrix, diags
from scipy.spatial import cKDTree

from .diagnose import as_arrays, self_intersections
from .holes import describe
from .topology import build_edges, compact, corner_fans, cross_products, label_graph, vertex_sum

# Il tappo sta alla bocca del tunnel, cioè dove la sezione supera di tanto il punto più stretto.
# Il secondo valore serve se con il primo non c'è spazio per due tappi.
MOUTH_RATIOS = (1.5, 3.0)
# Sui fori larghi conta questo allargamento, moltiplicato per lo stesso valore.
MOUTH_EXTRA_MM = 1.0
# Distanza dall'anello entro cui si cerca la bocca. Oltre, il tappo resta dentro il tunnel.
SEARCH_MM = 45.0
# Tentativi con tappi via via più vicini al punto più stretto.
MAX_CAP_TRIALS = 12
# Oltre questo numero di lati un tappo richiederebbe troppo tempo.
MAX_CAP_SIDES = 600
MIN_CAP_SHAPE = 1e-4
CAP_SHAPE_WEIGHT = 0.02
# Un triangolo che si ripiega sulla faccia accanto oltre questo angolo (150 gradi) costa molto di più.
FOLD_COSINE = -0.87
FOLD_WEIGHT = 1.0
# Peso della forma quando il tappo chiude un bordo irregolare: più alto, lo farebbe ripiegare.
RIM_SHAPE_WEIGHT = 2e-4
# Oltre questo numero di facce difettose lo scioglimento locale non è adatto.
MAX_UNTANGLED = 5_000
# Attorno a facce enormi la zona da guardare sarebbe troppo grande, e spostare un vertice non basta.
MAX_ZONE_FACES = 20_000
# Anelli di facce attorno a un incrocio che si possono spostare, un tentativo per ogni valore.
UNTANGLE_RINGS = (1, 2, 4)
SMOOTH_STEPS = 24
# Spostamento massimo ammesso: oltre non è un ritocco ma una deformazione. Da tarare.
MAX_SHIFT_MM = 0.1
# Una punta strozzata si ritira di questa frazione della distanza dai vertici vicini.
PINCH_RETREAT = 0.2


def count_crossed(vertices: np.ndarray, faces: np.ndarray) -> int:
    """Facce incrociate in una zona, anche aperta."""
    vertices, faces = compact(vertices, faces)
    tree = igl.AABB()
    vertices, faces = np.ascontiguousarray(vertices), np.ascontiguousarray(faces)
    tree.init(vertices, faces)
    return self_intersections(vertices, faces, build_edges(faces, len(vertices)), tree)["self_intersecting_faces"]


def touching(faces: np.ndarray, marked: np.ndarray) -> np.ndarray:
    """Facce con almeno un vertice segnato."""
    return np.flatnonzero(marked[faces[:, 0]] | marked[faces[:, 1]] | marked[faces[:, 2]])


# --- incroci -----------------------------------------------------------------------------


def split_pinches(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Stacca le punte che si toccano in un solo vertice e le ritira appena."""
    count, corner = corner_fans(build_edges(faces, len(vertices)))
    origin = np.empty(count, dtype=np.int64)
    origin[corner] = faces.T.ravel()
    fans = np.bincount(origin)
    if fans.max() == 1:
        return vertices, faces, 0
    faces = corner.reshape(3, -1).T
    split = np.flatnonzero(fans[origin] > 1)
    vertices = vertices[origin]
    result = vertices.copy()
    marked = np.zeros(count, dtype=bool)
    marked[split] = True
    near = faces[touching(faces, marked)]
    for vertex in split:
        ring = np.setdiff1d(near[(near == vertex).any(axis=1)], [vertex])
        result[vertex] += PINCH_RETREAT * (vertices[ring].mean(axis=0) - vertices[vertex])
    return result, faces, int((fans > 1).sum())


def relax(vertices: np.ndarray, faces: np.ndarray, bad: np.ndarray, rings: int, clean) -> np.ndarray | None:
    """Cerca nuove posizioni attorno alle facce bad per cui clean è vera. Agisce su una zona."""
    n = len(vertices)
    moving = np.zeros(n, dtype=bool)
    moving[faces[bad]] = True
    depth = np.where(moving, 0, rings + 1)
    for step in range(1, rings + 1):
        grown = np.zeros(n, dtype=bool)
        grown[faces[touching(faces, moving)]] = True
        depth[grown & ~moving] = step
        moving |= grown
    active = np.flatnonzero(moving)
    ends = build_edges(faces, n).ends
    links = coo_matrix((np.ones(2 * len(ends)), (np.r_[ends[:, 0], ends[:, 1]], np.r_[ends[:, 1], ends[:, 0]])), shape=(n, n)).tocsr()
    mean = (diags(1 / np.maximum(np.asarray(links.sum(axis=1)).ravel(), 1)) @ links)[active]
    moved = vertices.copy()
    for step in range(1, SMOOTH_STEPS + 1):
        moved[active] = 0.5 * moved[active] + 0.5 * (mean @ moved)
        if step % 3 == 0 and clean(moved):
            return moved
    # Due superfici che si sfiorano non si separano lisciandole: si allontanano lungo la normale.
    normals = vertex_sum(cross_products(vertices, faces), faces, n)
    normals /= np.maximum(np.linalg.norm(normals, axis=1), np.finfo(float).tiny)[:, None]
    edge = np.median(np.linalg.norm(vertices[ends[:, 0]] - vertices[ends[:, 1]], axis=1))
    fade = (1 - depth[active] / (rings + 1))[:, None]
    for distance in (0.05, 0.1, 0.2, 0.4):
        for sign in (-1, 1):
            moved = vertices.copy()
            moved[active] += sign * distance * edge * fade * normals[active]
            if clean(moved):
                return moved
    return None


def untangle(mesh: trimesh.Trimesh, crossed: np.ndarray, degenerate: np.ndarray, max_shift_mm: float = MAX_SHIFT_MM) -> tuple[trimesh.Trimesh, dict]:
    """Scioglie facce incrociate, facce ad area nulla e vertici strozzati, spostando pochi vertici."""
    vertices, faces = as_arrays(mesh)
    vertices, faces, pinches = split_pinches(vertices, faces)
    metrics = {"pinches_split": pinches, "spots": 0, "spots_failed": 0, "max_shift_mm": 0.0}
    bad = np.union1d(crossed, degenerate)
    if len(bad) == 0 and pinches == 0:
        return mesh, metrics
    if len(bad):
        # Facce vicine si sistemano insieme: si uniscono quelle con vertici a meno di pochi spigoli.
        corners = vertices[faces[bad]]
        middle = corners.mean(axis=1)
        reach = np.linalg.norm(corners - middle[:, None], axis=2).max(axis=1)
        close = np.linalg.norm(middle[:, None] - middle[None], axis=2) <= 4 * np.maximum(reach[:, None], reach[None])
        count, label = label_graph(np.argwhere(close), len(bad))
        vertices = vertices.copy()
        for spot in range(count):
            group = bad[label == spot]
            points = vertices[faces[group]].reshape(-1, 3)
            center = points.mean(axis=0)
            radius = np.linalg.norm(points - center, axis=1).max()
            for rings in UNTANGLE_RINGS:
                size = radius + 4 * (rings + 2) * reach[label == spot].max()
                zone = touching(faces, np.linalg.norm(vertices - center, axis=1) <= size)
                if len(zone) > MAX_ZONE_FACES:
                    metrics["spots_failed"] += 1
                    break
                used, local = np.unique(faces[zone], return_inverse=True)
                local, members = local.reshape(-1, 3), np.searchsorted(zone, group)
                alone = np.isin(zone, np.setdiff1d(bad, group), invert=True)

                def clean(points):
                    if np.linalg.norm(points - vertices[used], axis=1).max() > max_shift_mm:
                        return False
                    # Le altre facce difettose della zona si sistemano al loro turno.
                    cross = cross_products(points, local[members])
                    sides = ((points[local[members]] - np.roll(points[local[members]], 1, axis=1)) ** 2).sum(axis=2).max(axis=1)
                    return (np.linalg.norm(cross, axis=1) > 1e-3 * sides).all() and count_crossed(points, local[alone]) == 0

                moved = relax(vertices[used], local, members, rings, clean)
                if moved is not None:
                    metrics["max_shift_mm"] = max(metrics["max_shift_mm"], float(np.linalg.norm(moved - vertices[used], axis=1).max()))
                    vertices[used] = moved
                    metrics["spots"] += 1
                    break
            else:
                metrics["spots_failed"] += 1
    return trimesh.Trimesh(vertices.astype(np.float32), faces, process=False), metrics


# --- fori --------------------------------------------------------------------------------


def cap(points: np.ndarray, forbidden: np.ndarray, beside: np.ndarray | None = None) -> np.ndarray | None:
    """Triangoli di area quasi minima che chiudono un poligono nello spazio.

    forbidden segna le diagonali non ammesse, perché quello spigolo esiste già altrove.
    beside serve per i bordi irregolari: normale unitaria della faccia già presente su ogni lato,
    da i a i + 1, zero se non c'è. Con questa il tappo evita di ripiegarsi.
    """
    n = len(points)
    shape_weight = CAP_SHAPE_WEIGHT if beside is None else RIM_SHAPE_WEIGHT
    axis = np.cross(points, np.roll(points, -1, axis=0)).sum(axis=0)
    cost = np.full((n, n), np.inf)
    pick = np.zeros((n, n), dtype=np.int64)
    cost[np.arange(n - 1), np.arange(1, n)] = 0
    for gap in range(2, n):
        i = np.arange(n - gap)
        k = i + gap
        middle = i[:, None] + np.arange(1, gap)
        side = points[middle] - points[i][:, None]
        base = (points[k] - points[i])[:, None]
        cross = np.cross(side, base)
        area = np.linalg.norm(cross, axis=2)
        squares = (side**2).sum(axis=2) + (base**2).sum(axis=2) + ((side - base) ** 2).sum(axis=2)
        # A parità di area contano i triangoli regolari; quelli ad area nulla sono esclusi.
        value = np.where(area > MIN_CAP_SHAPE * squares, area + shape_weight * squares, np.inf)
        if beside is not None:
            # Visti di fronte, i triangoli dovrebbero girare tutti nello stesso verso.
            backward = cross @ axis <= 0
            value[backward] += FOLD_WEIGHT * squares[backward]
            # Solo il primo e l'ultimo triangolo di ogni riga hanno un lato sul bordo.
            for place, near in ((0, i), (-1, k - 1)):
                folded = (cross[:, place] * beside[near]).sum(axis=1) < FOLD_COSINE * area[:, place]
                value[folded, place] += FOLD_WEIGHT * squares[folded, place]
        total = cost[i[:, None], middle] + cost[middle, k[:, None]] + value
        best = total.argmin(axis=1)
        value = total[i, best]
        if gap < n - 1:
            value = np.where(forbidden[i, k], np.inf, value)
        cost[i, k], pick[i, k] = value, middle[i, best]
    if not np.isfinite(cost[0, n - 1]):
        return None
    triangles, stack = [], [(0, n - 1)]
    while stack:
        i, k = stack.pop()
        if k - i < 2:
            continue
        j = int(pick[i, k])
        triangles.append((i, j, k))
        stack += [(i, j), (j, k)]
    return np.array(triangles, dtype=np.int64)


def drop_faces(mesh: trimesh.Trimesh, holes: list[dict], unwanted: np.ndarray) -> tuple[trimesh.Trimesh, list[dict]]:
    """Toglie gusci interi e i fori che ne facevano parte. Aggiorna gli indici degli altri."""
    vertices, faces = as_arrays(mesh)
    faces = np.delete(faces, unwanted, axis=0)
    used = np.zeros(len(vertices), dtype=bool)
    used[faces] = True
    number = np.cumsum(used) - 1
    holes = [{**hole, "loop_index": number[hole["loop_index"]]} for hole in holes if used[hole["loop_index"]].all()]
    return trimesh.Trimesh(vertices[used], number[faces], process=False), holes


class Front:
    """Un lato del taglio che avanza lungo il tunnel una faccia alla volta, restando un anello semplice.

    Ogni lato del poligono va da un vertice al successivo e la faccia ancora fuori lo
    percorre nello stesso verso.
    """

    def __init__(self, loop: list[int]):
        self.next = dict(zip(loop, loop[1:] + loop[:1]))
        self.open = True

    def polygon(self) -> list[int]:
        start = vertex = next(iter(self.next))
        result = [start]
        while (vertex := self.next[vertex]) != start:
            result.append(vertex)
        return result


def grow(patch: "Patch", loop: list[int], center: np.ndarray, radius: float, limit: float) -> tuple[list[list], list[list[int]]]:
    """Fa avanzare i due fronti dall'anello alle bocche, senza uscire dalla sfera data.

    Restituisce per ogni lato le tappe (poligono, facce tolte da quel lato) e le facce in ordine.
    """
    vertices = patch.vertices
    half, inner = {}, {}

    def across(a, b):
        """Faccia che percorre lo spigolo da a verso b, e il suo terzo vertice."""
        if (a, b) not in half:
            for index, corners in patch.around(a):
                place = corners.index(a)
                half[a, corners[place - 2]] = index, corners[place - 1]
        return half[a, b]

    def inside(vertex):
        if vertex not in inner:
            inner[vertex] = np.linalg.norm(vertices[vertex] - center) <= radius
        return inner[vertex]

    distance = {vertex: 0.0 for vertex in loop}
    fronts = [Front(loop), Front(loop[::-1])]
    touched, taken = set(loop), set()
    steps, removed = [[(front.polygon(), 0)] for front in fronts], [[], []]
    queue, order = [], 0

    def propose(side, a, b):
        nonlocal order
        face, v = across(a, b)
        if v not in distance or distance[v] > 0:
            reach = min(distance[a] + np.linalg.norm(vertices[v] - vertices[a]), distance[b] + np.linalg.norm(vertices[v] - vertices[b]))
            distance[v] = min(distance.get(v, np.inf), float(reach))
        order += 1
        heapq.heappush(queue, (max(distance[a], distance[b], distance[v]), order, side, face, a, b, v))

    for side, front in enumerate(fronts):
        for a, b in list(front.next.items()):
            propose(side, a, b)
    spacing = np.median(np.linalg.norm(vertices[loop] - vertices[np.roll(loop, -1)], axis=1))
    reached = [0.0, 0.0]
    while queue and (fronts[0].open or fronts[1].open):
        when, _, side, face, a, b, v = heapq.heappop(queue)
        front = fronts[side]
        if not front.open or face in taken or front.next.get(a) != b:
            continue
        if when > reached[side] + 0.5 * spacing:
            # Tappa: finché il poligono resta stretto si è ancora nel tunnel.
            polygon = front.polygon()
            reached[side] = when
            if describe(vertices[polygon])["diameter_mm"] > limit or len(polygon) > MAX_CAP_SIDES:
                front.open = False
                continue
            steps[side].append((polygon, len(removed[side])))
        if not (inside(a) and inside(b) and inside(v)):
            front.open = False
            continue
        if len(front.next) > 3 and front.next.get(b) == v:  # la faccia tocca due lati di fila
            front.next[a] = v
            del front.next[b]
            fresh = [(a, v)]
        elif len(front.next) > 3 and front.next.get(v) == a:
            front.next[v] = b
            del front.next[a]
            fresh = [(v, b)]
        elif v not in touched:
            front.next[a], front.next[v] = v, b
            touched.add(v)
            fresh = [(a, v), (v, b)]
        else:
            continue  # strozzerebbe l'anello: forse più avanti, da un altro lato
        taken.add(face)
        removed[side].append(face)
        for edge in fresh:
            propose(side, *edge)
    return steps, removed


class Patch:
    """Mesh da modificare poche facce alla volta, con ricerche che costano quanto la zona guardata.

    Le facce aggiunte hanno indici dopo quelle originali. I vertici non cambiano.
    """

    def __init__(self, mesh: trimesh.Trimesh):
        self.vertices, self.original = as_arrays(mesh)
        n = len(self.original)
        corners = self.original.ravel()
        # Facce attorno a ogni vertice, in ordine: le righe di una matrice vertici x facce.
        incidence = csr_matrix((np.ones(3 * n, dtype=np.int8), corners, np.arange(0, 3 * n + 1, 3)), shape=(n, len(self.vertices))).tocsc()
        self.first, self.incident = incidence.indptr, incidence.indices
        self.alive = np.ones(n, dtype=bool)
        self.added, self.added_at = {}, {}
        self.next_face = n
        self.tree = cKDTree(self.vertices)

    def around(self, vertex: int) -> list[tuple[int, list[int]]]:
        """Facce attorno a un vertice: indice e vertici."""
        index = self.incident[self.first[vertex] : self.first[vertex + 1]]
        index = index[self.alive[index]]
        return list(zip(index.tolist(), self.original[index].tolist())) + [(face, self.added[face]) for face in self.added_at.get(vertex, ())]

    def touching(self, vertices: np.ndarray, without: set = frozenset()) -> np.ndarray:
        """Vertici delle facce che toccano quelli dati, in ordine di indice."""
        vertices = np.asarray(vertices, dtype=np.int64)
        start, counts = self.first[vertices].astype(np.int64), np.diff(self.first)[vertices]
        index = self.incident[np.repeat(start - np.r_[0, np.cumsum(counts)[:-1]], counts) + np.arange(counts.sum())]
        index = np.unique(index[self.alive[index]])
        if without:
            index = index[~np.isin(index, list(without))]
        added = sorted(set(chain.from_iterable(self.added_at.get(vertex, ()) for vertex in vertices.tolist())) - without) if self.added else []
        return np.concatenate([self.original[index], np.array([self.added[face] for face in added], dtype=np.int64).reshape(-1, 3)])

    def replace(self, gone: list[int], new: np.ndarray) -> np.ndarray:
        """Toglie e aggiunge facce. Restituisce i vertici delle facce tolte."""
        corners = [self.added[face] if face in self.added else self.original[face].tolist() for face in gone]
        for face in gone:
            if face in self.added:
                for vertex in self.added.pop(face):
                    self.added_at[vertex].remove(face)
            else:
                self.alive[face] = False
        for triangle in new.tolist():
            self.added[self.next_face] = triangle
            for vertex in triangle:
                self.added_at.setdefault(vertex, []).append(self.next_face)
            self.next_face += 1
        return np.unique(np.array(corners, dtype=np.int64))

    @property
    def faces(self) -> np.ndarray:
        return np.concatenate([self.original[self.alive], np.array(list(self.added.values()), dtype=np.int64).reshape(-1, 3)])


class Closer(Patch):
    """Chiude i fori su una copia della mesh. Gli indici dei vertici non cambiano fino alla fine."""

    def close(self, loop: np.ndarray) -> dict | None:
        """Riempie il tunnel attorno a un anello. None se non ci riesce senza creare difetti."""
        points = self.vertices[loop]
        center = points.mean(axis=0)
        size = np.linalg.norm(points - center, axis=1).max()
        narrow = describe(points)["diameter_mm"]
        corners = self.vertices[self.touching(loop)]
        spacing = np.median(np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2))
        for ratio in MOUTH_RATIOS:
            limit = max(narrow + min((ratio - 1) * narrow, ratio * MOUTH_EXTRA_MM), narrow + ratio * spacing)
            if done := self.place_caps(*grow(self, loop.tolist(), center, size + SEARCH_MM, limit)):
                return done
        return None

    def place_caps(self, steps, removed) -> dict | None:
        """Mette un tappo per lato, il più vicino possibile alla bocca, e aggiorna la mesh."""
        def candidates(side):
            last = len(steps[side]) - 1
            for step in np.unique(np.linspace(last, 0, min(last + 1, MAX_CAP_TRIALS)).astype(int))[::-1]:
                polygon, count = steps[side][step]
                gone = set(removed[side][:count])
                new = self.make_cap(polygon, gone)
                if new is not None and self.is_clean(gone, new, [polygon]):
                    yield polygon, count, new

        # I tappi larghi costano: il successivo si calcola solo se il precedente non va.
        waiting, good = [candidates(0), candidates(1)], [[], []]
        for one, two in ((0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (2, 0), (1, 2), (2, 1), (2, 2)):
            for side, wanted in enumerate((one, two)):
                while len(good[side]) <= wanted and (found := next(waiting[side], None)):
                    good[side].append(found)
            if not good[0] or not good[1]:
                return None
            if one >= len(good[0]) or two >= len(good[1]):
                continue
            chosen = good[0][one], good[1][two]
            polygons = [polygon for polygon, _, _ in chosen]
            if set(polygons[0]) & set(polygons[1]):
                continue  # i due tappi si toccherebbero
            gone = removed[0][: chosen[0][1]] + removed[1][: chosen[1][1]]
            new = np.concatenate([triangles for _, _, triangles in chosen])
            if self.is_clean(set(gone), new, polygons):
                return {"removed": self.replace(gone, new), "polygons": [np.array(polygon) for polygon in polygons]}
        return None

    def make_cap(self, polygon: list[int], gone: set[int]) -> np.ndarray | None:
        ring = np.array(polygon[::-1])  # verso opposto alle facce che restano
        order = np.argsort(ring)
        sides = self.touching(ring, gone)[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
        place = order[np.minimum(np.searchsorted(ring[order], sides), len(ring) - 1)]
        place = place[(ring[place] == sides).all(axis=1)]
        forbidden = np.zeros((len(ring), len(ring)), dtype=bool)
        forbidden[place[:, 0], place[:, 1]] = forbidden[place[:, 1], place[:, 0]] = True
        triangles = cap(self.vertices[ring], forbidden)
        return None if triangles is None else ring[triangles]

    def is_clean(self, gone: set[int], new: np.ndarray, polygons: list) -> bool:
        """Vero se i tappi non attraversano la superficie attorno."""
        near = []
        for polygon in polygons:
            points = self.vertices[polygon]
            center = points.mean(axis=0)
            near += self.tree.query_ball_point(center, 1.5 * np.linalg.norm(points - center, axis=1).max())
        around = self.touching(np.unique(near), gone)
        used, faces = np.unique(np.concatenate([around, new]), return_inverse=True)
        faces = faces.reshape(-1, 3)
        crossed = count_crossed(self.vertices[used], faces)
        # Gli incroci che c'erano già non contano.
        return crossed == 0 or crossed <= count_crossed(self.vertices[used], faces[: len(around)])


def reroute(loop: np.ndarray, closed: dict) -> np.ndarray | None:
    """Fa girare attorno ai tappi un anello che passava nella zona tolta. None se non si può."""
    corners = [polygon.tolist() for polygon in closed["polygons"]]
    outline = [{vertex: i for i, vertex in enumerate(polygon)} for polygon in corners]
    gone = set(closed["removed"].tolist()) - set(outline[0]) - set(outline[1])
    path = loop.tolist()
    outside = [i for i, vertex in enumerate(path) if vertex not in gone and not any(vertex in ring for ring in outline)]
    if not outside:
        return None
    path = path[outside[0]:] + path[: outside[0]]
    result, i = [], 0
    while i < len(path):
        sides = [side for side in (0, 1) if path[i] in outline[side]]
        if not sides:
            if path[i] in gone:
                return None
            result.append(path[i])
            i += 1
            continue
        # Dall'ingresso all'ultimo vertice consecutivo nella zona: si va lungo il bordo del tappo.
        stop = i
        while stop + 1 < len(path) and (path[stop + 1] in gone or any(path[stop + 1] in ring for ring in outline)):
            stop += 1
        polygon, ring = corners[sides[0]], outline[sides[0]]
        if path[stop] not in ring:
            return None  # entra da una bocca ed esce dall'altra
        start, end, n = ring[path[i]], ring[path[stop]], len(polygon)
        ahead = (end - start) % n
        step = 1 if ahead <= n - ahead else -1
        result += [polygon[(start + step * k) % n] for k in range(min(ahead, n - ahead) + 1)]
        i = stop + 1
    return np.array(result) if len(set(result)) == len(result) >= 3 else None


def close_holes(mesh: trimesh.Trimesh, holes: list[dict]) -> tuple[trimesh.Trimesh, list[int], list[int], list[int]]:
    """Chiude i fori con defect vero. Restituisce la mesh e gli indici di chiusi, falliti e persi.

    Un foro è perso se il suo anello passava nella zona di un altro e non si riesce a
    seguirlo: bisogna misurare di nuovo. Gli anelli rimasti vengono aggiornati sul posto.
    """
    closer = Closer(mesh)
    closed, failed, lost = [], [], []
    order = sorted(range(len(holes)), key=lambda i: (not holes[i]["defect"], holes[i]["loop_mm"]))
    for position, index in enumerate(order):
        if not holes[index]["defect"]:
            break
        if index in lost:
            continue
        done = closer.close(holes[index]["loop_index"])
        if done is None:
            failed.append(index)
            continue
        closed.append(index)
        for other in order[:position] + order[position + 1:]:
            if other in closed or other in lost or not np.isin(holes[other]["loop_index"], done["removed"]).any():
                continue
            loop = reroute(holes[other]["loop_index"], done)
            if loop is None:
                lost.append(other)
            else:
                holes[other]["loop_index"] = loop
    faces = closer.faces
    used = np.zeros(len(closer.vertices), dtype=bool)
    used[faces] = True
    number = np.cumsum(used) - 1
    for index in set(range(len(holes))) - set(closed) - set(lost):
        holes[index]["loop_index"] = number[holes[index]["loop_index"]]
    vertices, faces = compact(closer.vertices, faces)
    return trimesh.Trimesh(vertices, faces, process=False), closed, failed, lost
