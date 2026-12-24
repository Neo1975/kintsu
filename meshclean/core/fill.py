"""Buchi delle mesh aperte: tappa ogni anello di bordo con la superficie più piccola possibile.

Il tappo usa solo i vertici del bordo: la superficie già presente non si muove. Su una base
aperta viene piatto; su una superficie curva resta piatto anche lì e viene segnalato.
"""

import heapq
from dataclasses import dataclass, field

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from .diagnose import as_arrays
from .orient import orient
from .repair import FOLD_COSINE, MIN_CAP_SHAPE, cap
from .topology import build_edges, compact, corner_fans, cross_products, label_graph

# Oltre questo numero di lati si ritagliano prima i triangoli facili lungo il bordo.
MAX_DIRECT_SIDES = 300
# Un triangolo che di fronte è più sottile di così è solo una linea.
MIN_SEEN_SHAPE = 1e-7
# Se ne restano più di così il bordo è troppo contorto: si passa agli spicchi attorno al centro.
MAX_CLIPPED_SIDES = 700
# Un pezzo chiuso dai tappi è un foglio se lo spessore medio sta sotto questa frazione del suo lato.
SHEET_RATIO = 0.01
# I fogli più piccoli di questa frazione del modello sono frammenti da togliere. Gli altri si segnalano.
MAX_SCRAP_SIZE = 0.01
# Un bordo è la bocca di un tunnel se la parete sale di almeno tanto (seno) verso il lato del tappo.
MOUTH_SLOPE = 0.3
# La bocca sta sul fondo aperto se dista dal suo piano meno di questa frazione del diametro del fondo.
SAME_PLANE = 0.05


def boundary_loops(faces: np.ndarray, n_vertices: int) -> tuple[list[tuple[np.ndarray, np.ndarray]], int]:
    """Anelli di bordo senza vertici ripetuti, nel verso dei lati del tappo.

    Di ogni anello dà i vertici e la faccia sul lato che parte da ognuno. Restituisce anche
    quanti spigoli di bordo non formano un anello.
    """
    edges = build_edges(faces, n_vertices)
    open_halves = edges.order[edges.starts[edges.counts == 1]]
    if len(open_halves) == 0:
        return [], 0
    corners = np.asarray(faces).T.ravel()
    # Dove due bordi si toccano in un vertice, il ventaglio dice da che parte si prosegue.
    fan = corner_fans(edges)[1]
    # La faccia va da a verso b, il tappo da b verso a.
    begin, end = (open_halves + edges.n_faces) % len(corners), open_halves
    following = {}
    for key, half in zip(fan[begin].tolist(), range(len(begin))):
        following.setdefault(key, []).append(half)
    after = fan[end].tolist()
    start_vertex, face = corners[begin].tolist(), (open_halves % edges.n_faces).tolist()
    loops, used, stray = [], np.zeros(len(begin), dtype=bool), 0
    for first in range(len(begin)):
        path, half = [], first
        while half is not None and not used[half]:
            used[half] = True
            path.append(half)
            half = next((item for item in following.get(after[half], ()) if not used[item]), None)
        if not path:
            continue
        if after[path[-1]] != fan[begin[first]]:
            stray += len(path)
            continue
        # Un vertice toccato due volte divide l'anello in due.
        stack, place = [], {}
        for half in path:
            vertex = start_vertex[half]
            if vertex in place:
                cut = place[vertex]
                loops.append(stack[cut:])
                for gone, _ in stack[cut:]:
                    del place[gone]
                del stack[cut:]
            place[vertex] = len(stack)
            stack.append((vertex, face[half]))
        loops.append(stack)
    return [tuple(np.array(loop).T) for loop in loops if len(loop) > 2], stray


def unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1), np.finfo(float).tiny)[:, None]


@dataclass
class Rim:
    """Un bordo da tappare: vertici, e faccia sul lato che parte da ognuno (-1 se il lato è un taglio)."""

    loop: np.ndarray
    beside: np.ndarray
    tunnels: list = field(default_factory=list)  # bordi dei tunnel che sbucano nel tappo

    def look(self, vertices: np.ndarray, faces: np.ndarray) -> None:
        """Misura il piano del bordo e quanto la parete sta dal lato verso cui guarda il tappo."""
        points = vertices[self.loop]
        self.center = points.mean(axis=0)
        around = np.cross(points - self.center, np.roll(points, -1, axis=0) - self.center).sum(axis=0)
        self.area = np.linalg.norm(around) / 2
        self.axis = unit(around[None])[0]
        self.reach = np.linalg.norm(points - self.center, axis=1).max()
        wall = vertices[faces[self.beside]].mean(axis=1) - (points + np.roll(points, -1, axis=0)) / 2
        self.slope = float((unit(wall) @ self.axis).mean())
        # Due assi nel piano, per guardare il bordo di fronte.
        side = np.eye(3)[np.abs(self.axis).argmin()]
        first = unit(np.cross(self.axis, side)[None])[0]
        self.plane = np.column_stack([first, np.cross(self.axis, first)])

    def contains(self, vertices: np.ndarray, other: "Rim") -> bool:
        """Vero se l'altro bordo sta nel piano di questo, dentro il suo contorno."""
        points = vertices[other.loop] - self.center
        if self.axis @ other.axis > -0.9 or np.abs(points @ self.axis).max() > SAME_PLANE * 2 * self.reach:
            return False
        x, y = (points @ self.plane)[:, :, None].transpose(1, 0, 2)
        outline = (vertices[self.loop] - self.center) @ self.plane
        (ax, ay), (bx, by) = outline.T, np.roll(outline, -1, axis=0).T
        # Un punto è dentro se una semiretta attraversa il contorno un numero dispari di volte.
        spans = (ay > y) != (by > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            crossed = spans & (x < ax + (y - ay) * (bx - ax) / (by - ay))
        return bool((crossed.sum(axis=1) % 2 == 1).all())

    def joined(self, vertices: np.ndarray) -> "Rim":
        """Un solo anello: ogni tunnel si collega al bordo con un taglio nel punto più vicino."""
        loop, beside, waiting = self.loop, self.beside, list(self.tunnels)
        while waiting:
            tree = cKDTree(vertices[loop])
            found = [tree.query(vertices[rim.loop]) for rim in waiting]
            nearest = min(range(len(waiting)), key=lambda index: found[index][0].min())
            rim, (distance, place) = waiting.pop(nearest), found[nearest]
            j = int(distance.argmin())
            i, size = int(place[j]), len(rim.loop)
            turn = np.r_[np.arange(j, size), np.arange(j + 1)]
            loop = np.concatenate([loop[: i + 1], rim.loop[turn], loop[i:]])
            beside = np.concatenate([beside[:i], [-1], rim.beside[turn[:-1]], [-1], beside[i:]])
        return Rim(loop, beside)


def nest(rims: list[Rim], vertices: np.ndarray, faces: np.ndarray) -> list[Rim]:
    """Assegna le bocche dei tunnel al fondo aperto in cui sbucano: il tappo ci girerà attorno."""
    for rim in rims:
        rim.look(vertices, faces)
    mouths = [rim for rim in rims if rim.slope > MOUTH_SLOPE]
    bases = [rim for rim in rims if rim.slope < -MOUTH_SLOPE]
    for mouth in mouths:
        around = [base for base in bases if base.area > mouth.area and base.contains(vertices, mouth)]
        if around:
            min(around, key=lambda base: base.area).tunnels.append(mouth)
    inside = {id(mouth) for base in bases for mouth in base.tunnels}
    return [rim for rim in rims if id(rim) not in inside]


class Filler:
    """Costruisce i tappi uno alla volta, senza ripetere spigoli che esistono già."""

    def __init__(self, vertices: np.ndarray, faces: np.ndarray):
        self.vertices, self.faces, self.n = vertices, faces, len(vertices)
        ends = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        self.keys = np.sort(self.key(ends[:, 0], ends[:, 1]))
        self.drawn, self.caps, self.middles, self.filled = set(), [], [], []

    def key(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.minimum(a, b) * self.n + np.maximum(a, b)

    def close(self, rim: Rim) -> None:
        if rim.tunnels:
            whole = rim.joined(self.vertices)
            triangles = self.triangles(whole, rim)
            if triangles is not None:
                self.add(rim, whole.loop[triangles])
                return
        # Anche i tunnel si tappano uno per uno: meglio di una superficie aperta.
        for alone in (rim, *rim.tunnels):
            triangles = self.triangles(alone, alone)
            if triangles is None:  # le diagonali esistono già tutte: spicchi attorno a un punto nuovo
                middle = np.full(len(alone.loop), self.n + len(self.middles))
                self.middles.append(alone.center)
                self.add(alone, np.column_stack([alone.loop, np.roll(alone.loop, -1), middle]), tunnels=0)
            else:
                self.add(alone, alone.loop[triangles], tunnels=0)

    def exists(self, keys: np.ndarray) -> np.ndarray:
        """Vero per gli spigoli già nella mesh o in un tappo."""
        found = self.keys[np.minimum(np.searchsorted(self.keys, keys), len(self.keys) - 1)] == keys
        return found | np.isin(keys, list(self.drawn)) if self.drawn else found

    def triangles(self, rim: Rim, front: Rim) -> np.ndarray | None:
        """Triangoli del tappo, come posizioni nell'anello. None se ripeterebbe uno spigolo.

        front: il bordo da cui si prende il piano, diverso da rim solo se ci sono tunnel.
        """
        normals = unit(cross_products(self.vertices, self.faces[rim.beside])) * (rim.beside >= 0)[:, None]
        rest, clipped, normals = self.clip(rim.loop, normals, front)
        if len(rest) > MAX_CLIPPED_SIDES:
            return None
        triangles = rest[:0].reshape(0, 3)
        if len(rest) > 2:
            loop = rim.loop[rest]
            triangles = cap(self.vertices[loop], self.exists(self.key(loop[:, None], loop)), normals)
            if triangles is None:
                return None
            triangles = rest[triangles]
        triangles = np.concatenate([clipped, triangles])
        corners = rim.loop[triangles]
        sides = self.key(corners, np.roll(corners, -1, axis=1)).ravel()
        inner, count = np.unique(sides, return_counts=True)
        if count.max() > 2:
            return None
        self.drawn.update(inner[count == 2].tolist())
        return triangles

    def clip(self, loop: np.ndarray, normals: np.ndarray, front: Rim) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Ritaglia triangoli lungo un bordo con troppi lati, i più regolari per primi.

        Visto di fronte, un triangolo va bene se non copre altri vertici del bordo. Restituisce
        le posizioni rimaste nell'anello, i triangoli e le normali accanto ai lati rimasti.
        """
        n = len(loop)
        triangles, normals = [], normals.copy()
        if n <= MAX_DIRECT_SIDES:
            return np.arange(n), np.zeros((0, 3), dtype=np.int64), normals
        points, flat = self.vertices[loop], (self.vertices[loop] - front.center) @ front.plane
        before, after = list(range(-1, n - 1)), [*range(1, n), 0]
        before[0] = n - 1
        alive, version, queue = np.ones(n, dtype=bool), [0] * n, []

        def propose(j):
            i, k = before[j], after[j]
            version[j] += 1
            cross = np.cross(points[j] - points[i], points[k] - points[i])
            area = np.linalg.norm(cross)
            squares = ((points[j] - points[i]) ** 2 + (points[k] - points[j]) ** 2 + (points[i] - points[k]) ** 2).sum()
            if area <= MIN_SEEN_SHAPE * squares:
                return
            folded = min(normals[i] @ cross, normals[j] @ cross) < FOLD_COSINE * area
            # Conta l'area vista di fronte: un triangolo quasi di taglio va per ultimo.
            shape, upright = cross @ front.axis / squares, False
            if abs(shape) <= MIN_SEEN_SHAPE and not folded:
                # Tutto di taglio e non ripiegato: riempie un dente nel bordo di una parete dritta.
                shape, upright = area / squares, True
            if shape > MIN_SEEN_SHAPE:
                # Quelli ripiegati sulla parete servono solo se non c'è altro.
                heapq.heappush(queue, (-shape * (MIN_CAP_SHAPE if folded else 1), j, version[j], upright, tuple(cross / area)))

        def covers(i, j, k):
            """Vero se il triangolo contiene altri vertici del bordo."""
            corners = flat[[i, j, k]]
            inside = alive.copy()
            for start, stop in zip(corners, np.roll(corners, -1, axis=0)):
                side = stop - start
                # I vertici doppi dei tagli stanno sugli angoli: non contano.
                inside &= side[0] * (flat[:, 1] - start[1]) - side[1] * (flat[:, 0] - start[0]) >= 0
                inside &= (flat != start).any(axis=1)
            return inside.any()

        left, waiting, progress = n, range(n), True
        while left > MAX_DIRECT_SIDES and progress:
            # Un triangolo scartato perché copriva un vertice può andare bene più tardi.
            progress = False
            for j in waiting:
                propose(j)
            while queue and left > MAX_DIRECT_SIDES:
                _, j, stamp, upright, normal = heapq.heappop(queue)
                i, k = before[j], after[j]
                if not alive[j] or stamp != version[j] or not upright and covers(i, j, k) or self.exists(self.key(loop[[i]], loop[[k]]))[0]:
                    continue
                triangles.append((i, j, k))
                alive[j], after[i], before[k], normals[i] = False, k, i, normal
                left, progress = left - 1, True
                propose(i)
                propose(k)
            waiting = np.flatnonzero(alive).tolist()
        rest = np.flatnonzero(alive)
        return rest, np.array(triangles, dtype=np.int64).reshape(-1, 3), normals[rest]

    def add(self, rim: Rim, triangles: np.ndarray, tunnels: int | None = None) -> None:
        self.caps.append(triangles)
        points = self.vertices[rim.loop]
        cross = cross_products(np.vstack([self.vertices, *self.middles]), triangles)
        self.filled.append({
            "perimeter_mm": float(np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1).sum()),
            "area_mm2": float(np.linalg.norm(cross, axis=1).sum() / 2), "edges": len(points),
            "center_mm": rim.center.tolist(),
            "tunnels": len(rim.tunnels) if tunnels is None else tunnels, "vertex": int(rim.loop[0]),
        })


def fill_holes(mesh: trimesh.Trimesh) -> tuple[trimesh.Trimesh, dict]:
    """Chiude gli anelli di bordo. Restituisce la mesh e l'elenco dei tappi, dal più grande."""
    vertices, faces = as_arrays(mesh)
    loops, stray = boundary_loops(faces, len(vertices))
    filler = Filler(vertices, faces)
    for rim in nest([Rim(*loop) for loop in loops], vertices, faces):
        filler.close(rim)
    filled, stops = filler.filled, len(faces) + np.cumsum([0] + [len(triangles) for triangles in filler.caps])
    vertices, faces = np.vstack([vertices, *filler.middles]), np.concatenate([faces, *filler.caps])
    # Con un buco grande il volume, e quindi il verso, si conosce solo ora.
    faces, _ = orient(vertices, faces)
    for item, start, stop in zip(filled, stops, stops[1:]):
        item["axis"] = unit(cross_products(vertices, faces[start:stop]).sum(axis=0)[None])[0].tolist()
    vertices, faces, filled, scraps, sheets = drop_scraps(vertices, faces, filled)
    filled.sort(key=lambda item: -item["perimeter_mm"])
    metrics = {"filled": filled, "stray_edges": stray, "scraps_removed": scraps, "sheets": sheets}
    # Precisione dell'STL: così i controlli valgono anche per il file scritto.
    return trimesh.Trimesh(vertices.astype(np.float32), faces, process=False), metrics


def drop_scraps(vertices: np.ndarray, faces: np.ndarray, filled: list[dict]) -> tuple:
    """Tra i pezzi appena chiusi toglie i frammenti minuscoli e trova i fogli senza spessore."""
    count, label = label_graph(np.concatenate([faces[:, :2], faces[:, 1:]]), len(vertices))
    piece = label[[item.pop("vertex") for item in filled]] if filled else np.zeros(0, dtype=np.int64)
    low, high = np.full((count, 3), np.inf), np.full((count, 3), -np.inf)
    np.minimum.at(low, label, vertices)
    np.maximum.at(high, label, vertices)
    extent, middle = (high - low).max(axis=1), (high + low) / 2
    cross, owner = cross_products(vertices, faces), label[faces[:, 0]]
    area = np.bincount(owner, weights=np.linalg.norm(cross, axis=1), minlength=count) / 2
    volume = np.bincount(owner, weights=((vertices[faces[:, 0]] - middle[owner]) * cross).sum(axis=1), minlength=count) / 6
    sheet = np.zeros(count, dtype=bool)
    sheet[piece] = True
    sheet &= 2 * np.abs(volume) < SHEET_RATIO * extent * area
    scrap = sheet & (extent < MAX_SCRAP_SIZE * np.ptp(vertices, axis=0).max())
    sheets = [{"center_mm": middle[i].tolist(), "size_mm": float(extent[i])} for i in np.flatnonzero(sheet & ~scrap)]
    if scrap.any():
        vertices, faces = compact(vertices, faces[~scrap[owner]])
    return vertices, faces, [item for item, gone in zip(filled, scrap[piece]) if not gone], int(scrap.sum()), sheets
