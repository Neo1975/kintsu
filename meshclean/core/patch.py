"""Ritagli di superficie a triangoli: portarli alla grandezza giusta e cucirne i bordi."""

import heapq

import numpy as np

from .fill import unit
from .topology import build_edges

# Giri di divisione: a ogni giro i lati troppo lunghi si dimezzano.
SPLIT_ROUNDS = 14
# Diradando un ritaglio spariscono i lati più corti di SHORT volte la grandezza voluta, senza farne di più lunghi di LONG.
SHORT, LONG = 0.75, 1.6
# Una faccia non deve girare oltre questo coseno, a meno che non fosse già una scheggia, né diventarlo.
# La qualità di un triangolo va da 0, piatto, a 1, equilatero.
TURN_COSINE = 0.8
SLIVER_QUALITY = 0.05
MIN_QUALITY = 0.15
# Un anello di bordo non scende sotto questo numero di vertici.
MIN_LOOP = 5
# Una diagonale si gira solo tra due facce quasi piane, con questo coseno.
FLAT_COSINE = 0.95
FLIP_ROUNDS = 3
# Due triangoli diventano un quad se nessun angolo si allontana troppo da quello retto (coseno).
SQUARE_COSINE = 0.8


def densify(vertices: np.ndarray, faces: np.ndarray, limit: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Divide i lati più lunghi di limit, dato per ogni vertice. La superficie non cambia e non restano fessure."""
    for _ in range(SPLIT_ROUNDS):
        edges = build_edges(faces, len(vertices))
        a, b = edges.ends.T
        cut = np.linalg.norm(vertices[a] - vertices[b], axis=1) > (limit[a] + limit[b]) / 2
        if not cut.any():
            break
        middle = np.full(len(cut), -1)
        middle[cut] = len(vertices) + np.arange(cut.sum())
        vertices = np.vstack([vertices, (vertices[a[cut]] + vertices[b[cut]]) / 2])
        limit = np.concatenate([limit, (limit[a[cut]] + limit[b[cut]]) / 2])
        halves = np.empty(3 * len(faces), dtype=np.int64)
        halves[edges.order] = np.repeat(middle, edges.counts)
        faces = split_faces(vertices, faces, halves.reshape(3, -1).T)
    return vertices, faces


def split_faces(vertices: np.ndarray, faces: np.ndarray, middles: np.ndarray) -> np.ndarray:
    """Divide i triangoli secondo i lati che hanno un vertice a metà. middles lo dà per ogni lato, -1 se manca."""
    count = (middles >= 0).sum(axis=1)

    def turned(chosen: np.ndarray, start: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Angoli e metà dei triangoli scelti, a partire dal lato start."""
        slots = [(start + step) % 3 for step in range(3)]
        return [faces[chosen, slot] for slot in slots], [middles[chosen, slot] for slot in slots]

    one, two, three = (np.flatnonzero(count == number) for number in (1, 2, 3))
    (a, b, c), (ab, *_) = turned(one, (middles[one] >= 0).argmax(axis=1))
    parts = [faces[count == 0], np.column_stack([a, ab, c]), np.column_stack([ab, b, c])]
    # Con due metà resta un quadrilatero: si taglia sulla diagonale più corta.
    (a, b, c), (_, bc, ca) = turned(two, (middles[two] < 0).argmax(axis=1))
    first = np.linalg.norm(vertices[a] - vertices[bc], axis=1) < np.linalg.norm(vertices[b] - vertices[ca], axis=1)
    parts += [
        np.column_stack([bc, c, ca]),
        np.column_stack([a, b, bc])[first], np.column_stack([a, bc, ca])[first],
        np.column_stack([a, b, ca])[~first], np.column_stack([b, bc, ca])[~first],
    ]
    (a, b, c), (ab, bc, ca) = turned(three, np.zeros(len(three), dtype=np.int64))
    parts += [np.column_stack(corners) for corners in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))]
    return np.concatenate(parts)


# --- diradare ----------------------------------------------------------------------------
# I ritagli hanno poche migliaia di facce e ogni passo dipende dal precedente: qui si lavora su numeri
# semplici, più svelti degli array di tre elementi.


def cross(p: tuple, q: tuple, r: tuple) -> tuple:
    ux, uy, uz, vx, vy, vz = q[0] - p[0], q[1] - p[1], q[2] - p[2], r[0] - p[0], r[1] - p[1], r[2] - p[2]
    return uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx


def dot(u: tuple, v: tuple) -> float:
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]


def distance(p: tuple, q: tuple) -> float:
    return ((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2) ** 0.5


def cosine(u: tuple, v: tuple) -> float:
    size = (dot(u, u) * dot(v, v)) ** 0.5
    return dot(u, v) / size if size > 0 else -1.0


def quality(p: tuple, q: tuple, r: tuple) -> float:
    normal, sides = cross(p, q, r), distance(p, q) ** 2 + distance(q, r) ** 2 + distance(r, p) ** 2
    return 2 * 3**0.5 * dot(normal, normal) ** 0.5 / sides if sides > 0 else 0.0


class Patch:
    """Ritaglio da diradare. Pezzi, fori e anelli di bordo restano quelli; i vertici che rimangono non si spostano."""

    def __init__(self, vertices: np.ndarray, faces: np.ndarray, size: float):
        self.size = size
        self.points = {index: tuple(vertices[index].tolist()) for index in np.unique(faces).tolist()}
        self.faces = dict(enumerate(map(tuple, faces.tolist())))
        self.beside = {index: set() for index in self.points}  # facce attorno a ogni vertice
        for key, face in self.faces.items():
            for corner in face:
                self.beside[corner].add(key)
        edges = build_edges(faces, len(vertices))
        self.edges = edges.ends.tolist()
        self.loop, self.left = {}, {}  # anello di ogni vertice di bordo, e quanti vertici ha
        self.find_loops(edges.ends[edges.counts == 1].tolist())

    def find_loops(self, rim: list[list[int]]) -> None:
        following = {}
        for a, b in rim:
            following.setdefault(a, []).append(b)
            following.setdefault(b, []).append(a)
        for start in following:
            if start in self.loop:
                continue
            self.loop[start], self.left[start], queue = start, 0, [start]
            while queue:
                corner = queue.pop()
                self.left[start] += 1
                for other in following[corner]:
                    if other not in self.loop:
                        self.loop[other] = start
                        queue.append(other)

    def around(self, vertex: int) -> set[int]:
        return {corner for key in self.beside[vertex] for corner in self.faces[key]} - {vertex}

    def place(self, face: tuple) -> list[tuple]:
        return [self.points[corner] for corner in face]

    def merge(self, gone: int, kept: int) -> bool:
        """Porta il vertice gone su kept, se la superficie resta la stessa."""
        shared = self.beside[gone] & self.beside[kept]
        # Con altri vicini in comune si chiuderebbe un foro o si salderebbero due pareti.
        if not shared or len(self.around(gone) & self.around(kept)) != len(shared) or len(self.beside[gone]) <= len(shared):
            return False
        if gone in self.loop and (len(shared) != 1 or kept not in self.loop or self.left[self.loop[gone]] <= MIN_LOOP):
            return False
        moved = {}
        for key in self.beside[gone] - shared:
            face = self.faces[key]
            new = tuple(kept if corner == gone else corner for corner in face)
            before, after = self.place(face), self.place(new)
            if cosine(cross(*before), cross(*after)) < TURN_COSINE and quality(*before) > SLIVER_QUALITY:
                return False
            if quality(*after) < min(MIN_QUALITY, quality(*before)):
                return False
            if any(distance(self.points[kept], self.points[corner]) > LONG * self.size for corner in new if corner != kept):
                return False
            moved[key] = new
        for key in shared:
            for corner in self.faces.pop(key):
                self.beside[corner].discard(key)
        for key, face in moved.items():
            self.faces[key] = face
            self.beside[kept].add(key)
        if gone in self.loop:
            self.left[self.loop.pop(gone)] -= 1
        del self.beside[gone], self.points[gone]
        return True

    def thin(self) -> None:
        """Unisce i vertici vicini, dal lato più corto."""
        def candidate(a: int, b: int) -> tuple[float, int, int]:
            return distance(self.points[a], self.points[b]), min(a, b), max(a, b)

        queue = [item for a, b in self.edges if (item := candidate(a, b))[0] < SHORT * self.size]
        heapq.heapify(queue)
        while queue:
            _, a, b = heapq.heappop(queue)
            if a not in self.points or b not in self.points:
                continue
            if self.merge(a, b):
                kept = b
            elif self.merge(b, a):
                kept = a
            else:
                continue
            for corner in self.around(kept):
                if (item := candidate(kept, corner))[0] < SHORT * self.size:
                    heapq.heappush(queue, item)

    def flip(self, key: int) -> bool:
        """Gira la diagonale tra una faccia e una vicina, se vengono due triangoli meno schiacciati."""
        for step in range(3):
            a, b, c = (self.faces[key][(step + slot) % 3] for slot in range(3))
            others = (self.beside[a] & self.beside[b]) - {key}
            if len(others) != 1:
                continue
            other = others.pop()
            d = next(corner for corner in self.faces[other] if corner not in (a, b))
            if d == c or self.beside[c] & self.beside[d] or min(len(self.beside[a]), len(self.beside[b])) < 4:
                continue
            old, new = [(a, b, c), (b, a, d)], [(a, d, c), (d, b, c)]
            normals = [cross(*self.place(face)) for face in old + new]
            if min(cosine(normals[0], normal) for normal in normals[1:]) < FLAT_COSINE:
                continue
            if min(quality(*self.place(face)) for face in new) <= min(quality(*self.place(face)) for face in old) + 1e-6:
                continue
            self.faces[key], self.faces[other] = new
            self.beside[b].discard(key)
            self.beside[a].discard(other)
            self.beside[d].add(key)
            self.beside[c].add(other)
            return True
        return False


def thin_out(vertices: np.ndarray, faces: np.ndarray, size: float) -> np.ndarray:
    """Facce del ritaglio con i lati portati a circa size."""
    patch = Patch(vertices, faces, size)
    patch.thin()
    for _ in range(FLIP_ROUNDS):
        if not sum([patch.flip(key) for key in patch.faces]):
            break
    return np.array(list(patch.faces.values()), dtype=np.int64)


def merge_squares(points: np.ndarray, triangles: np.ndarray) -> list[list[int]]:
    """Unisce a coppie i triangoli in quad, partendo dalle coppie più simili a un rettangolo."""
    sides = {}
    for index, triangle in enumerate(triangles.tolist()):
        for corner in range(3):
            a, b, opposite = (triangle[(corner + step) % 3] for step in range(3))
            sides.setdefault(frozenset((a, b)), []).append((index, a, b, opposite))
    pairs = []
    for (first, a, b, near), (second, *_, far) in (side for side in sides.values() if len(side) == 2):
        polygon = [a, far, b, near]
        along = unit(np.roll(points[polygon], -1, axis=0) - points[polygon])
        pairs.append((np.abs((along * np.roll(along, -1, axis=0)).sum(axis=1)).max(), first, second, polygon))
    used, result = set(), []
    for cosine, first, second, polygon in sorted(pairs):
        if cosine < SQUARE_COSINE and not used & {first, second}:
            used |= {first, second}
            result.append(polygon)
    return result + [triangle for index, triangle in enumerate(triangles.tolist()) if index not in used]


# --- cucire ------------------------------------------------------------------------------


def shortest_path(lengths: np.ndarray) -> tuple[list[tuple[int, int, bool]], float]:
    """Cammino più corto da un angolo all'altro della tabella, a passi di uno: a ogni passo, se avanza sulle righe."""
    rows, columns = lengths.shape
    table, total = lengths.tolist(), [[np.inf] * columns for _ in range(rows)]
    down = [[False] * columns for _ in range(rows)]
    total[0][0] = 0.0
    for i in range(rows):
        for j in range(columns):
            if i and total[i - 1][j] + table[i][j] < total[i][j]:
                total[i][j], down[i][j] = total[i - 1][j] + table[i][j], True
            if j and total[i][j - 1] + table[i][j] < total[i][j]:
                total[i][j], down[i][j] = total[i][j - 1] + table[i][j], False
    steps, i, j = [], rows - 1, columns - 1
    while i or j:
        steps.append((i, j, down[i][j]))
        i, j = (i - 1, j) if down[i][j] else (i, j - 1)
    return steps, total[-1][-1]


def sew(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Striscia di triangoli tra due anelli percorsi nello stesso verso. I vertici di second vengono dopo quelli di first."""
    n, m = len(first), len(second)
    lengths = np.linalg.norm(first[:, None] - second[None], axis=2)
    start = np.unravel_index(lengths.argmin(), lengths.shape)
    a, b = (start[0] + np.arange(n + 1)) % n, (start[1] + np.arange(m + 1)) % m
    lengths = lengths[np.ix_(a, b)]
    # Un anello intero attaccato a un solo vertice dell'altro userebbe due volte lo stesso lato. Non succede se il
    # primo e l'ultimo passo avanzano su anelli diversi.
    lengths[0, m] = lengths[n, 0] = np.inf
    one, two = lengths.copy(), lengths.copy()
    one[1:, 0] = one[n, :m] = two[0, 1:] = two[:n, m] = np.inf
    steps, _ = min((shortest_path(table) for table in (one, two)), key=lambda path: path[1])
    return np.array([(a[i - 1], a[i], n + b[j]) if along else (a[i], n + b[j], n + b[j - 1]) for i, j, along in steps])
