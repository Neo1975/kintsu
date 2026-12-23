"""Fori passanti: posizione e diametro.

Su una superficie chiusa ogni foro passante aggiunge due famiglie di anelli che non si
possono contrarre: quelli attorno al vuoto e quelli attorno al materiale. Qui si cercano
gli anelli più corti e si tengono i primi. I passaggi:

1. un albero di cammini minimi e un albero duale lasciano fuori 2 spigoli per foro, e
   ognuno chiude un anello di base (Erickson e Whittlesey, 2005);
2. ogni spigolo riceve una sigla di bit: lo XOR lungo un anello ne dà la classe, nulla
   se l'anello si può contrarre;
3. ricerche locali accorciano gli anelli;
4. un anello circonda il vuoto se, spostato appena fuori, non si allaccia con nessun
   anello di base.
"""

import numpy as np
import igl
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import breadth_first_order, dijkstra, minimum_spanning_tree
from scipy.spatial import ConvexHull, QhullError

from .topology import build_edges, corner_fans, cross_products, label_graph, vertex_sum

# Oltre questo numero di fori la misura richiederebbe troppo tempo.
MAX_HOLES = 500
# Anello più lungo che una ricerca locale può trovare: nella prima base e in quella finale.
# Oltre il secondo limite il diametro è una stima per eccesso.
MAX_ROUGH_MM = 40.0
MAX_REFINED_MM = 120.0
SEEDS_PER_LOOP = 6
ROUGH_SEEDS = 2  # per la prima base, che non serve accorciare fino in fondo
# Distanza dalla superficie per la prova di allacciamento, come frazione della diagonale.
PUSH = 1e-9
PAIRS_PER_BLOCK = 4_000_000
# Una direzione qualunque, per non guardare lungo gli assi del modello.
TURN = np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))[0]


class Surface:
    """Superficie chiusa e manifold con una sigla di omologia su ogni spigolo."""

    def __init__(self, vertices: np.ndarray, faces: np.ndarray):
        edges = build_edges(faces, len(vertices))
        # Un vertice strozzato diventa più vertici, uno per ventaglio.
        count, corner = corner_fans(edges)
        origin = np.empty(count, dtype=np.int64)
        origin[corner] = faces.T.ravel()
        if count != len(vertices) or np.bincount(origin).max() > 1:
            vertices, faces = vertices[origin], corner.reshape(3, -1).T
            edges = build_edges(faces, count)
        self.vertices, self.faces, self.n = vertices, faces, count
        self.ends = edges.ends
        self.edge_faces = np.column_stack([edges.faces_of(slice(None), slot) for slot in (0, 1)])
        lengths = np.linalg.norm(vertices[self.ends[:, 0]] - vertices[self.ends[:, 1]], axis=1)
        # scipy tratta gli zeri come archi assenti.
        self.lengths = np.maximum(lengths, 1e-9 * lengths.max())
        a, b = self.ends.T
        self.graph = coo_matrix(
            (np.r_[self.lengths, self.lengths], (np.r_[a, b], np.r_[b, a])), shape=(count, count)
        ).tocsr()
        normals = cross_products(vertices, faces)
        normals /= np.maximum(np.linalg.norm(normals, axis=1), np.finfo(float).tiny)[:, None]
        self.face_normals, self.size = normals, np.linalg.norm(np.ptp(vertices, axis=0))
        self.normals = vertex_sum(normals, faces, count)
        self.normals /= np.maximum(np.linalg.norm(self.normals, axis=1), np.finfo(float).tiny)[:, None]
        self._build_basis()

    def edge_index(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Posizione degli spigoli dati i vertici estremi. Gli spigoli sono già ordinati."""
        return np.searchsorted(self.keys, np.minimum(a, b) * self.n + np.maximum(a, b))

    def _build_basis(self) -> None:
        a, b = self.ends.T
        self.keys = a * self.n + b
        _, self.component = label_graph(self.ends, self.n)
        roots = np.unique(self.component, return_index=True)[1]
        distance, parent, _ = dijkstra(self.graph, indices=roots, min_only=True, return_predecessors=True)
        self.parent = parent
        in_tree = np.zeros(len(a), dtype=bool)
        child = np.flatnonzero(parent >= 0)
        in_tree[self.edge_index(child, parent[child])] = True

        # Albero duale sulle facce: preferisce attraversare gli spigoli che chiudono anelli lunghi.
        free = np.flatnonzero(~in_tree)
        around = distance[a[free]] + distance[b[free]] + self.lengths[free]
        weight = 1 + around.max() - around
        n_faces = len(self.faces)
        left, right = self.edge_faces[free].T
        # Due facce con più spigoli in comune: ne basta uno, il migliore.
        pair = np.minimum(left, right) * n_faces + np.maximum(left, right)
        order = np.lexsort((weight, pair))
        kept = order[np.r_[True, np.diff(pair[order]) != 0]]
        dual = csr_matrix((weight[kept], (left[kept], right[kept])), shape=(n_faces, n_faces))
        tree = minimum_spanning_tree(dual).tocoo()
        crossing = np.sort(pair[kept])
        crossed_edge = free[kept[np.argsort(pair[kept])]]
        rows, cols = tree.row.astype(np.int64), tree.col.astype(np.int64)
        in_cotree = crossed_edge[np.searchsorted(crossing, np.minimum(rows, cols) * n_faces + np.maximum(rows, cols))]
        rest = np.ones(len(free), dtype=bool)
        rest[np.searchsorted(free, in_cotree)] = False
        self.generators = free[rest]
        self.words = (len(self.generators) + 63) // 64
        if len(self.generators) == 0:
            return

        # Il cammino duale di ogni spigolo di base, su cui si segna il suo bit.
        links = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_faces, n_faces)).tocsr()
        dual_parent = np.full(n_faces, -1, dtype=np.int64)
        _, piece = label_graph(np.column_stack([rows, cols]), n_faces)
        for wanted in np.unique(piece[self.edge_faces[self.generators, 0]]):
            start = int(np.argmax(piece == wanted))
            order, before = breadth_first_order(links, start, directed=False)
            dual_parent[order[1:]] = before[order[1:]]
        step_edge = np.full(n_faces, -1, dtype=np.int64)
        for one, other in ((rows, cols), (cols, rows)):
            up = dual_parent[one] == other
            step_edge[one[up]] = in_cotree[up]
        marked, bits = [self.generators], [np.arange(len(self.generators))]
        for side in (0, 1):
            face, bit = self.edge_faces[self.generators, side], np.arange(len(self.generators))
            while True:
                going = dual_parent[face] >= 0
                face, bit = face[going], bit[going]
                if len(face) == 0:
                    break
                marked.append(step_edge[face])
                bits.append(bit)
                face = dual_parent[face]
        marked, bits = np.concatenate(marked), np.concatenate(bits)
        support, slot = np.unique(marked, return_inverse=True)
        values = np.zeros((len(support), self.words), dtype=np.uint64)
        np.bitwise_xor.at(values, (slot, bits // 64), np.uint64(1) << (bits % 64).astype(np.uint64))
        useful = values.any(axis=1)
        self.support, self.values = support[useful], values[useful]

    def marks(self, edges: np.ndarray) -> np.ndarray:
        """Sigla di ogni spigolo."""
        slot = np.minimum(np.searchsorted(self.support, edges), len(self.support) - 1)
        return np.where((self.support[slot] == edges)[:, None], self.values[slot], np.uint64(0))

    def basis_loops(self) -> list[np.ndarray]:
        return [join_paths(self.parent, *self.ends[edge]) for edge in self.generators]

    def length(self, loop: np.ndarray) -> float:
        return float(self.lengths[self.edge_index(loop, np.roll(loop, -1))].sum())

    def loop_class(self, loop: np.ndarray) -> int:
        return to_int(np.bitwise_xor.reduce(self.marks(self.edge_index(loop, np.roll(loop, -1))), axis=0))

    def short_loops(self, seed: int, radius: float) -> dict[int, np.ndarray]:
        """Anelli non contraibili più corti che passano per un vertice, uno per classe."""
        distance, parent = dijkstra(self.graph, indices=seed, limit=radius, return_predecessors=True)
        reached = np.flatnonzero(np.isfinite(distance))
        # Gli spigoli tra vertici raggiunti, dalle righe della matrice di adiacenza.
        first, last = self.graph.indptr[reached], self.graph.indptr[reached + 1]
        counts = last - first
        source = np.repeat(reached, counts)
        target = self.graph.indices[np.repeat(first - np.r_[0, np.cumsum(counts)[:-1]], counts) + np.arange(counts.sum())]
        keep = (source < target) & np.isfinite(distance[target])
        source, target = source[keep].astype(np.int64), target[keep].astype(np.int64)
        edge = self.edge_index(source, target)
        # Classe del cammino dal seme a ogni vertice, raddoppiando il salto a ogni giro.
        local = np.full(len(reached), 0)
        up = parent[reached]
        root = np.searchsorted(reached, seed)
        has_parent = up >= 0
        local[has_parent] = np.searchsorted(reached, up[has_parent])
        local[~has_parent] = root
        total = np.zeros((len(reached), self.words), dtype=np.uint64)
        total[has_parent] = self.marks(self.edge_index(reached[has_parent], up[has_parent].astype(np.int64)))
        while (local != root).any():
            total ^= total[local]
            local = local[local]
        closed = self.marks(edge) ^ total[np.searchsorted(reached, source)] ^ total[np.searchsorted(reached, target)]
        useful = np.flatnonzero(closed.any(axis=1))
        around = distance[source[useful]] + distance[target[useful]] + self.lengths[edge[useful]]
        found = {}
        for i in useful[np.argsort(around)]:
            name = to_int(closed[i])
            if name not in found:
                found[name] = join_paths(parent, source[i], target[i])
        return found


def to_int(words: np.ndarray) -> int:
    return int.from_bytes(np.asarray(words, dtype="<u8").tobytes(), "little")


def join_paths(parent: np.ndarray, a: int, b: int) -> np.ndarray:
    """Anello formato da due cammini verso la radice, senza il tratto comune."""
    paths = []
    for vertex in (int(a), int(b)):
        path = [vertex]
        while parent[path[-1]] >= 0:
            path.append(int(parent[path[-1]]))
        paths.append(path)
    one, two = paths
    while len(one) > 1 and len(two) > 1 and one[-2] == two[-2]:
        one.pop()
        two.pop()
    return np.array(one + two[-2::-1], dtype=np.int64)


def reduce(value: int, pivots: dict[int, int]) -> int:
    """Resto di un vettore di bit rispetto a una base."""
    while value:
        top = value.bit_length()
        if top not in pivots:
            return value
        value ^= pivots[top]
    return 0


def pick_basis(pool: dict[int, tuple[float, np.ndarray]], accepts=lambda name: True) -> list[int]:
    """Le classi indipendenti con gli anelli più corti."""
    pivots, chosen = {}, []
    for name in sorted(pool, key=lambda name: pool[name][0]):
        if accepts(name) and (rest := reduce(name, pivots)):
            pivots[rest.bit_length()] = rest
            chosen.append(name)
    return chosen


def spread(loop: np.ndarray, count: int) -> list[int]:
    """Vertici distribuiti lungo l'anello."""
    return loop[np.unique(np.linspace(0, len(loop), count, endpoint=False).astype(int))].tolist()


def add_loops(surface: Surface, pool: dict, seed: int, radius: float) -> None:
    for name, loop in surface.short_loops(seed, radius).items():
        size = surface.length(loop)
        if name not in pool or size < pool[name][0] * (1 - 1e-9):
            pool[name] = (size, loop)


def in_span(names: list[int], members: list[int]) -> bool:
    """Vero se la somma dei membri dipende già dalle classi date."""
    pivots, total = {}, 0
    for name in names:
        if rest := reduce(name, pivots):
            pivots[rest.bit_length()] = rest
    for member in members:
        total ^= member
    return reduce(total, pivots) == 0


def tighten(surface: Surface, pool: dict, accepts=lambda name: True, rough: bool = False) -> list[int]:
    """Accorcia gli anelli finché la base non cambia più."""
    searched = set()
    while True:
        basis = pick_basis(pool, accepts)
        waiting = [name for name in basis if (name, pool[name][0]) not in searched]
        if rough:
            waiting = [name for name in waiting if pool[name][0] <= MAX_ROUGH_MM]
        if not waiting:
            return basis
        for name in waiting:
            length, loop = pool[name]
            searched.add((name, length))
            for seed in spread(loop, ROUGH_SEEDS if rough else SEEDS_PER_LOOP):
                add_loops(surface, pool, seed, min(pool[name][0], MAX_REFINED_MM) / 2 * 1.0001)


def crossing_parity(upper: list[np.ndarray], lower: list[np.ndarray]) -> np.ndarray:
    """Matrice di bit: 1 se l'anello i passa sopra l'anello j un numero dispari di volte.

    Guardando lungo Z, è la parità del numero di allacciamento.
    """

    def segments(loops):
        start = np.concatenate(loops)
        end = np.concatenate([np.roll(loop, -1, axis=0) for loop in loops])
        return start, end - start, np.repeat(np.arange(len(loops)), [len(loop) for loop in loops])

    p, d, owner_p = segments(upper)
    q, e, owner_q = segments(lower)
    # Ordinati lungo X, i segmenti che si possono incrociare sono vicini in elenco.
    left = np.minimum(q[:, 0], q[:, 0] + e[:, 0])
    order = np.argsort(left)
    q, e, owner_q, left = q[order], e[order], owner_q[order], left[order]
    first = np.searchsorted(left, np.minimum(p[:, 0], p[:, 0] + d[:, 0]) - np.abs(e[:, 0]).max(), side="left")
    counts = np.searchsorted(left, np.maximum(p[:, 0], p[:, 0] + d[:, 0]), side="right") - first
    result = np.zeros((len(upper), len(lower)), dtype=np.int64)
    limits = np.searchsorted(np.cumsum(counts), np.arange(0, counts.sum() + PAIRS_PER_BLOCK, PAIRS_PER_BLOCK))
    for start, stop in zip(limits[:-1], np.maximum(limits[1:], limits[:-1])):
        stop = len(p) if stop >= len(p) - 1 else stop
        count = counts[start:stop]
        i = np.repeat(np.arange(start, stop), count)
        j = np.arange(count.sum()) + np.repeat(first[start:stop] - np.r_[0, np.cumsum(count)[:-1]], count)
        gap = q[j, :2] - p[i, :2]
        cross = d[i, 0] * e[j, 1] - d[i, 1] * e[j, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (gap[:, 0] * e[j, 1] - gap[:, 1] * e[j, 0]) / cross
            u = (gap[:, 0] * d[i, 1] - gap[:, 1] * d[i, 0]) / cross
        hit = np.flatnonzero((t >= 0) & (t < 1) & (u >= 0) & (u < 1))
        i, j, t, u = i[hit], j[hit], t[hit], u[hit]
        above = p[i, 2] + t * d[i, 2] > q[j, 2] + u * e[j, 2]
        np.add.at(result, (owner_p[i[above]], owner_q[j[above]]), 1)
        if stop == len(p):
            break
    return result & 1


def outer_curve(surface: Surface, loop: np.ndarray) -> np.ndarray:
    """Copia dell'anello appena fuori dal materiale, che non tocca mai la superficie.

    Corre sulla striscia di facce a sinistra dell'anello: ogni punto sta poco sopra uno
    spigolo e due punti di fila stanno sopra la stessa faccia. A differenza di uno
    spostamento lungo le normali dei vertici, vale anche tra pareti quasi a contatto e
    sulle pieghe strette.
    """
    vertices, faces = surface.vertices, surface.faces
    points, normals = [], []

    def add(a, b, share):
        normal = surface.face_normals[surface.edge_faces[surface.edge_index(a, b)]].sum(axis=0)
        points.append((1 - share) * vertices[a] + share * vertices[b])
        normals.append(normal)

    def left_of(a, b):
        """Terzo vertice della faccia che percorre lo spigolo da a verso b."""
        for face in surface.edge_faces[surface.edge_index(a, b)]:
            corners = faces[face].tolist()
            place = corners.index(a)
            if corners[(place + 1) % 3] == b:
                return corners[(place + 2) % 3]
        raise ValueError("superficie non orientata")

    loop = loop.tolist()
    for before, vertex, after in zip(loop, loop[1:] + loop[:1], loop[2:] + loop[:2]):
        add(before, vertex, 0.5)
        side = left_of(before, vertex)
        while side != after:  # gira attorno al vertice fino al lato successivo dell'anello
            add(vertex, side, 0.3)
            side = left_of(side, vertex)
    normals = np.array(normals)
    normals /= np.maximum(np.linalg.norm(normals, axis=1), np.finfo(float).tiny)[:, None]
    return np.array(points) + PUSH * surface.size * normals


def linking(surface: Surface, loops: list[np.ndarray], outer: list[np.ndarray]) -> list[int]:
    """Riga i, bit j: la copia esterna dell'anello i si allaccia con l'anello j."""
    # Ogni superficie conta da sola: il foro di un anello resta tale anche se è incatenato a un altro.
    piece = surface.component[[loop[0] for loop in loops]]
    linked = crossing_parity(outer, [surface.vertices[loop] @ TURN for loop in loops]) * (piece[:, None] == piece[None, :])
    return [sum(int(bit) << j for j, bit in enumerate(row)) for row in linked]


def null_combinations(rows: list[int]) -> list[int]:
    """Combinazioni di righe (un bit per riga) con XOR nullo."""
    pivots, found = {}, []
    for i, row in enumerate(rows):
        recipe = 1 << i
        while row and row.bit_length() in pivots:
            other, used = pivots[row.bit_length()]
            row, recipe = row ^ other, recipe ^ used
        if row:
            pivots[row.bit_length()] = (row, recipe)
        else:
            found.append(recipe)
    return found


def coordinates(names: list[int]) -> callable:
    """Funzione che scrive una classe come XOR di elementi della base (un bit ciascuno)."""
    pivots = {}
    for i, name in enumerate(names):
        value, recipe = name, 1 << i
        while value and value.bit_length() in pivots:
            other, used = pivots[value.bit_length()]
            value, recipe = value ^ other, recipe ^ used
        pivots[value.bit_length()] = (value, recipe)

    def express(value: int) -> int:
        recipe = 0
        while value:
            other, used = pivots[value.bit_length()]
            value, recipe = value ^ other, recipe ^ used
        return recipe

    return express


def describe(points: np.ndarray) -> dict:
    """Misure dell'anello visto lungo l'asse del foro, così non conta quanto zigzaga."""
    center = points.mean(axis=0)
    _, _, axes = np.linalg.svd(points - center, full_matrices=False)
    flat = (points - center) @ axes[:2].T
    try:
        outline = flat[ConvexHull(flat).vertices]
        sides = np.roll(outline, -1, axis=0) - outline
        lengths = np.linalg.norm(sides, axis=1)
        across = np.column_stack([-sides[:, 1], sides[:, 0]]) / lengths[:, None]
        diameter, width = lengths.sum() / np.pi, np.ptp(outline @ across.T, axis=0).min()
    except QhullError:  # punti allineati: una fessura
        diameter, width = 2 * np.ptp(flat[:, 0]) / np.pi, 0.0
    return {
        "diameter_mm": float(diameter),
        "width_mm": float(width),
        "center_mm": center.tolist(),
        "axis": axes[2].tolist(),
    }


def measure_holes(vertices: np.ndarray, faces: np.ndarray, expected: int) -> dict:
    """Misura i fori passanti di una mesh chiusa e manifold, dal più stretto.

    located conta i fori trovati: se è minore di expected, l'elenco è incompleto.
    reliable è falso se la prova di allacciamento non torna, di solito perché la
    superficie attraversa sé stessa.
    Ogni foro porta con sé anche i punti dell'anello e le normali della superficie lì.
    """
    if expected == 0 or expected > MAX_HOLES:
        return {"located": 0, "reliable": True, "holes": [], "frame": None}
    surface = Surface(vertices, faces)
    pool = {}
    for loop in surface.basis_loops():
        pool[surface.loop_class(loop)] = (surface.length(loop), loop)
    # I giri lunghi attorno al materiale non servono: qui basta una base qualunque.
    basis = tighten(surface, pool, rough=True)
    loops = [pool[name][1] for name in basis]
    outer = [outer_curve(surface, loop) @ TURN for loop in loops]
    rows = linking(surface, loops, outer)
    express = coordinates(basis)

    def surrounds_void(name: int) -> bool:
        recipe, total = express(name), 0
        for i, row in enumerate(rows):
            if recipe >> i & 1:
                total ^= row
        return total == 0

    chosen = tighten(surface, pool, surrounds_void)
    combinations = null_combinations(rows)
    # Qualche foro compare solo come combinazione di anelli: si cerca attorno a quelli,
    # prima vicino e poi, per i fori più larghi, su tutta la superficie.
    for radius, seeds in ((MAX_ROUGH_MM / 2, SEEDS_PER_LOOP), (np.inf, 1)):
        if len(chosen) >= expected:
            break
        for recipe in combinations:
            members = [name for i, name in enumerate(basis) if recipe >> i & 1]
            for name in members:
                if in_span(pick_basis(pool, surrounds_void), members):
                    break
                for seed in spread(pool[name][1], seeds):
                    add_loops(surface, pool, seed, radius)
        chosen = tighten(surface, pool, surrounds_void)
    holes = []
    for name in chosen[:expected]:
        length, loop = pool[name]
        points = surface.vertices[loop]
        holes.append({**describe(points), "loop_mm": length, "loop": points, "loop_index": loop, "loop_normals": surface.normals[loop]})
    holes.sort(key=lambda hole: hole["diameter_mm"])
    # Quanto serve a trace_holes per riconoscere questi fori in una versione rielaborata.
    frame = {
        "outer": outer,
        "component": surface.component[[loop[0] for loop in loops]],
        "face_component": surface.component[surface.faces[:, 0]].astype(np.int32),
    }
    return {"located": len(holes), "reliable": len(combinations) == expected, "holes": holes, "frame": frame}


def trace_holes(vertices: np.ndarray, faces: np.ndarray, frame: dict | None, holes: list[dict], depth_mm: float) -> list[bool]:
    """Dice quali fori di una versione rielaborata esistevano già nella mesh originale.

    L'anello di ogni foro viene spinto dentro il materiale. Se lì attraversa la superficie
    originale, passa dove prima c'era il vuoto: il foro è nato da una fusione. Altrimenti è
    un foro di prima se si allaccia con almeno uno degli anelli esterni dell'originale,
    cioè se nell'originale non si poteva contrarre.
    """
    if not holes:
        return []
    if frame is None:
        return [False] * len(holes)
    tree = igl.AABB()
    tree.init(vertices, faces)
    result = []
    for hole in holes:
        depth = np.minimum(depth_mm, 0.4 * hole["loop_walls"])
        inner = hole["loop"] - depth[:, None] * hole["loop_normals"]
        crossed = np.asarray(tree.intersect_ray_first(vertices, faces, inner, np.roll(inner, -1, axis=0) - inner, 1.0)[0])
        if (crossed >= 0).any():
            result.append(False)
            continue
        nearest = np.asarray(tree.squared_distance(vertices, faces, inner[:1])[1]).ravel()[0]
        same = np.flatnonzero(frame["component"] == frame["face_component"][nearest])
        result.append(len(same) > 0 and bool(crossing_parity([frame["outer"][i] for i in same], [inner @ TURN]).any()))
    return result


def match_holes(known: list[dict], found: list[dict], tolerance_mm: float) -> list[int | None]:
    """Per ogni foro trovato, la posizione in known dello stesso foro, o None se non c'è.

    Due fori sono lo stesso se stanno nello stesso punto e hanno più o meno lo stesso diametro.
    """
    result = [None] * len(found)
    if not known or not found:
        return result
    centers = [np.array([hole["center_mm"] for hole in group]) for group in (known, found)]
    sizes = [np.array([hole["diameter_mm"] for hole in group]) for group in (known, found)]
    distance = np.linalg.norm(centers[0][:, None] - centers[1][None], axis=2)
    small, large = np.minimum.outer(*sizes), np.maximum.outer(*sizes)
    same = (distance <= np.maximum(tolerance_mm, 0.25 * small)) & (large - small <= np.maximum(tolerance_mm, 0.3 * large))
    taken = set()
    for i, j in sorted(zip(*np.nonzero(same)), key=lambda pair: distance[pair]):
        if i not in taken and result[j] is None:
            taken.add(i)
            result[j] = int(i)
    return result
