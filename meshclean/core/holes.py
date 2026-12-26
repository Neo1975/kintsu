"""Fori passanti: posizione e diametro.

Su una superficie chiusa ogni foro passante aggiunge due famiglie di anelli che non si
possono contrarre: quelli attorno al vuoto e quelli attorno al materiale. Qui si cercano
gli anelli più corti e si tengono i primi. I passaggi:

1. un albero di cammini minimi e un albero duale lasciano fuori 2 spigoli per foro, e
   ognuno chiude un anello di base (Erickson e Whittlesey, 2005);
2. ogni spigolo riceve una sigla di bit: lo XOR lungo un anello ne dà la classe, nulla
   se l'anello si può contrarre;
3. ricerche locali accorciano gli anelli, e scorrono i tunnel per trovarne il punto più stretto;
4. un anello circonda il vuoto se, spostato appena fuori, non si allaccia con nessun
   anello di base.
"""

import numpy as np
import igl
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import breadth_first_order, dijkstra, minimum_spanning_tree
from scipy.spatial import ConvexHull, QhullError, cKDTree

from .topology import build_edges, corner_fans, cross_products, label_graph, vertex_sum

# Oltre questo numero di fori la misura richiederebbe troppo tempo.
MAX_HOLES = 500
# Anello più lungo che una ricerca locale può trovare, un giro dopo l'altro. La prima base usa
# solo il primo valore. Oltre l'ultimo il diametro è una stima per eccesso.
REACHES_MM = (40.0, 60.0, 90.0, 120.0)
# Un anello che si accorcia almeno così tanto si è spostato altrove.
GOOD_GAIN = 0.98
SEEDS_PER_LOOP = 6
ROUGH_SEEDS = 2  # per la prima base, che non serve accorciare fino in fondo
# Quanto si scorre lungo un tunnel, seguendo quanti anelli, e in quanti passi per giro di anello.
SLIDE_MM = 15.0
SLIDE_LOOPS = 2
SLIDE_STEPS = 4
# Quanto può cambiare la larghezza di un foro noto, misurata di nuovo nello stesso punto.
SAME_HOLE_RATIO = 1.3
# Quanto può spostarsi il centro di un foro noto, in diametri, se per il resto è rimasto simile.
SAME_PLACE_RATIO = 0.5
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
        number = np.arange(1, len(a) + 1)
        self.graph = coo_matrix((np.r_[number, number], (np.r_[a, b], np.r_[b, a])), shape=(count, count)).tocsr()
        self.graph_edge = self.graph.data - 1  # lo spigolo di ogni elemento della matrice
        self.graph.data = self.lengths[self.graph_edge]
        self.tree = cKDTree(vertices)
        self.place = np.full(count, -1, dtype=np.int32)  # appoggio per near_graph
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
        # La riga 0 è la sigla nulla, quella di quasi tutti gli spigoli.
        self.values = np.concatenate([np.zeros((1, self.words), dtype=np.uint64), values[useful]])
        self.slot = np.zeros(len(self.ends), dtype=np.int32)
        self.slot[support[useful]] = np.arange(1, len(self.values))

    def marks(self, edges: np.ndarray) -> np.ndarray:
        """Sigla di ogni spigolo."""
        return self.values[self.slot[edges]]

    def basis_loops(self) -> list[np.ndarray]:
        return [join_paths(self.parent, *self.ends[edge]) for edge in self.generators]

    def length(self, loop: np.ndarray) -> float:
        return float(self.lengths[self.edge_index(loop, np.roll(loop, -1))].sum())

    def loop_class(self, loop: np.ndarray) -> int:
        return to_int(np.bitwise_xor.reduce(self.marks(self.edge_index(loop, np.roll(loop, -1))), axis=0))

    def near_graph(self, seed: int, radius: float) -> tuple[np.ndarray, csr_matrix, np.ndarray]:
        """La parte di superficie entro un raggio: vertici, matrice di adiacenza e spigolo di ogni elemento.

        Nessun cammino lungo al massimo radius ne esce. Lavorare su questa parte evita a ogni
        ricerca un costo proporzionale a tutta la mesh.
        """
        if not np.isfinite(radius):
            return np.arange(self.n), self.graph, self.graph_edge
        near = np.array(self.tree.query_ball_point(self.vertices[seed], radius * (1 + 1e-9), return_sorted=True), dtype=np.int64)
        first = self.graph.indptr[near].astype(np.int64)
        counts = self.graph.indptr[near + 1] - first
        start = np.r_[0, np.cumsum(counts)]
        entry = np.repeat(first - start[:-1], counts) + np.arange(start[-1])
        self.place[near] = np.arange(len(near))
        column = self.place[self.graph.indices[entry]]
        self.place[near] = -1
        inside = column >= 0
        entry, column = entry[inside], column[inside]
        start = np.r_[0, np.cumsum(inside)][start]
        return near, csr_matrix((self.graph.data[entry], column, start), shape=(len(near), len(near))), self.graph_edge[entry]

    def short_loops(self, seed: int, radius: float) -> dict[int, np.ndarray]:
        """Anelli non contraibili più corti che passano per un vertice, uno per classe."""
        near, graph, graph_edge = self.near_graph(seed, radius)
        root = int(np.searchsorted(near, seed))
        distance, parent = dijkstra(graph, indices=root, limit=radius, return_predecessors=True)
        reached = np.isfinite(distance)
        source, target = np.repeat(np.arange(len(near)), np.diff(graph.indptr)), graph.indices
        # Classe del cammino dal seme a ogni vertice, raddoppiando il salto a ogni giro.
        total = np.zeros((len(near), self.words), dtype=np.uint64)
        step = np.flatnonzero(parent[target] == source)
        total[target[step]] = self.marks(graph_edge[step])
        jump = np.where(parent >= 0, parent, root)
        while (jump != root).any():
            total ^= total[jump]
            jump = jump[jump]
        keep = np.flatnonzero((source < target) & reached[source] & reached[target])
        source, target, edge = source[keep], target[keep], graph_edge[keep]
        closed = self.marks(edge) ^ total[source] ^ total[target]
        useful = np.flatnonzero(closed.any(axis=1))
        around = distance[source[useful]] + distance[target[useful]] + self.lengths[edge[useful]]
        useful = useful[np.argsort(around)]
        found = {}
        # Di ogni classe conta il primo spigolo, cioè quello che chiude l'anello più corto.
        for i in useful[np.sort(np.unique(closed[useful], axis=0, return_index=True)[1])] if len(useful) else ():
            found[to_int(closed[i])] = near[join_paths(parent, source[i], target[i])]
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


def pick_basis(pool: dict[int, tuple[float, np.ndarray]], accepts=lambda name: True, first=()) -> list[int]:
    """Le classi indipendenti con gli anelli più corti, dopo quelle da tenere per prime."""
    pivots, chosen = {}, []
    for name in [*first, *sorted(pool, key=lambda name: pool[name][0])]:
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


def tighten(surface: Surface, pool: dict, searched: set, accepts=lambda name: True, first=(), rough: bool = False) -> list[int]:
    """Accorcia gli anelli finché la base non cambia più. searched ricorda le ricerche già fatte."""
    # Le ricerche ampie costano molto: prima si accorcia quello che si può con quelle vicine.
    for reach in REACHES_MM[:1] if rough else REACHES_MM:
        while True:
            basis = pick_basis(pool, accepts, first)
            waiting = [name for name in basis if (name, pool[name][0], min(pool[name][0], reach)) not in searched]
            if rough:
                waiting = [name for name in waiting if pool[name][0] <= reach]
            if not waiting:
                break
            for name in waiting:
                length, loop = pool[name]
                for seed in spread(loop, ROUGH_SEEDS if rough else SEEDS_PER_LOOP):
                    add_loops(surface, pool, seed, min(pool[name][0], reach) / 2 * 1.0001)
                    if pool[name][0] < GOOD_GAIN * length:
                        break  # l'anello si è spostato: meglio cercare attorno a quello nuovo
                else:
                    searched.add((name, length, min(length, reach)))
                if length > reach:
                    break  # con quello che si è trovato, forse gli altri anelli lunghi non servono più
    return basis


def slide(surface: Surface, pool: dict, names: list[int], loops: list[np.ndarray]) -> None:
    """Cerca il punto più stretto lungo il tunnel di ogni foro, partendo dall'anello già trovato.

    Un tunnel lungo può avere più strozzature. loops è una base completa: almeno un suo anello
    attraversa quello del foro, quindi ne percorre il tunnel e indica dove cercare.
    """
    lengths = [surface.length(loop) for loop in loops]
    for name in names:
        searched = set()
        while pool[name][0] <= REACHES_MM[0]:
            length, ring = pool[name]
            seeds = []
            crossing = [i for i in np.argsort(lengths) if np.isin(loops[i], ring).any()][:SLIDE_LOOPS]
            for i in crossing:
                loop = loops[i]
                along = np.r_[0, np.cumsum(surface.lengths[surface.edge_index(loop, np.roll(loop, -1))])]
                away = np.abs(along[:-1, None] - along[:-1][np.isin(loop, ring)]).T
                near = np.minimum(away, along[-1] - away).min(axis=0) <= SLIDE_MM
                # Un vertice per ogni tratto: tra due vicini una strozzatura non si nasconde.
                piece = (along[:-1] / (length / SLIDE_STEPS)).astype(int)
                seeds += loop[near & np.r_[True, np.diff(piece) > 0]].tolist()
            for seed in seeds:
                if (seed, length) not in searched:
                    searched.add((seed, length))
                    add_loops(surface, pool, seed, pool[name][0] / 2 * 1.0001)
            if pool[name][0] == length:
                break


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
    # Due segmenti che si incrociano hanno i punti medi vicini: basta guardare le celle attorno.
    side = (np.linalg.norm(d[:, :2], axis=1).max() + np.linalg.norm(e[:, :2], axis=1).max()) / 2 * (1 + 1e-9)
    low = np.minimum(p[:, :2].min(axis=0), q[:, :2].min(axis=0)) - 2 * side
    cell_p, cell_q = (((start + span / 2)[:, :2] - low) // side for start, span in ((p, d), (q, e)))
    rows = max(cell_p[:, 1].max(), cell_q[:, 1].max()) + 3
    key_p, key_q = cell_p @ [rows, 1], cell_q @ [rows, 1]
    order = np.argsort(key_q, kind="stable")
    q, e, owner_q, key_q = q[order], e[order], owner_q[order], key_q[order]
    result = np.zeros((len(upper), len(lower)), dtype=np.int64)
    for column in (-1, 0, 1):
        first = np.searchsorted(key_q, key_p + column * rows - 1, side="left")
        counts = np.searchsorted(key_q, key_p + column * rows + 1, side="right") - first
        # A blocchi, per non riempire la memoria se gli spigoli sono molto lunghi.
        block = np.cumsum(counts) // PAIRS_PER_BLOCK
        for some in np.split(np.arange(len(p)), np.flatnonzero(np.diff(block)) + 1):
            count = counts[some]
            i = np.repeat(some, count)
            j = np.arange(count.sum()) + np.repeat(first[some] - np.r_[0, np.cumsum(count)[:-1]], count)
            gap = q[j, :2] - p[i, :2]
            cross = d[i, 0] * e[j, 1] - d[i, 1] * e[j, 0]
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (gap[:, 0] * e[j, 1] - gap[:, 1] * e[j, 0]) / cross
                u = (gap[:, 0] * d[i, 1] - gap[:, 1] * d[i, 0]) / cross
            hit = np.flatnonzero((t >= 0) & (t < 1) & (u >= 0) & (u < 1))
            i, j, t, u = i[hit], j[hit], t[hit], u[hit]
            above = p[i, 2] + t * d[i, 2] > q[j, 2] + u * e[j, 2]
            np.add.at(result, (owner_p[i[above]], owner_q[j[above]]), 1)
    return result & 1


def outer_curve(surface: Surface, loop: np.ndarray) -> np.ndarray:
    """Copia dell'anello appena fuori dal materiale, che non tocca mai la superficie.

    Corre sulla striscia di facce a sinistra dell'anello: ogni punto sta poco sopra uno
    spigolo e due punti di fila stanno sopra la stessa faccia. A differenza di uno
    spostamento lungo le normali dei vertici, vale anche tra pareti quasi a contatto e
    sulle pieghe strette.
    """
    vertices, faces = surface.vertices, surface.faces

    def left_of(a, b):
        """Terzo vertice della faccia che percorre ogni spigolo da a verso b."""
        corners = faces[surface.edge_faces[surface.edge_index(a, b)]]
        forward = (corners == a[:, None, None]) & (np.roll(corners, -1, axis=2) == b[:, None, None])
        if not forward.any(axis=(1, 2)).all():
            raise ValueError("superficie non orientata")
        return np.roll(corners, 1, axis=2)[forward]

    # Per ogni vertice dell'anello: il punto a metà del lato che ci arriva, poi il giro attorno
    # al vertice fino al lato successivo. Tutti i vertici avanzano insieme, un passo per volta.
    here, vertex, after = np.arange(len(loop)), np.roll(loop, -1), np.roll(loop, -2)
    side = left_of(loop, vertex)
    pieces = [(here, loop, vertex, 0.5)]
    while (going := side != after[here]).any():
        here, side = here[going], side[going]
        pieces.append((here, vertex[here], side, 0.3))
        side = left_of(side, vertex[here])
    order = np.argsort(np.concatenate([where for where, *_ in pieces]), kind="stable")
    points = np.concatenate([(1 - share) * vertices[a] + share * vertices[b] for _, a, b, share in pieces])[order]
    normals = np.concatenate([surface.face_normals[surface.edge_faces[surface.edge_index(a, b)]].sum(axis=1) for _, a, b, _ in pieces])[order]
    normals /= np.maximum(np.linalg.norm(normals, axis=1), np.finfo(float).tiny)[:, None]
    return points + PUSH * surface.size * normals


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


def measure_holes(vertices: np.ndarray, faces: np.ndarray, expected: int, known: list[dict] = ()) -> dict:
    """Misura i fori passanti di una mesh chiusa e manifold, dal più stretto.

    located conta i fori trovati: se è minore di expected, l'elenco è incompleto.
    reliable è falso se la prova di allacciamento non torna, di solito perché la
    superficie attraversa sé stessa.
    Ogni foro porta con sé anche i punti dell'anello e le normali della superficie lì.
    Se si passano dei fori già noti, "known" dice a quale corrisponde ogni foro, o None.
    Quelli con "loop_index" hanno un anello valido su questa mesh, che non si cerca di nuovo.
    """
    if expected == 0 or expected > MAX_HOLES:
        return {"located": 0, "reliable": True, "holes": [], "frame": None}
    surface = Surface(vertices, faces)
    pool = {}
    for loop in surface.basis_loops():
        pool[surface.loop_class(loop)] = (surface.length(loop), loop)
    settled = {}
    for index, hole in enumerate(known):
        if "loop_index" in hole and (name := surface.loop_class(hole["loop_index"])):
            pool[name] = (surface.length(hole["loop_index"]), hole["loop_index"])
            settled[name] = index
    searched = {(name, pool[name][0], min(pool[name][0], reach)) for name in settled for reach in REACHES_MM}
    # I giri lunghi attorno al materiale non servono: qui basta una base qualunque.
    basis = tighten(surface, pool, set(searched), rough=True)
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

    chosen = tighten(surface, pool, searched, surrounds_void, settled)
    combinations = null_combinations(rows)
    # Qualche foro compare solo come combinazione di anelli: si cerca attorno a quelli,
    # prima vicino e poi, per i fori più larghi, su tutta la superficie.
    for radius, seeds in ((REACHES_MM[0] / 2, SEEDS_PER_LOOP), (np.inf, 1)):
        if len(chosen) >= expected:
            break
        for recipe in combinations:
            members = [name for i, name in enumerate(basis) if recipe >> i & 1]
            for name in members:
                if in_span(pick_basis(pool, surrounds_void), members):
                    break
                for seed in spread(pool[name][1], seeds):
                    add_loops(surface, pool, seed, radius)
        chosen = tighten(surface, pool, searched, surrounds_void, settled)
    known_as = {**recognize(surface, pool, surrounds_void, known), **settled}
    if known_as:
        chosen = tighten(surface, pool, searched, surrounds_void, known_as)
    slide(surface, pool, [name for name in chosen if name not in settled], loops)
    chosen = tighten(surface, pool, searched, surrounds_void, known_as)
    holes = []
    for name in chosen[:expected]:
        length, loop = pool[name]
        points = surface.vertices[loop]
        holes.append({**describe(points), "loop_mm": length, "loop": points, "loop_index": loop, "loop_normals": surface.normals[loop]})
        if known:
            holes[-1]["known"] = known_as.get(name)
    if known:
        match_by_place(holes, known)
    holes.sort(key=lambda hole: hole["diameter_mm"])
    # Quanto serve a trace_holes per riconoscere questi fori in una versione rielaborata.
    frame = {
        "outer": outer,
        "component": surface.component[[loop[0] for loop in loops]],
        "face_component": surface.component[surface.faces[:, 0]].astype(np.int32),
    }
    return {"located": len(holes), "reliable": len(combinations) == expected, "holes": holes, "frame": frame}


def match_by_place(holes: list[dict], known: list[dict]) -> None:
    """Abbina ai fori noti rimasti quelli misurati quasi nello stesso posto e con un diametro simile.

    Un foro molto aperto può non avere superficie vicino al centro: recognize non saprebbe da dove partire.
    """
    taken, pairs = {hole["known"] for hole in holes}, []
    for index, old in enumerate(known):
        for place, hole in enumerate(holes):
            if index in taken or hole["known"] is not None:
                continue
            size = max(old["diameter_mm"], 1e-9)
            away = np.linalg.norm(np.subtract(hole["center_mm"], old["center_mm"])) / size
            change = abs(np.log(max(hole["diameter_mm"], 1e-9) / size))
            if away <= SAME_PLACE_RATIO and change <= np.log(SAME_HOLE_RATIO):
                pairs.append((away + change, index, place))
    for _, index, place in sorted(pairs):
        if index not in taken and holes[place]["known"] is None:
            holes[place]["known"] = index
            taken.add(index)


def recognize(surface: Surface, pool: dict, accepts, known: list[dict]) -> dict[int, int]:
    """Classi dei fori noti senza un anello valido, dalla più sicura, con la loro posizione in known.

    Il punto più stretto di un tunnel può essere stato misurato altrove lungo lo stesso tunnel.
    Perciò si cerca un anello dove stava quello noto e se ne prende la classe. In un tunnel
    ramificato la base può contenere altri anelli: dare la precedenza a queste classi fa sì
    che un foro già visto resti lo stesso foro.
    """
    # Dentro un tunnel può galleggiare una briciola: contano solo i pezzi che hanno dei fori.
    pierced = np.unique(surface.component[[loop[0] for _, loop in pool.values()]])
    pairs = []
    for index, hole in enumerate(known):
        if "loop_index" in hole:
            continue
        center, size = np.asarray(hole["center_mm"], dtype=float), max(hole["diameter_mm"], 1e-6 * surface.size)
        near = np.array(surface.tree.query_ball_point(center, size), dtype=np.int64)
        near = near[np.argsort(np.linalg.norm(surface.vertices[near] - center, axis=1))]
        seeds = [near[surface.component[near] == piece][:30:10] for piece in pierced]
        for seed in np.concatenate(seeds).tolist():
            for name, loop in surface.short_loops(seed, SAME_HOLE_RATIO * np.pi * size / 2).items():
                found = describe(surface.vertices[loop])
                away = np.linalg.norm(np.subtract(found["center_mm"], center)) / size
                change = abs(np.log(max(found["diameter_mm"], 1e-6 * surface.size) / size))
                if away <= 1 and change <= np.log(SAME_HOLE_RATIO) and accepts(name):
                    pairs.append((away + change, index, name))
                    length = surface.length(loop)
                    if name not in pool or length < pool[name][0]:
                        pool[name] = (length, loop)
    result = {}
    for _, index, name in sorted(pairs):
        if name not in result and index not in result.values():
            result[name] = index
    return result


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
