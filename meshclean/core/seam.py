"""Superfici vicine che si toccano a tratti: trova le zone e sceglie dove unirle e dove separarle.

Nelle mesh fatte dalle AI due superfici accostate, per esempio una cinghia sul corpo, in certi punti si toccano
e in altri no: restano fori minuscoli e attacchi che nessuno ha voluto. Qui si cerca un confine solo: unite
finché il vuoto è più stretto del minimo stampabile, separate da lì in poi.

Da ogni punto della superficie un raggio verso l'esterno misura il vuoto che ha davanti. I punti a metà di quei
vuoti danno la superficie di mezzo, che si prolunga anche dove le due pareti si toccano: è un velo di nodi, ognuno
nel materiale o nel vuoto. Una zona è da correggere se i nodi formano più macchie dell'una o dell'altra specie.
Il confine migliore è un taglio minimo: spostarsi dal vuoto minimo costa, e costa ogni millimetro di confine.
"""

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import igl
import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow
from scipy.spatial import cKDTree

from .diagnose import as_arrays
from .fill import unit
from .patch import densify
from .thickness import WALL_COSINE
from .topology import cross_products, label_graph

# Le misure che seguono sono in vuoti minimi. Tutti i numeri sono da tarare.
STEP = 0.4  # distanza tra i nodi
SAMPLE = 1.0  # distanza tra i raggi
LIMIT = 10 / 3  # il vuoto più largo che si guarda
REACH = 4.5  # fin dove la superficie di mezzo si prolunga nel materiale
NEAR = 2 * REACH  # i vuoti larghi contano solo fino a questa distanza da uno stretto
ISLAND = 10 / 3  # una macchia unita o separata con un raggio sotto questo sparisce
RIM = 5 * STEP  # raggio in cui si guarda se un nodo sta sull'orlo della zona
TINY_SHELL = 18  # volume, al cubo, sotto cui un guscio è una bollicina o un granello
# Un nodo vale se i raggi attorno sono abbastanza paralleli. In un foro tondo i raggi vengono da tutte le parti:
# sotto FLAT, in media, la zona non è fatta di due pareti e non si tocca.
MIN_ALIGNED = 0.45
FLAT = 0.15
# Due macchie in tutto sono una zona pulita: una unita e una separata.
CLEAN_PIECES = 2
MAX_BUBBLES = 2
# La scelta è sicura se con un vuoto minimo diverso di così le macchie restano tante quante.
DOUBT = 0.25
# Riempire una fessura sottile non fa danni, tagliare può indebolire o staccare: il programma taglia da solo se toglie
# al massimo questa parte di ciò che tiene insieme le due superfici, compreso quello che riempie. Altrimenti decide l'utente.
MAX_CUT = 0.1
# Se ne toglie più di così di quelli vicini, entro CUT_REACH, il taglio va guardato.
MAX_LOCAL_CUT = 0.15
CUT_REACH = 10
# La superficie di mezzo si calcola a blocchi di tanti nodi per lato.
BLOCK = 48
# Costo di un mm² di nodi, in unità intere per il taglio minimo; e quello che non si può pagare.
UNIT = 2e5
NEVER = 2_000_000
# Scelte possibili per ogni zona.
CHOICES = ("auto", "keep", "join", "split")
# "join" unisce anche i vuoti larghi fino a questo multiplo del minimo.
JOIN_WIDER = 2
# Direzioni provate per guardare una zona.
VIEWS = 200


class Solid:
    """Mesh pronta per raggi, distanze e domande su dentro e fuori."""

    def __init__(self, mesh: trimesh.Trimesh):
        self.vertices, self.faces = as_arrays(mesh)
        self.normals = unit(cross_products(self.vertices, self.faces))
        self.tree = igl.AABB()
        self.tree.init(self.vertices, self.faces)

    def inside(self, points: np.ndarray) -> np.ndarray:
        if not len(points):
            return np.zeros(0, dtype=bool)
        return np.asarray(igl.fast_winding_number(self.vertices, self.faces, np.ascontiguousarray(points))) > 0.5

    def distance(self, points: np.ndarray) -> np.ndarray:
        """Distanza dalla superficie, senza dire se dentro o fuori."""
        squared = np.asarray(self.tree.squared_distance(self.vertices, self.faces, np.ascontiguousarray(points))[0]).ravel()
        return np.sqrt(np.maximum(squared, 0))

    def cast(self, points: np.ndarray, directions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Prima faccia colpita da ogni raggio, -1 se nessuna, e quanto è lontana."""
        hit, distance, _ = self.tree.intersect_ray_first(self.vertices, self.faces, np.ascontiguousarray(points), np.ascontiguousarray(directions))
        hit = np.asarray(hit)
        return hit, np.where(hit >= 0, np.asarray(distance), np.inf)


@dataclass
class Seams:
    """Nodi della superficie di mezzo nelle zone da correggere, e la descrizione di ogni zona."""

    gap_mm: float
    cells: np.ndarray
    points: np.ndarray
    normals: np.ndarray
    gap: np.ndarray  # vuoto in ogni nodo, 0 nel materiale
    solid: np.ndarray
    core: np.ndarray  # nodi nel materiale lontani da ogni vuoto: qui le superfici sono unite per davvero
    zone: np.ndarray  # posto della zona di ogni nodo in zones
    # Quali nodi unire secondo le alternative della scelta automatica, in ordine di preferenza: solo i ritocchi che
    # tolgono una macchia, tutti, e con un vuoto minimo più largo.
    options: np.ndarray
    zones: list[dict]


def shell_volumes(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Guscio di ogni faccia e volume di ogni guscio, negativo se è una cavità."""
    label = label_graph(np.concatenate([faces[:, :2], faces[:, 1:]]), len(vertices))[1][faces[:, 0]]
    volumes = (vertices[faces[:, 0]] * cross_products(vertices, faces)).sum(axis=1) / 6
    return label, np.bincount(label, weights=volumes)


# --- superficie di mezzo -----------------------------------------------------------------


def find_gaps(solid: Solid, gap_mm: float) -> tuple[np.ndarray, ...]:
    """Punti a metà dei vuoti stretti: posizione, direzione, vuoto, peso e bollicina da cui partono, -1 se nessuna."""
    vertices, faces = densify(solid.vertices, solid.faces, np.full(len(solid.vertices), SAMPLE * gap_mm))
    shell, volumes = shell_volumes(vertices, faces)
    normals = cross_products(vertices, faces)
    area = np.linalg.norm(normals, axis=1) / 2
    real = area > 1e-12
    start, area, shell, outward = vertices[faces[real]].mean(axis=1), area[real], shell[real], unit(normals[real])
    hit, distance = solid.cast(start + 1e-5 * outward, outward)
    # Di fronte ci deve essere una parete quasi parallela che guarda indietro.
    found = (distance < LIMIT * gap_mm) & ((solid.normals[hit] * outward).sum(axis=1) < -WALL_COSINE)
    start, area, shell, outward, distance = (part[found] for part in (start, area, shell, outward, distance))
    middle = start + outward * distance[:, None] / 2
    tight = distance < gap_mm
    if not tight.any():
        return tuple(part[:0] for part in (middle, outward, distance, area, shell))
    near = np.isfinite(cKDTree(middle[tight]).query(middle, distance_upper_bound=NEAR * gap_mm)[0])
    shell = np.where(np.abs(volumes[shell]) < TINY_SHELL * gap_mm**3, shell, -1)
    # I vuoti stretti contano di più: lì la direzione è più precisa.
    weight = area / (distance + gap_mm / 3)
    return tuple(part[near] for part in (middle, outward, distance, weight, shell))


def spread(cells: np.ndarray, middle: np.ndarray, outward: np.ndarray, weight: np.ndarray, floor: float, step: float) -> tuple | None:
    """Nodi attorno ai punti dati: celle attraversate dalla loro superficie media. middle parte dalla cella 0."""
    width = REACH / 3 / STEP
    corner = cells.min(axis=0) - int(np.ceil(3 * width))
    shape = tuple(cells.max(axis=0) + int(np.ceil(3 * width)) + 1 - corner)
    place = tuple((cells - corner).T)

    def blur(values: np.ndarray) -> np.ndarray:
        grid = np.zeros(shape, dtype=np.float32)
        np.add.at(grid, place, (values * weight).astype(np.float32))
        return gaussian_filter(grid, width, truncate=3)

    total = blur(np.ones(len(middle)))
    at = np.argwhere(total > floor)
    if not len(at):
        return None
    index = tuple(at.T)
    total = total[index].astype(np.float64)
    at = at + corner
    points = at * step
    center = np.column_stack([blur(middle[:, axis])[index] / total for axis in range(3)])
    # Direzione in cui i raggi sono più allineati, senza badare al verso.
    spin = np.empty((len(at), 3, 3))
    for a in range(3):
        for b in range(a, 3):
            spin[:, a, b] = spin[:, b, a] = blur(outward[:, a] * outward[:, b])[index] / total
    values, vectors = np.linalg.eigh(spin)
    normal = vectors[:, :, 2]
    off = ((points - center) * normal).sum(axis=1)
    keep = (np.abs(off) <= 0.51 * step * np.abs(normal).max(axis=1)) & (values[:, 2] > MIN_ALIGNED)
    aligned = values[:, 2] - values[:, 1]
    return at[keep], (points - off[:, None] * normal)[keep], normal[keep], aligned[keep]


def middle_surface(middle: np.ndarray, outward: np.ndarray, weight: np.ndarray, gap_mm: float) -> tuple[np.ndarray, ...]:
    """Celle, posizioni, direzioni e allineamento dei nodi. Si lavora a blocchi, perché il modello può essere grande."""
    step, margin = STEP * gap_mm, int(np.ceil(REACH / STEP)) + 1
    low = middle.min(axis=0)
    cells = ((middle - low) / step + 0.5).astype(np.int64)
    floor = 1e-6 * np.median(weight)
    # Ogni punto serve al suo blocco e a quelli da cui dista meno del margine.
    blocks = np.unique(np.concatenate([(cells + margin * (np.array(side) - 1)) // BLOCK for side in np.ndindex(3, 3, 3)]), axis=0)
    tree = cKDTree(cells.astype(np.float64))

    def work(block: np.ndarray) -> tuple | None:
        start = block * BLOCK
        near = np.sort(tree.query_ball_point(start + BLOCK / 2, BLOCK / 2 + margin, p=np.inf)).astype(np.int64)
        if not len(near):
            return None
        corner = start * step
        found = spread(cells[near] - start, middle[near] - low - corner, outward[near], weight[near], floor, step)
        if found is None:
            return None
        at, points, normals, aligned = found
        own = ((at >= 0) & (at < BLOCK)).all(axis=1)
        return at[own] + start, points[own] + corner + low, normals[own], aligned[own]

    with ThreadPoolExecutor(os.cpu_count()) as pool:
        parts = [part for part in pool.map(work, blocks) if part is not None]
    return tuple(np.concatenate(columns) for columns in zip(*parts))


def link_cells(cells: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Coppie di celle che si toccano, anche solo in un angolo, e la loro distanza in celle."""
    cells = cells - cells.min(axis=0) + 1
    size = cells.max(axis=0) + 2
    key = np.ravel_multi_index(cells.T, size)
    order = np.argsort(key)
    key = key[order]
    pairs, far = [], []
    for step in np.ndindex(3, 3, 3):
        step = np.array(step) - 1
        if tuple(step) <= (0, 0, 0):
            continue
        wanted = np.ravel_multi_index((cells + step).T, size)
        place = np.minimum(np.searchsorted(key, wanted), len(key) - 1)
        found = np.flatnonzero(key[place] == wanted)
        pairs.append(np.column_stack([found, order[place[found]]]))
        far.append(np.full(len(found), np.linalg.norm(step)))
    return np.concatenate(pairs), np.concatenate(far)


# --- scelta ------------------------------------------------------------------------------


def patches(chosen: np.ndarray, links: np.ndarray) -> np.ndarray:
    """Numero della macchia di ogni nodo, unendo solo quelli scelti."""
    return label_graph(links[chosen[links].all(axis=1)], len(chosen))[1]


def count_patches(chosen: np.ndarray, links: np.ndarray) -> int:
    return len(np.unique(patches(chosen, links)[chosen]))


def on_rim(points: np.ndarray, radius: float) -> np.ndarray:
    """Quanto un nodo sta sull'orlo della zona: 1 su un bordo dritto, 0 in mezzo anche se lì attorno manca qualche nodo."""
    pairs = cKDTree(points).query_pairs(radius, output_type="ndarray")
    n = len(points)
    total = points.copy()
    for a, b in ((0, 1), (1, 0)):
        for axis in range(3):
            total[:, axis] += np.bincount(pairs[:, a], weights=points[pairs[:, b], axis], minlength=n)
    count = 1 + np.bincount(pairs.ravel(), minlength=n)
    # Su un bordo dritto il centro del mezzo disco dista 0,42 raggi.
    shift = np.linalg.norm(total / count[:, None] - points, axis=1) / (0.42 * radius)
    return np.clip((shift - 0.6) / 0.4, 0, 1)


def decide(points: np.ndarray, gap: np.ndarray, solid: np.ndarray, core: np.ndarray, links: np.ndarray, far: np.ndarray, gap_mm: float, target: float) -> np.ndarray:
    """Quali nodi unire, con un taglio minimo. target è il vuoto a cui unire e separare costano uguale."""
    n = len(points)
    step = STEP * gap_mm
    border = ISLAND * gap_mm**2 / 2  # costo di un mm di confine
    # Con otto vicini su un piano questi pesi misurano la lunghezza del confine.
    side = np.maximum(1, UNIT * border * step * np.pi / 8 / far)
    join = (target - np.minimum(gap, 3 * gap_mm)) * step**2 * UNIT
    # Oltre l'orlo della zona c'è il vuoto: per chi sta lì unirsi crea un confine in più.
    join = np.where(solid, join, join - UNIT * border * step * on_rim(points, RIM * gap_mm))
    join = np.where(core, NEVER, join).astype(np.int64)
    source, sink = n, n + 1
    wants, refuses = np.flatnonzero(join > 0), np.flatnonzero(join < 0)
    rows = np.concatenate([links[:, 0], links[:, 1], np.full(len(wants), source), refuses])
    columns = np.concatenate([links[:, 1], links[:, 0], wants, np.full(len(refuses), sink)])
    weights = np.concatenate([side, side, join[wants], -join[refuses]]).astype(np.int32)
    graph = csr_matrix((weights, (rows, columns)), shape=(n + 2, n + 2))
    rest = graph - maximum_flow(graph, source, sink).flow
    rest.data = (rest.data > 0).astype(np.int32)
    rest.eliminate_zeros()
    joined = np.zeros(n + 2, dtype=bool)
    joined[breadth_first_order(rest, source, return_predecessors=False)] = True
    return joined[:n]


def needed_only(joined: np.ndarray, solid: np.ndarray, links: np.ndarray) -> np.ndarray:
    """Annulla i ritocchi che non tolgono nessuna macchia, dal più ampio: le fessure pulite restano come sono."""
    def pieces(option: np.ndarray) -> int:
        return count_patches(option, links) + count_patches(~option, links)

    # Riempire e tagliare sono ritocchi distinti anche quando si toccano.
    label = np.where(joined & ~solid, patches(joined & ~solid, links), np.where(solid & ~joined, len(solid) + patches(solid & ~joined, links), -1))
    names, size = np.unique(label[label >= 0], return_counts=True)
    count = pieces(joined)
    for name in names[np.argsort(-size, kind="stable")]:
        option = np.where(label == name, solid, joined)
        if (new := pieces(option)) <= count:
            joined, count = option, new
    return joined


def cut_share(points: np.ndarray, solid: np.ndarray, joined: np.ndarray, reach: float) -> float:
    """Quanto si taglia rispetto a tutto ciò che tiene insieme le superfici vicino ai tagli."""
    cut = solid & ~joined
    if not cut.any():
        return 0.0
    near = np.isfinite(cKDTree(points[cut]).query(points[solid | joined], distance_upper_bound=reach)[0])
    return float(cut.sum() / near.sum())


def kept_nodes(seams: Seams, mine: np.ndarray, holes: list[dict]) -> np.ndarray:
    """Nodi da non toccare: quelli attorno ai fori da tenere, con tutta la finestra in cui passano."""
    points, kept = seams.points[mine], np.zeros(len(mine), dtype=bool)
    for hole in holes:
        kept |= np.linalg.norm(points - hole["center_mm"], axis=1) <= hole["diameter_mm"] / 2 + REACH * seams.gap_mm
    if kept.any():
        empty = ~seams.solid[mine]
        label = patches(empty, link_cells(seams.cells[mine])[0])
        kept |= empty & np.isin(label, label[kept & empty])
    return kept


def choose(seams: Seams, index: int, choice: str) -> tuple[np.ndarray, list[np.ndarray]]:
    """Nodi della zona e quali unire, secondo la scelta fatta. Le alternative sono in ordine di preferenza."""
    mine = np.flatnonzero(seams.zone == index)
    if choice == "auto":
        return mine, list(seams.options[:, mine])
    solid = seams.solid[mine]
    if choice == "keep":
        return mine, []
    links, far = link_cells(seams.cells[mine])
    if choice == "join":
        return mine, [solid | decide(seams.points[mine], seams.gap[mine], solid, seams.core[mine], links, far, seams.gap_mm, JOIN_WIDER * seams.gap_mm)]
    # Separare: restano unite solo le macchie che continuano dentro il materiale.
    label = patches(solid, links)
    kept = np.unique(label[seams.core[mine]])
    return mine, [solid & np.isin(label, kept)]


# --- zone --------------------------------------------------------------------------------


def best_view(solid: Solid, points: np.ndarray) -> list[float]:
    """Direzione da cui si vedono più punti, cioè da cui conviene guardare la zona."""
    turn = np.arange(VIEWS) + 0.5
    height, angle = 1 - 2 * turn / VIEWS, np.pi * (1 + 5**0.5) * turn
    directions = np.column_stack([np.sqrt(1 - height**2) * np.cos(angle), np.sqrt(1 - height**2) * np.sin(angle), height])
    points = points[np.linspace(0, len(points) - 1, min(len(points), 60)).astype(int)]
    hit, _ = solid.cast(np.repeat(points, VIEWS, axis=0), np.tile(directions, (len(points), 1)))
    free = (hit < 0).reshape(len(points), VIEWS).sum(axis=0).astype(np.float64)
    # Tra direzioni simili si preferisce quella in mezzo alle altre buone.
    free = np.maximum(directions @ directions.T - 0.7, 0) @ free
    return directions[free.argmax()].tolist()


def find_seams(mesh: trimesh.Trimesh, gap_mm: float) -> Seams | None:
    """Zone in cui due superfici si toccano a tratti, dalla più ampia, con la scelta automatica. None se non ce ne sono."""
    solid = Solid(mesh)
    middle, outward, distance, weight, shell = find_gaps(solid, gap_mm)
    if not len(middle):
        return None
    cells, points, normals, aligned = middle_surface(middle, outward, weight, gap_mm)
    if not len(cells):
        return None
    filled = solid.inside(points)
    far, near = cKDTree(middle).query(points, k=min(4, len(middle)))
    far, near = far.reshape(len(points), -1), near.reshape(len(points), -1)
    gap = np.where(filled, 0, distance[near].mean(axis=1))
    core = filled & (far[:, 0] > 0.8 * REACH * gap_mm)
    keep = filled | (far[:, 0] < 2.5 * STEP * gap_mm)
    cells, points, normals, aligned, filled, gap, core = (part[keep] for part in (cells, points, normals, aligned, filled, gap, core))

    links, _ = link_cells(cells)
    label = patches(np.ones(len(cells), dtype=bool), links)
    size = np.bincount(label)
    pieces = np.zeros(len(size), dtype=np.int64)
    counted = []
    for chosen in (filled, ~filled):
        # Ogni macchia sta in una zona sola: basta contare i nomi diversi.
        names = np.unique(np.column_stack([label[chosen], patches(chosen, links)[chosen]]), axis=0)
        counted.append(np.bincount(names[:, 0], minlength=len(size)))
        pieces += counted[-1]
    lean = np.bincount(label, weights=aligned) / size
    small = np.flatnonzero(shell >= 0)
    close, node = cKDTree(points).query(middle[small], distance_upper_bound=2 * STEP * gap_mm)
    small, node = small[np.isfinite(close)], node[np.isfinite(close)]
    bubbles = np.bincount(np.unique(np.column_stack([label[node], shell[small]]), axis=0)[:, 0], minlength=len(size))
    wrong = np.flatnonzero((pieces > CLEAN_PIECES) & ((lean > FLAT) | (bubbles > MAX_BUBBLES)))
    if not len(wrong):
        return None

    wrong = wrong[np.argsort(-size[wrong], kind="stable")]
    place = np.full(len(size), -1)
    place[wrong] = np.arange(len(wrong))
    zone = place[label]
    keep = zone >= 0
    seams = Seams(gap_mm, cells[keep], points[keep], normals[keep], gap[keep], filled[keep], core[keep], zone[keep], np.zeros((3, keep.sum()), dtype=bool), [])
    for index, name in enumerate(wrong):
        seams.zones.append({"number": index + 1, **describe_zone(solid, seams, index), "bubbles": int(bubbles[name]), "spots": int(counted[0][name]), "windows": int(counted[1][name])})
    return seams


def describe_zone(solid: Solid, seams: Seams, index: int) -> dict:
    """Fa la scelta automatica per una zona e la descrive.

    pieces sono le macchie prima e dopo, contando le due specie. held dice che i tagli sono troppi per farli da soli.
    """
    mine = np.flatnonzero(seams.zone == index)
    points, gap, filled, core = seams.points[mine], seams.gap[mine], seams.solid[mine], seams.core[mine]
    links, far = link_cells(seams.cells[mine])
    options = [decide(points, gap, filled, core, links, far, seams.gap_mm, scale * seams.gap_mm) for scale in (1, 1 - DOUBT, 1 + DOUBT)]
    joined = options[0]
    held, risky = (max(cut_share(points, filled, option, reach) for option in options[::2]) > limit
                   for limit, reach in ((MAX_CUT, np.inf), (MAX_LOCAL_CUT, CUT_REACH * seams.gap_mm)))
    chosen = [needed_only(joined, filled, links), joined, options[2]]
    seams.options[:, mine] = [option | filled for option in chosen] if held else chosen
    counts = [(count_patches(option, links), count_patches(~option, links)) for option in options]
    changed = points[joined != filled]
    around = changed if len(changed) else points
    center = around[np.linalg.norm(around - around.mean(axis=0), axis=1).argmin()]
    share = (STEP * seams.gap_mm) ** 2
    return {
        "center_mm": center.tolist(), "radius_mm": float(np.percentile(np.linalg.norm(around - center, axis=1), 90)), "axis": best_view(solid, around),
        "area_mm2": len(mine) * share, "joined_mm2": int((joined & ~filled).sum()) * share, "split_mm2": int((~joined & filled).sum()) * share,
        "pieces": [count_patches(filled, links) + count_patches(~filled, links), sum(counts[0])],
        "sure": counts[0] == counts[1] == counts[2] and not (held or risky), "held": held, "choice": "auto",
    }
