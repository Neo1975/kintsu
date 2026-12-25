"""Rimette nella base a quad i fori e i pezzi che il reticolo ha sbagliato.

Dove due pareti sono vicine quanto un quad, Instant Meshes le salda o le strappa: si perdono fori veri e ne
nascono di finti, e un reticolo più fitto li cambia senza farli tornare. Qui la base si confronta col modello:
le facce dubbie formano delle zone, e una zona è giusta se ha gli stessi pezzi e lo stesso numero di Eulero
della parte di modello che le sta sotto. Quelle sbagliate si allargano finché i bordi delle due parti
corrispondono uno a uno, poi al posto della zona si mette un ritaglio del modello e si cuciono i bordi.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix, eye
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from .deviation import build_tree
from .fill import boundary_loops, unit
from .fit import Target, untie
from .lattice import Grid
from .patch import densify, merge_squares, sew, thin_out
from .quadmesh import Links, QuadMesh, crossed_quads, split
from .topology import build_edges, corner_fans, cross_products, label_graph

# Le misure che seguono sono in lati della faccia della base che sta lì. Tutti i numeri sono da tarare.
# I triangoli del modello si dividono finché non sono lunghi al massimo tanto: uno solo può coprire decine di quad.
MODEL_SIDE = 1.4
# Una faccia è dubbia se la superficie più vicina sta oltre MAX_GAP o guarda altrove (coseno sotto DOUBT_COSINE).
# Se la più vicina guarda altrove si cerca prima, tra le NEARBY più vicine e non oltre REACH, una che guardi
# dalla stessa parte (SAME_SIDE).
DOUBT_COSINE = 0.2
SAME_SIDE = 0.5
MAX_GAP = 0.5
REACH = 1.2
NEARBY = 48
# Sono dubbie anche due facce attaccate su una superficie e a più di tanti passi sull'altra.
MAX_STEPS = 4
# Grani e bolle interne che il reticolo ha perso non si rimettono: sono i pezzi con meno di MIN_PIECE_FACES facce, se
# la base non ne segue da vicino (entro CLOSE lati) almeno la quota COVERED.
MIN_PIECE_FACES = 24
CLOSE = 0.1
COVERED = 0.5
# Macchie e vuoti con un'area sotto questa (in lati al quadrato) sono rumore del confronto; nel ritaglio da cucire
# le macchie contano di più. Un vuoto della zona con meno facce di MIN_HOLE_FACES si riempie.
NOISE = 4
PATCH_NOISE = 0.5
MIN_HOLE_FACES = 6
# Due parti sono la stessa se hanno in comune almeno questa quota di area.
SAME_AREA = 0.8
# Spazio lasciato per la cucitura: si prova in quest'ordine.
SEAMS = (0.7, 0.35, 1.1, 0.1)
# Due anelli si corrispondono se la distanza media è sotto questo multiplo di un lato più lo spazio della cucitura.
MAX_LOOP_DISTANCE = 2
# Facce attorno alla zona in cui base e modello devono avere la stessa forma.
COLLAR = 3
# Le zone si allargano al massimo tante volte; dopo WIDER_AFTER si allargano di più, e ogni tanto tutto attorno.
ROUNDS = 30
WIDER_AFTER = 3
ALL_AROUND_EVERY = 4
# Una zona ancora sbagliata con più facce di così si lascia com'è.
MAX_ZONE = 8000
# Si ripassa, al massimo tante volte in tutto, finché la forma non è quella del modello.
PASSES = 3


class Skin:
    """Superficie a triangoli divisa in celle: per la base sono le facce del reticolo, per il modello i triangoli."""

    def __init__(self, vertices: np.ndarray, faces: np.ndarray, cell: np.ndarray | None = None, count: int | None = None):
        self.vertices, self.faces = vertices, faces
        self.cell = np.arange(len(faces)) if cell is None else cell
        self.count = len(faces) if count is None else count
        self.normals = cross_products(vertices, faces)
        self.area = np.bincount(self.cell, weights=np.linalg.norm(self.normals, axis=1) / 2, minlength=self.count)
        self.normals = unit(self.normals)
        edges = build_edges(faces, len(vertices))
        self.ends = edges.ends
        pairs = np.flatnonzero(edges.counts == 2)
        beside = np.sort(self.cell[np.column_stack([edges.faces_of(pairs, slot) for slot in range(2)])], axis=1)
        beside = beside[beside[:, 0] != beside[:, 1]]
        self.links = np.column_stack(np.divmod(np.unique(beside[:, 0] * self.count + beside[:, 1]), self.count))

    @classmethod
    def of_grid(cls, grid: Grid, base: QuadMesh) -> "Skin":
        """I quad di un reticolo, divisi secondo la faccia da cui vengono."""
        return cls(base.vertices, split(base.quads), np.tile(grid.to_quads()[1], 2), len(grid.faces))

    def part(self, cells: np.ndarray) -> tuple["Skin", np.ndarray, np.ndarray]:
        """Solo le celle scelte, con i loro numeri e quelli dei vertici in questa superficie."""
        picked, chosen = cells[self.cell], np.flatnonzero(cells)
        used, faces = np.unique(self.faces[picked], return_inverse=True)
        new = np.cumsum(cells) - 1
        return Skin(self.vertices[used], faces.reshape(-1, 3), new[self.cell[picked]], len(chosen)), chosen, used

    def islands(self, chosen: np.ndarray) -> np.ndarray:
        """Numero della macchia di ogni cella, unendo solo quelle scelte."""
        return label_graph(self.links[chosen[self.links].all(axis=1)], self.count)[1]

    def widen(self, chosen: np.ndarray, steps: int = 1) -> np.ndarray:
        for _ in range(steps):
            a, b = self.links.T
            wider = chosen.copy()
            wider[b[chosen[a]]] = wider[a[chosen[b]]] = True
            chosen = wider
        return chosen

    def tidy(self, chosen: np.ndarray, weight: np.ndarray, spot: float, gap: float) -> np.ndarray:
        """Toglie le macchie che pesano meno di spot, poi riempie i vuoti nelle altre che pesano meno di gap."""
        label = self.islands(chosen)
        chosen = chosen & (np.bincount(label, weights=weight)[label] >= spot)
        rest = ~chosen
        label = self.islands(rest)
        across = self.links[chosen[self.links[:, 0]] != chosen[self.links[:, 1]]]
        touching = np.zeros(self.count, dtype=bool)
        touching[label[across[rest[across]]]] = True
        return chosen | (rest & touching[label] & (np.bincount(label, weights=weight)[label] < gap))

    def shape(self, chosen: np.ndarray | None = None) -> tuple[int, int]:
        """Pezzi e numero di Eulero delle celle scelte, o di tutte: insieme dicono quanti fori hanno."""
        chosen = np.ones(self.count, dtype=bool) if chosen is None else chosen
        faces = self.faces[chosen[self.cell]]
        if not len(faces):
            return 0, 0
        edges = build_edges(faces, len(self.vertices))
        # Un vertice strozzato conta una volta per ogni punta, come se fossero staccate.
        return len(np.unique(self.islands(chosen)[chosen])), corner_fans(edges)[0] - len(edges.ends) + len(faces)

    def pinched(self, chosen: np.ndarray) -> np.ndarray:
        """Vertici in cui il bordo delle celle scelte passa più di una volta."""
        edges = build_edges(self.faces[chosen[self.cell]], len(self.vertices))
        return np.bincount(edges.ends[edges.counts == 1].ravel(), minlength=len(self.vertices)) > 2

    def loops(self, chosen: np.ndarray) -> tuple[list[np.ndarray], int]:
        """Anelli di bordo delle celle scelte, nel verso delle loro facce, e quanti lati non ne formano uno."""
        loops, stray = boundary_loops(self.faces[chosen[self.cell]], len(self.vertices))
        return [loop[::-1] for loop, _ in loops], stray

    def cells_at(self, vertices: np.ndarray) -> np.ndarray:
        """Celle che toccano almeno uno di questi vertici, dati come maschera."""
        touched = np.zeros(self.count, dtype=bool)
        touched[self.cell[vertices[self.faces].any(axis=1)]] = True
        return touched


# --- confronto ---------------------------------------------------------------------------


def nearest_face(points: np.ndarray, normals: np.ndarray, skin: Skin, reach) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Faccia di skin più vicina a ogni punto, quanto dista e se guarda da un'altra parte.

    reach dà, per le facce trovate, fin dove cercarne una che guardi dalla stessa parte.
    """
    squared, face, _ = (np.asarray(part) for part in build_tree(skin.vertices, skin.faces).squared_distance(skin.vertices, skin.faces, points))
    face, gap = face.ravel(), np.sqrt(np.maximum(squared.ravel(), 0))
    away = (skin.normals[face] * normals).sum(axis=1) < DOUBT_COSINE
    if (lost := np.flatnonzero(away)).size:
        centers = skin.vertices[skin.faces].mean(axis=1)
        far, near = cKDTree(centers).query(points[lost], k=min(NEARBY, len(centers)))
        far = np.where((skin.normals[near] * normals[lost][:, None]).sum(axis=2) >= SAME_SIDE, far, np.inf)
        rows, best = np.arange(len(lost)), far.argmin(axis=1)
        found = far[rows, best] < reach(face)[lost]
        lost, chosen = lost[found], near[rows, best][found]
        face[lost], away[lost] = chosen, False
        gap[lost] = np.abs(((points[lost] - centers[chosen]) * skin.normals[chosen]).sum(axis=1))
    return face, gap, away


def far_apart(pairs: np.ndarray, links: np.ndarray, count: int, steps: int) -> np.ndarray:
    """Quali coppie non si raggiungono in steps passi (pari)."""
    ends = np.concatenate([links, links[:, ::-1]])
    step = (coo_matrix((np.ones(len(ends), dtype=bool), tuple(ends.T)), shape=(count, count)) + eye(count, dtype=bool)).tocsr()
    names, place = np.unique(pairs, return_inverse=True)
    reached = eye(count, dtype=bool, format="csr")[names]
    for _ in range(steps // 2):
        reached = reached @ step
    first, second = place.reshape(-1, 2).T
    return np.asarray(reached[first].multiply(reached[second]).sum(axis=1)).ravel() == 0


def nearest_cell(points: np.ndarray, skin: Skin) -> np.ndarray:
    found = build_tree(skin.vertices, skin.faces).squared_distance(skin.vertices, skin.faces, points)[1]
    return skin.cell[np.asarray(found).ravel()]


def match(vertices: np.ndarray, faces: np.ndarray, base: Skin, size: np.ndarray) -> tuple[Skin, np.ndarray, np.ndarray]:
    """Modello pronto per il confronto, faccia della base che copre ogni suo triangolo, e facce dubbie della base."""
    model = Skin(*densify(vertices, faces, MODEL_SIDE * size[nearest_cell(vertices, base)]))
    face, gap, away = nearest_face(model.vertices[model.faces].mean(axis=1), model.normals, base, lambda found: REACH * size[base.cell[found]])
    owner = base.cell[face]
    wrong = away | (gap > MAX_GAP * size[owner])
    label, followed = model.islands(np.ones(model.count, dtype=bool)), ~away & (gap <= CLOSE * size[owner])
    area = np.bincount(label, weights=model.area)
    keep = (area >= MIN_PIECE_FACES * np.median(size) ** 2) | (np.bincount(label, weights=model.area * followed) > COVERED * area)
    if not keep.all():
        keep = keep[label]
        model, owner, wrong = model.part(keep)[0], owner[keep], wrong[keep]
    doubtful = np.zeros(base.count, dtype=bool)
    doubtful[owner[wrong]] = True

    face, gap, away = nearest_face(base.vertices[base.faces].mean(axis=1), base.normals, model, lambda _: REACH * size[base.cell])
    wrong = away | (gap > MAX_GAP * size[base.cell])
    doubtful[base.cell[wrong]] = doubtful[owner[face[wrong]]] = True

    # Una saldatura unisce facce lontane sul modello, uno strappo separa facce vicine.
    seams = np.unique(np.sort(owner[model.links], axis=1), axis=0)
    seams = seams[seams[:, 0] != seams[:, 1]]
    doubtful[seams[far_apart(seams, base.links, base.count, MAX_STEPS)]] = True
    # I passi sul modello si contano sulle facce della base che lo coprono: i suoi triangoli possono essere sottilissimi.
    sample = np.empty(base.count, dtype=np.int64)
    sample[base.cell[::-1]] = face[::-1]
    doubtful[base.links[far_apart(owner[sample[base.links]], seams, base.count, MAX_STEPS)]] = True
    return model, owner, doubtful


# --- zone --------------------------------------------------------------------------------


class Healer:
    def __init__(self, vertices: np.ndarray, faces: np.ndarray, grid: Grid, base: QuadMesh):
        self.base, self.corners = Skin.of_grid(grid, base), len(grid.vertices)
        rings = grid.rings()
        self.size = np.array([np.linalg.norm(grid.vertices[ring] - grid.vertices[ring[1:] + ring[:1]], axis=1).mean() for ring in rings])
        self.model, self.owner, self.doubtful = match(vertices, faces, self.base, self.size)

    def split_zones(self, zone: np.ndarray) -> np.ndarray:
        """Numero di zona di ogni faccia, -1 fuori. Due macchie che sul modello si toccano sono una zona sola."""
        label = np.where(zone, self.base.islands(zone), -1)
        ends = label[self.owner[self.model.links]]
        joined = label_graph(ends[(ends >= 0).all(axis=1)], self.base.count)[1]
        return np.where(zone, joined[label], -1)

    def find_patches(self) -> tuple[list[tuple], int]:
        """Zone da sostituire: facce della base, triangoli del modello e coppie di anelli. E quante restano sbagliate."""
        base = self.base
        zone, failed_in, failures, known = base.widen(self.doubtful), np.full(base.count, -1), 0, {}
        patches, wrong = [], 0
        for turn in range(ROUNDS):
            if not zone.any():
                break
            zone = base.tidy(zone, np.ones(base.count), 0, MIN_HOLE_FACES)
            while (pinched := base.pinched(zone)).any():
                zone |= base.cells_at(pinched)
            label, patches, wrong = self.split_zones(zone), [], 0
            more, free = np.zeros((2, base.count), dtype=bool)
            for name in np.unique(label[zone]):
                mine = label == name
                # Due errori opposti nella stessa zona darebbero il conto giusto.
                forced = len(np.unique(failed_in[mine & (failed_in >= 0)])) > 1
                key = forced, np.flatnonzero(mine).tobytes()
                if key not in known:
                    known[key] = self.judge(mine, forced)
                right, patch, wider = known[key]
                if right:
                    free |= mine
                elif patch:
                    patches.append((mine, *patch))
                else:
                    wrong += 1
                    if not forced:
                        failed_in[mine], failures = failures, failures + 1
                    if mine.sum() > MAX_ZONE:
                        free |= mine
                        continue
                    more |= base.widen(wider, min(max(turn - WIDER_AFTER, 0), WIDER_AFTER))
                    if not wider.any() or turn % ALL_AROUND_EVERY == ALL_AROUND_EVERY - 1:
                        more |= base.widen(mine)
            if not wrong:
                break
            zone = (zone & ~free) | more
            failed_in[free] = -1
        return patches, wrong

    def judge(self, zone: np.ndarray, forced: bool) -> tuple[bool, tuple | None, np.ndarray]:
        """Se la zona è giusta; altrimenti il ritaglio che la sostituisce, o le facce da aggiungere per trovarlo.

        forced: da sostituire anche se il conto torna.
        """
        nothing = np.zeros(self.base.count, dtype=bool)
        around = self.base.widen(zone, COLLAR + 1)
        base, base_cells, base_vertices = self.base.part(around)
        model, model_cells, model_vertices = self.model.part(around[self.owner])
        owner = (np.cumsum(around) - 1)[self.owner[model_cells]]
        zone, size = zone[base_cells], float(self.size[zone].mean())
        inside = model.tidy(zone[owner], model.area, NOISE * size**2, NOISE * size**2)
        if not inside.any():
            return True, None, nothing
        shape = model.shape(inside)
        if not forced and shape == base.shape(zone) and self.same_parts(model, inside, base, zone, owner):
            return True, None, nothing

        across = model.links[inside[model.links[:, 0]] != inside[model.links[:, 1]]]
        depth = walk(model, np.unique(model.faces[across[inside[across]]]), 2 * size)[model.faces].min(axis=1)
        # Le metà dei lati si rifanno alla fine: per cucire bastano gli angoli delle facce.
        base_loops, base_stray = base.loops(zone)
        base_loops = [loop[base_vertices[loop] < self.corners] for loop in base_loops]
        best = None
        for seam in SEAMS:
            core = inside & (depth > seam * size)
            core = model.tidy(core, model.area, PATCH_NOISE * size**2, NOISE * size**2) & inside
            while core.any() and (pinched := model.pinched(core)).any():
                core &= ~model.cells_at(pinched)
            if not core.any():
                continue
            loops, stray = model.loops(core)
            first, second = pair_loops([base.vertices[loop] for loop in base_loops], [model.vertices[loop] for loop in loops], seam * size)
            alone = len(base_loops) + len(loops) - 2 * len(first)
            if not alone + stray + base_stray and (model.shape(core)[1] == shape[1] or same_collar(model, inside, core, base, zone, owner, size)):
                pairs = [(base_vertices[base_loops[i]], model_vertices[loops[j]]) for i, j in zip(first, second)]
                return False, (model_cells[core], pairs), nothing
            if best is None or alone < best[0]:
                best = alone, np.delete(np.arange(len(base_loops)), first), [loops[j] for j in np.delete(np.arange(len(loops)), second)]
        wider = np.zeros(base.count, dtype=bool)
        if best:
            corners = np.zeros(len(base.vertices), dtype=bool)
            for index in best[1]:
                corners[base_loops[index]] = True
            wider |= base.cells_at(corners)
            outer = np.unique(across[~inside[across]])
            if best[2] and len(outer):
                gap = cKDTree(model.vertices[np.concatenate(best[2])]).query(model.vertices[model.faces[outer]].mean(axis=1))[0]
                wider[owner[outer[gap < 1.5 * size]]] = True
        nothing[base_cells[wider & ~zone]] = True
        return False, None, nothing

    def same_parts(self, model: Skin, inside: np.ndarray, base: Skin, zone: np.ndarray, owner: np.ndarray) -> bool:
        """Ogni parte della zona sta sopra una sola parte del modello, con la stessa forma: non basta il conto totale."""
        parts, pieces = (np.unique(skin.islands(chosen)[chosen], return_inverse=True)[1] for skin, chosen in ((base, zone), (model, inside)))
        on = np.full(base.count, -1)
        on[zone] = parts
        on = on[owner[inside]]
        shared = np.zeros((pieces.max() + 1, parts.max() + 1))
        np.add.at(shared, (pieces[on >= 0], on[on >= 0]), model.area[inside][on >= 0])
        rows, columns = linear_sum_assignment(-shared)
        if (shared[rows, columns] < SAME_AREA * shared.sum(axis=1)[rows]).any():
            return False
        cells, faces = np.flatnonzero(zone), np.flatnonzero(inside)
        return all(
            model.shape(np.isin(np.arange(model.count), faces[pieces == row])) == base.shape(np.isin(np.arange(base.count), cells[parts == column]))
            for row, column in zip(rows, columns)
        )


def walk(skin: Skin, start: np.ndarray, limit: float) -> np.ndarray:
    """Distanza di ogni vertice da quelli di partenza, lungo i lati. Infinita oltre limit."""
    if not len(start):
        return np.full(len(skin.vertices), np.inf)
    a, b = skin.ends.T
    length = np.maximum(np.linalg.norm(skin.vertices[a] - skin.vertices[b], axis=1), 1e-9)
    graph = coo_matrix((length, (a, b)), shape=(len(skin.vertices),) * 2).tocsr()
    return dijkstra(graph, directed=False, indices=start, min_only=True, limit=limit)


def pair_loops(first: list[np.ndarray], second: list[np.ndarray], slack: float) -> tuple[np.ndarray, np.ndarray]:
    """Abbina gli anelli vicini, uno a uno. slack è lo spazio lasciato apposta tra i due bordi."""
    trees, others = [cKDTree(loop) for loop in first], [cKDTree(loop) for loop in second]
    cost = np.array([
        [max(other.query(loop)[0].mean(), tree.query(facing)[0].mean()) for facing, other in zip(second, others)]
        for loop, tree in zip(first, trees)
    ]).reshape(len(first), len(second))
    rows, columns = linear_sum_assignment(cost)
    side = np.array([np.linalg.norm(loop - np.roll(loop, 1, axis=0), axis=1).mean() for loop in first]).reshape(-1)
    close = cost[rows, columns] < MAX_LOOP_DISTANCE * (side[rows] + slack)
    return rows[close], columns[close]


def same_collar(model: Skin, inside: np.ndarray, core: np.ndarray, base: Skin, zone: np.ndarray, owner: np.ndarray, size: float) -> bool:
    """Attorno alla zona, quel che resta del modello tolto il ritaglio ha la forma di quel che resta della base."""
    ring = base.widen(zone, COLLAR) & ~zone
    rest = (ring[owner] | inside) & ~core
    rest = model.tidy(rest | core, model.area, NOISE * size**2, NOISE * size**2) & ~core
    rest = model.tidy(rest, model.area, NOISE * size**2, 0)
    return bool(rest.any()) and model.shape(rest) == base.shape(ring)


# --- sostituzione ------------------------------------------------------------------------


def replace(grid: Grid, base: QuadMesh, healer: Healer, patches: list[tuple]) -> tuple[Grid, QuadMesh, np.ndarray]:
    """Mette i ritagli, già diradati, al posto delle zone.

    Restituisce anche il ritaglio da cui viene ogni faccia, -1 se c'era già.
    """
    corners = len(grid.vertices)
    gone = np.zeros(len(grid.faces), dtype=bool)
    rings, vertices, count, parts, origin = grid.rings(), [base.vertices[:corners]], corners, [], []
    for index, (zone, faces, pairs) in enumerate(patches):
        gone |= zone
        used = np.unique(faces)
        new = np.full(len(healer.model.vertices), -1)
        new[used] = count + np.arange(len(used))
        vertices.append(healer.model.vertices[used])
        count += len(used)
        points = np.concatenate(vertices)
        added = merge_squares(points, new[faces])
        for loop, facing in pairs:
            facing = new[facing]
            facing = facing[facing >= 0]
            added += merge_squares(points, np.concatenate([loop, facing])[sew(points[loop], points[facing])])
        parts += added
        origin += [index] * len(added)
    kept = np.flatnonzero(~gone)
    faces = [rings[face] for face in kept] + parts
    # Gli angoli delle facce tolte non servono più. used dà il numero di prima di quelli rimasti.
    used = np.unique(np.concatenate(faces))
    new = np.full(count, -1)
    new[used] = np.arange(len(used))
    new_grid = Grid(np.concatenate(vertices)[used], [new[face].tolist() for face in faces])
    new_base, _, halves = new_grid.to_quads()
    # Dove le facce restano, restano anche i loro centri e le metà dei lati.
    new_base.vertices[len(used) : len(used) + len(kept)] = base.vertices[corners + kept]
    before = grid.to_quads()[2]
    for (a, b), half in halves.items():
        if (old := before.get((used[a], used[b]))) is not None:
            new_base.vertices[half] = base.vertices[old]
    return new_grid, new_base, np.concatenate([np.full(len(kept), -1), np.array(origin, dtype=np.int64)])


def fit_patches(grid: Grid, base: QuadMesh, healer: Healer, patches: list[tuple], target: Target, limit: int) -> tuple[Grid, QuadMesh, int]:
    """Mette i ritagli e scioglie gli incroci. Rinuncia a quelli che ne lasciano e a quelli che non stanno in limit quad.

    Restituisce anche quanti ne ha messi.
    """
    allowed, sides = len(crossed_quads(base)), np.array([len(ring) for ring in grid.rings()])
    patches = [
        (zone, thin_out(healer.model.vertices, healer.model.faces[triangles], float(healer.size[zone].mean())), pairs)
        for zone, triangles, pairs in patches
    ]
    while patches:
        new_grid, new_base, origin = replace(grid, base, healer, patches)
        owner = origin[new_grid.to_quads()[1]]
        if (excess := len(new_base.quads) - limit) > 0:
            growth = np.bincount(owner[owner >= 0], minlength=len(patches)) - [sides[zone].sum() for zone, *_ in patches]
            order = np.argsort(-growth)
            dropped = order[: np.searchsorted(np.cumsum(growth[order]), excess) + 1]
        else:
            new_base = untie(new_base, target, Links(new_base))
            crossed = crossed_quads(new_base)
            if len(crossed) <= allowed:
                return new_grid, new_base, len(patches)
            dropped = np.unique(owner[crossed])
            if dropped.max() < 0:
                break
        patches = [patch for index, patch in enumerate(patches) if index not in dropped]
    return grid, base, 0


def heal(grid: Grid, base: QuadMesh, vertices: np.ndarray, faces: np.ndarray, target: Target, limit: int) -> tuple[QuadMesh, dict]:
    """Base con i pezzi e i fori del modello, finché si può. vertices e faces: il modello da cui viene il reticolo.

    limit: numero di quad da non superare.
    """
    placed = left = 0
    for turn in range(PASSES):
        healer = Healer(vertices, faces, grid, base)
        like_model = healer.base.shape() == healer.model.shape()
        # Se il conto torna non basta: un foro perso e uno inventato si compensano. Perciò il primo giro si fa sempre,
        # e gli altri finché resta più di una zona.
        if turn and like_model and left <= 1:
            left = 0
            break
        patches, wrong = healer.find_patches()
        grid, base, count = fit_patches(grid, base, healer, patches, target, limit)
        placed, left = placed + count, wrong + len(patches) - count
        if not count:
            # Un errore solo cambierebbe il conto: se torna, la zona rimasta era un falso allarme.
            left = 0 if like_model and left == 1 else left
            break
    return base, {"patches": placed, "wrong_zones": left}
