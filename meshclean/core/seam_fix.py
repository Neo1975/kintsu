"""Corregge le zone in cui due superfici si toccano a tratti: riempie dove vanno unite e taglia dove vanno separate.

Per ogni zona si calcola su una griglia fine il solido da aggiungere e quello da togliere, poi si applicano al
modello con operazioni esatte tra solidi: fuori da lì la superficie resta identica, al più con meno vertici
dove è perfettamente piana.
"""

import os
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor

import manifold3d
import numpy as np
import trimesh
from manifold3d import ManifoldError
from scipy.ndimage import binary_closing, binary_dilation, distance_transform_edt, gaussian_filter, label, maximum_filter
from scipy.sparse import csr_matrix, diags
from scipy.spatial import cKDTree

from .diagnose import as_arrays, topology
from .seam import ISLAND, REACH, STEP, TINY_SHELL, Seams, Solid, choose, kept_nodes, shell_volumes
from .topology import compact
from .voxel import vdb

# Le misure che seguono sono in vuoti minimi. Tutti i numeri sono da tarare.
CELL = 0.2  # lato della griglia
WORK = 2.5  # fin dove si guarda attorno ai nodi da cambiare
SPREAD = 2 * STEP  # quanto si mescolano i nodi vicini
SIDE = 1.3 * STEP  # quanto riempimento e taglio sporgono dal bordo dei nodi
OVERLAP = 0.2  # quanto il riempimento entra nelle pareti
# Il solco resta visibile in superficie: il riempimento si ferma a questa profondità, o a un terzo di quanto è fondo.
GROOVE = 1.0
FLUSH_MARGIN = 2  # difetti in più del migliore con cui vale la pena di riprovare senza solco
# Le misure che seguono sono in celle: fessure larghe il doppio di così accanto a un ritocco si chiudono, e quanto si liscia.
CLOSING = 7 / 3
SOFT = 1.5
# Allontanandosi dal ritocco il solido da aggiungere affonda nella parete con questa pendenza: così i bordi si incrociano netti.
SLOPE = 0.5
SMOOTH_STEPS = 30  # passate per lisciare le superfici nuove
SAME_POINT_MM = 1e-3  # entro questa distanza un vertice è uno di quelli di prima
BAND = 3  # celle con la distanza vera attorno alla superficie
BLOCK, MARGIN = 96, 18


def to_manifold(vertices: np.ndarray, faces: np.ndarray) -> manifold3d.Manifold:
    return manifold3d.Manifold(manifold3d.Mesh(np.ascontiguousarray(vertices, dtype=np.float32), np.ascontiguousarray(faces, dtype=np.uint32)))


def to_mesh(solid: manifold3d.Manifold) -> trimesh.Trimesh:
    mesh = solid.to_mesh()
    return trimesh.Trimesh(np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts).astype(np.int64), process=False)


def between_walls(solid: Solid, points: np.ndarray, across: np.ndarray, reach: np.ndarray) -> np.ndarray:
    """Quali punti hanno una parete da tutti e due i lati: gli altri sono già fuori dalla fessura."""
    good = np.arange(len(points))
    for side in (across, -across):
        hit, distance = solid.cast(points[good], side[good])
        good = good[(hit >= 0) & (distance < reach[good])]
    return np.isin(np.arange(len(points)), good)


def in_parallel(function: Callable, items: Iterable) -> Iterator:
    """I risultati in ordine. I calcoli pesanti lasciano libero l'interprete, quindi bastano i thread."""
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        yield from pool.map(function, items)


class Edit:
    """Correzione di una zona: nodi da riempire e nodi da tagliare, per ognuna delle alternative."""

    def __init__(self, seams: Seams, index: int, kept: list[dict] = ()):
        gap_mm, zone = seams.gap_mm, seams.zones[index]
        mine, options = choose(seams, index, zone["choice"])
        free = ~kept_nodes(seams, mine, kept)
        filled, gap = seams.solid[mine], seams.gap[mine]
        self.gap_mm, self.cell, self.options = gap_mm, CELL * gap_mm, []
        # Quanta parte della correzione preferita resta ferma per non chiudere un foro da tenere.
        wanted = options[0] != filled if options else np.zeros(len(mine), dtype=bool)
        self.blocked = float((wanted & ~free).sum() / max(wanted.sum(), 1))
        tries = [(joined, False) for joined in options]
        if zone["choice"] == "auto" and not zone["held"]:
            # L'ultima alternativa allarga al vuoto minimo tutta la parte separata: toglie anche i contatti più piccoli dei nodi.
            tries.append((options[1], True))
        done = set()
        for joined, everywhere in tries:
            fill, cut = joined & ~filled, filled & ~joined
            if everywhere:
                cut |= ~joined & (gap < gap_mm)
            elif cut.any():
                # Attorno a un taglio anche i vuoti troppo stretti si allargano.
                near = np.isfinite(cKDTree(seams.points[mine[cut]]).query(seams.points[mine], distance_upper_bound=ISLAND * gap_mm)[0])
                cut |= near & ~joined & (gap < gap_mm)
            fill, cut = fill & free, cut & free
            if (fill.any() or cut.any()) and (same := (fill.tobytes(), cut.tobytes())) not in done:
                done.add(same)
                self.options.append([(seams.points[mine[part]], seams.normals[mine[part]], gap[part]) for part in (fill, cut)])
        self.points = np.concatenate([np.zeros((0, 3))] + [part[0] for option in self.options for part in option])
        self.low = self.points.min(axis=0) if len(self.points) else np.zeros(3)

    def blocks(self) -> list[tuple]:
        """Blocchi di griglia: inizio, angolo e forma con il margine, e quali celle sono vicine ai nodi da cambiare."""
        cells = np.floor((self.points - self.low) / self.cell).astype(np.int64)
        margin = int(np.ceil(WORK / CELL))

        def work_near(block: np.ndarray) -> tuple | None:
            start = block * BLOCK
            near = cells[((cells >= start - MARGIN - margin) & (cells < start + BLOCK + MARGIN + margin)).all(axis=1)]
            if not len(near):
                return None
            low = np.maximum(start - MARGIN, near.min(axis=0) - margin - 1)
            high = np.minimum(start + BLOCK + MARGIN, near.max(axis=0) + margin + 2)
            if (high <= low).any():
                return None
            shape = tuple(high - low)
            far = np.ones(np.array(shape) + 2 * margin, dtype=bool)
            far[tuple((near - low + margin).T)] = False
            work = distance_transform_edt(far)[(slice(margin, -margin),) * 3] <= WORK / CELL
            return (start, low, shape, work) if work.any() else None

        names = np.unique(np.concatenate([(cells + margin * (np.array(side) - 1)) // BLOCK for side in np.ndindex(3, 3, 3)]), axis=0)
        return [block for block in in_parallel(work_near, names) if block]

    def paint(self, option: list[tuple], solid: Solid, points: np.ndarray, field: np.ndarray) -> np.ndarray:
        """Distanza dalla superficie corretta, negativa dentro: prima si riempie, poi si taglia."""
        gap_mm, field = self.gap_mm, field.copy()
        for filling, (nodes, normals, gap) in zip((True, False), option):
            if not len(nodes):
                continue
            far, near = cKDTree(nodes).query(points, k=9, distance_upper_bound=7 / 3 * gap_mm)
            close = np.flatnonzero(np.isfinite(far[:, 0]))
            far, near = far[close], near[close]
            weight = np.where(np.isfinite(far), np.exp(-((far / (SPREAD * gap_mm)) ** 2) / 2), 0)
            near = np.where(np.isfinite(far), near, 0)
            weight[:, 0] += 1e-12
            weight /= weight.sum(axis=1)[:, None]
            across = normals[near]
            across = across * np.where((across * across[:, :1]).sum(axis=2) < 0, -1, 1)[:, :, None]
            across = (weight[:, :, None] * across).sum(axis=1)
            across /= np.linalg.norm(across, axis=1)[:, None]
            off = points[close] - (weight[:, :, None] * nodes[near]).sum(axis=1)
            depth = (off * across).sum(axis=1)
            beside = np.linalg.norm(off - depth[:, None] * across, axis=1) < SIDE * gap_mm
            depth, width, old = np.abs(depth), (weight * gap[near]).sum(axis=1), field[close]
            if filling:
                new = depth - (width / 2 + OVERLAP * gap_mm)
                inside = np.flatnonzero(beside & (new < old) & (old > 0))
                # Senza questo il riempimento uscirebbe dalla fessura e farebbe un cordolo.
                inside = inside[between_walls(solid, points[close[inside]], across[inside], 1.5 * np.maximum(width[inside], gap_mm / 3) + gap_mm / 2)]
                field[close[inside]] = new[inside]
            else:
                new = np.maximum(old, gap_mm / 2 - depth)
                field[close[beside]] = new[beside]
        return field

    def finish(self, old: np.ndarray, new: np.ndarray, work: np.ndarray, groove: bool) -> tuple[np.ndarray, np.ndarray]:
        """Solido da aggiungere e solido da togliere in un blocco, come distanze in celle."""
        size = int(np.ceil(CLOSING))
        ball = (np.mgrid[(slice(-size, size + 1),) * 3] ** 2).sum(axis=0) <= CLOSING**2 + 1e-9
        fields = []
        for sign in (1, -1):
            before, after = sign * old, sign * new
            changed = (before > 0) & (after <= 0)
            if not changed.any():
                fields.append(np.full(old.shape, BAND, dtype=np.float32))
                continue
            # Le fessurine e le schegge attaccate al ritocco seguono la sua sorte.
            more = work & (after > 0) & (distance_transform_edt(~changed) <= 2 * size)
            more[more] = binary_closing(after <= 0, ball)[more]
            after = np.where(more, -0.4, after)
            if sign > 0 and groove:
                after = self.recess(before, after)
            changed = (before > 0) & (after <= 0)
            after = gaussian_filter(np.clip(after, -BAND, BAND).astype(np.float32), SOFT)
            away = distance_transform_edt(~changed) if changed.any() else np.full(old.shape, np.inf)
            fields.append(np.clip(after + SLOPE * away, -BAND, BAND).astype(np.float32))
            new = np.where(changed, sign * after, new)
        return fields[0], fields[1]

    def recess(self, before: np.ndarray, after: np.ndarray) -> np.ndarray:
        """Toglie dal riempimento lo strato vicino al vuoto aperto, contando i passi dentro la fessura."""
        empty = before > 0
        filled = empty & (after <= 0)
        front = empty & ~filled
        steps, limit = np.zeros(before.shape, dtype=np.int16), int(round(GROOVE / CELL))
        reached = front
        for step in range(1, 3 * limit + 1):
            wider = binary_dilation(reached, mask=empty) if step % 2 else binary_dilation(reached, np.ones((3, 3, 3)), mask=empty)
            steps[wider & ~reached] = step
            reached = wider
        steps[filled & ~reached] = 3 * limit + 1
        deepest = maximum_filter(np.where(filled, steps, 0), size=2 * limit + 1)
        return np.where(filled & (steps <= np.minimum(limit, deepest // 3)), np.maximum(before, 0.4), after)

    def solids(self, blocks: list[tuple], old: list[np.ndarray], new: list[np.ndarray], groove: bool) -> list:
        """Solidi da aggiungere e da togliere. None se non c'è nulla."""
        grids = [vdb.FloatGrid(float(BAND)) for _ in range(2)]
        for grid in grids:
            grid.gridClass = vdb.GridClass.LEVEL_SET  # da qui dipende il verso delle facce

        def finished(part: tuple) -> tuple:
            (start, low, shape, work), before, after = part
            full = [np.full(shape, BAND, dtype=np.float32) for _ in range(2)]
            for box, values in zip(full, (before, after)):
                box[work] = np.clip(values / self.cell, -BAND, BAND)
            # Il margine serve solo ai calcoli: ogni cella viene dal suo blocco.
            first = np.maximum(start - low, 0)
            own = tuple(slice(int(a), int(b)) for a, b in zip(first, np.minimum(start + BLOCK - low, shape)))
            return low + first, [np.ascontiguousarray(field[own]) for field in self.finish(*full, work, groove)]

        for corner, fields in in_parallel(finished, zip(blocks, old, new)):
            for grid, field in zip(grids, fields):
                grid.copyFromArray(field, ijk=tuple(int(at) for at in corner))
        result = []
        for grid in grids:
            points, triangles, quads = grid.convertToPolygons()
            faces = np.concatenate([triangles, quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]]).astype(np.int64)[:, ::-1]
            result.append(to_manifold(points * self.cell + self.low, faces) if len(faces) else None)
        return result


def count_flaws(solid: manifold3d.Manifold, gap_mm: float) -> tuple[int, int]:
    """Fori passanti e gusci, senza contare bollicine e granelli: quelli si tolgono comunque."""
    info = topology(drop_specks(to_mesh(solid), None, gap_mm))
    return info["through_holes"], info["components"]


def signed_distance(solid: Solid, cells: list[float], works: list[np.ndarray], places: list[np.ndarray]) -> list[np.ndarray]:
    """Distanza dalla superficie delle celle di ogni blocco, negativa dentro."""
    if not places:
        return []
    ends = np.cumsum([len(points) for points in places])[:-1]
    away = np.split(solid.distance(np.concatenate(places)), ends)
    asked, groups = [], []
    for cell, work, points, distance in zip(cells, works, places, away):
        # Tra due celle vicine, entrambe a più di mezza cella dalla superficie, la superficie non passa: stanno dalla
        # stessa parte. Chiedere una volta per gruppo costa molto meno che chiederlo per ogni cella.
        far = np.zeros(work.shape, dtype=bool)
        far[work] = distance > 0.51 * cell
        name = label(far)[0][work]
        alone = name == 0
        name[alone] = name.max(initial=0) + 1 + np.arange(alone.sum())
        _, first, group = np.unique(name, return_index=True, return_inverse=True)
        asked.append(points[first])
        groups.append(group)
    inside = np.split(solid.inside(np.concatenate(asked)), np.cumsum([len(points) for points in asked])[:-1])
    return [np.where(found[group], -distance, distance) for found, group, distance in zip(inside, groups, away)]


def cut_out(points: np.ndarray, gap_mm: float, whole: manifold3d.Manifold) -> manifold3d.Manifold:
    """Il modello attorno a dei punti."""
    margin = 2 * WORK * gap_mm
    low, high = points.min(axis=0) - margin, points.max(axis=0) + margin
    return whole ^ manifold3d.Manifold.cube(high - low).translate(low)


def with_flaws(mesh: trimesh.Trimesh, seams: Seams) -> Seams | None:
    """Solo le zone che hanno attorno dei fori: "holes" dice quanti. Nelle altre non c'è nulla da correggere."""
    whole, kept = to_manifold(*as_arrays(mesh)), []
    for index, zone in enumerate(seams.zones):
        points = seams.points[seams.zone == index] if zone["held"] else Edit(seams, index).points
        holes = count_flaws(cut_out(points, seams.gap_mm, whole), seams.gap_mm)[0] if len(points) else 0
        if holes:
            kept.append((index, {**zone, "number": len(kept) + 1, "holes": holes}))
    if not kept:
        return None
    place = np.full(len(seams.zones), -1)
    place[[index for index, _ in kept]] = np.arange(len(kept))
    keep = place[seams.zone] >= 0
    parts = {name: getattr(seams, name)[keep] for name in ("cells", "points", "normals", "gap", "solid", "core")}
    return Seams(gap_mm=seams.gap_mm, zone=place[seams.zone[keep]], options=seams.options[:, keep], zones=[zone for _, zone in kept], **parts)


def fix_zone(edit: Edit, solid: Solid, around: manifold3d.Manifold, before: tuple[int, int], blocks: list[tuple], places: list[np.ndarray], old: list[np.ndarray], forced: bool) -> dict:
    """Prova le alternative su un ritaglio del modello e tiene quella che lascia meno difetti."""
    found, fields, errors = [], [], []

    def score(after: tuple[int, int]) -> int:
        # Un pezzo che si stacca vale come un foro. Unire due pezzi che erano separati invece non è un merito.
        return after[0] + max(0, after[1] - before[1])

    def attempt(rank: int, groove: bool) -> None:
        try:
            more, less = edit.solids(blocks, old, fields[rank], groove)
            fixed = around + more if more else around
            found.append((count_flaws(fixed - less if less else fixed, edit.gap_mm), rank, groove, more, less))
        except ManifoldError as exc:
            errors.append(str(exc))

    def best() -> tuple:
        # A parità di difetti si preferisce cambiare di meno, e poi lasciare visibile il solco.
        return min(found, key=lambda one: (score(one[0]), one[1], not one[2]))

    for rank, option in enumerate(edit.options):
        fields.append(list(in_parallel(lambda part: edit.paint(option, solid, *part), zip(places, old))))
        attempt(rank, True)
        if found and score(best()[0]) == 0:
            break
    else:
        # A volte è il solco a lasciare un foro: si riprova a filo con le alternative non troppo peggiori della migliore.
        failed = set(range(len(fields))) - {rank for _, rank, *_ in found}
        limit = score(best()[0]) + FLUSH_MARGIN if found else 0
        for rank in sorted(failed | {rank for after, rank, *_ in found if score(after) <= limit}):
            attempt(rank, False)
    if not found:
        return {"done": False, "error": errors[0]}
    after, rank, groove, more, less = best()
    if not forced and score(after) >= before[0]:
        return {"done": False}  # non migliora nulla: la superficie resta com'è
    return {
        "done": True, "holes_before": before[0], "holes_after": after[0], "groove": groove,
        "added_mm3": more.volume() if more else 0.0, "removed_mm3": less.volume() if less else 0.0, "solids": (more, less),
    }


def fix_seams(mesh: trimesh.Trimesh, seams: Seams, kept: list[dict] = (), show=None) -> tuple[trimesh.Trimesh, list[dict]]:
    """Corregge le zone secondo la loro scelta, senza toccare i fori da tenere. Restituisce anche com'è andata in ognuna."""
    solid = Solid(mesh)
    whole = to_manifold(solid.vertices, solid.faces)
    edits = [Edit(seams, index, kept) for index in range(len(seams.zones))]
    pieces = [cut_out(edit.points, seams.gap_mm, whole) if len(edit.points) else None for edit in edits]
    flaws = [count_flaws(piece, seams.gap_mm) if piece else (0, 0) for piece in pieces]
    # Dove non c'è nessun foro il programma da solo non cambia nulla.
    wanted = [piece is not None and (zone["choice"] != "auto" or found[0] > 0) for zone, piece, found in zip(seams.zones, pieces, flaws)]
    blocks = [edit.blocks() if want else [] for edit, want in zip(edits, wanted)]
    places = [[(low + np.argwhere(work)) * edit.cell + edit.low for _, low, _, work in found] for edit, found in zip(edits, blocks)]
    # Una volta sola per tutte le zone: preparare la domanda su dentro e fuori costa più della risposta.
    old = iter(signed_distance(
        solid, [edit.cell for edit, found in zip(edits, blocks) for _ in found], [work for found in blocks for *_, work in found], [part for found in places for part in found]
    ))
    results, solids = [], ([], [])
    for zone, edit, piece, before, found, place in zip(seams.zones, edits, pieces, flaws, blocks, places):
        values = [next(old) for _ in found]
        result = fix_zone(edit, solid, piece, before, found, place, values, zone["choice"] != "auto") if found else {"done": False}
        for group, part in zip(solids, result.pop("solids", ())):
            group += [part] if part else []
        result["blocked"] = edit.blocked
        results.append(result)
        if show:
            show(len(results), result)
    for group, operation in zip(solids, (manifold3d.OpType.Add, manifold3d.OpType.Subtract)):
        if group:
            whole = manifold3d.Manifold.batch_boolean([whole, *group], operation)
    touched = np.concatenate([np.zeros((0, 3))] + [seams.points[seams.zone == index] for index, zone in enumerate(seams.zones) if zone["choice"] != "keep"])
    result = drop_specks(fill_new_cavities(to_mesh(whole), solid.vertices), touched, seams.gap_mm)
    return smooth_new(result, solid, seams.gap_mm), results


def smooth_new(mesh: trimesh.Trimesh, solid: Solid, gap_mm: float) -> trimesh.Trimesh:
    """Liscia le superfici nuove, che portano i segni della griglia. Il bordo sulla superficie di prima resta fermo."""
    vertices, faces = as_arrays(mesh)
    free = np.flatnonzero(cKDTree(solid.vertices).query(vertices)[0] > SAME_POINT_MM)
    free = free[solid.distance(vertices[free]) > SAME_POINT_MM] if len(free) else free
    if not len(free):
        return mesh
    place = np.full(len(vertices), -1)
    place[free] = np.arange(len(free))
    start, end = np.concatenate([faces, faces[:, ::-1]]).reshape(-1), np.concatenate([np.roll(faces, -1, axis=1), np.roll(faces[:, ::-1], -1, axis=1)]).reshape(-1)
    near = place[start] >= 0
    mean = csr_matrix((np.ones(near.sum()), (place[start[near]], end[near])), shape=(len(free), len(vertices)))
    mean = diags(1 / np.asarray(mean.sum(axis=1)).ravel()) @ mean
    origin, most = vertices[free], CELL * gap_mm
    for _ in range(SMOOTH_STEPS):
        shift = (vertices[free] + mean @ vertices) / 2 - origin
        length = np.linalg.norm(shift, axis=1)
        vertices[free] = origin + shift * np.minimum(1, most / np.maximum(length, 1e-12))[:, None]
    return trimesh.Trimesh(vertices, faces, process=False)


def fill_new_cavities(mesh: trimesh.Trimesh, old_points: np.ndarray) -> trimesh.Trimesh:
    """Riempie le cavità nate chiudendo il bordo tra due superfici: da fuori non si vedono. Quelle di prima restano."""
    vertices, faces = as_arrays(mesh)
    shell, volumes = shell_volumes(vertices, faces)
    hollow = np.flatnonzero(volumes < 0)
    inside = np.flatnonzero(np.isin(shell, hollow))
    if not len(inside):
        return mesh
    moved = cKDTree(old_points).query(vertices[faces[inside]].reshape(-1, 3))[0].reshape(-1, 3).max(axis=1) > SAME_POINT_MM
    new = np.unique(shell[inside[moved]])
    return trimesh.Trimesh(*compact(vertices, faces[~np.isin(shell, new)]), process=False) if len(new) else mesh


def drop_specks(mesh: trimesh.Trimesh, points: np.ndarray | None, gap_mm: float) -> trimesh.Trimesh:
    """Toglie le bollicine chiuse nel materiale e i granelli. Se ci sono dei punti, solo i granelli vicini."""
    vertices, faces = as_arrays(mesh)
    shell, volumes = shell_volumes(vertices, faces)
    tiny = np.flatnonzero(np.abs(volumes) < TINY_SHELL * gap_mm**3)
    tiny = tiny[np.isin(tiny, shell)]
    if points is not None and len(tiny):
        bubbles = tiny[volumes[tiny] <= 0]
        small = np.flatnonzero(np.isin(shell, tiny))
        near = np.isfinite(cKDTree(points).query(vertices[faces[small, 0]], distance_upper_bound=REACH * gap_mm)[0]) if len(points) else np.zeros(len(small), dtype=bool)
        tiny = np.union1d(bubbles, shell[small[near]])
    if not len(tiny):
        return mesh
    keep = ~np.isin(shell, tiny)
    return trimesh.Trimesh(*compact(vertices, faces[keep]), process=False)
