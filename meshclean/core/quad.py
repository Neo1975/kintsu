"""Base a quad per la scultura.

Instant Meshes dà un reticolo regolare, ma con qualche triangolo o pentagono e con strappi dove la
superficie è più fitta dei quad. Lo si chiede quattro volte più rado, si ricuciono gli strappi, poi
ogni faccia si divide in quad attorno al suo centro e i punti tornano sulla superficie.
Poi si confrontano le normali con quelle del modello: dove si scostano il reticolo si infittisce.
"""

import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import trimesh

from .density import Inflated
from .deviation import build_tree
from .diagnose import as_arrays, topology
from .errors import MeshcleanError
from .export import write_obj
from .fill import boundary_loops, unit
from .fit import Target, follow, lay, sharpen
from .lattice import Grid
from .quadmesh import QuadMesh, crossed_quads
from .repair import cap, split_pinches
from .topology import build_edges, compact, cross_products, label_graph

# Quad di partenza dove il modello è spesso, e numero che la base non supera mai se non si sceglie altro. Da tarare,
# come i numeri che seguono.
START_QUADS = 25_000
MAX_QUADS = 200_000
# Quad che devono stare nello spessore di una parete. Il reticolo può saldare o strappare le parti sottili un po'
# a caso: si prova in quest'ordine e si tiene quello con i fori e i pezzi del modello.
WALL_QUADS = (4, 3, 5)
# Una faccia del reticolo si divide se su più di questa quota di superficie le normali del modello si scostano
# oltre questo angolo in gradi. Al massimo tante volte quante DIVISIONS.
MAX_ANGLE = 25
MAX_BENT_SHARE = 0.06
MIN_BENT_POINTS = 3
DIVISIONS = 2
# Giri in cui le facce annodate, che nessuno spostamento scioglie, si tolgono e si ricuciono.
CUT_ROUNDS = 3
# Con i quad tutti uguali si prova dalla base più leggera. Va bene la prima che lascia il 99% del modello entro
# questa frazione del lato maggiore.
EVEN_STEPS = (10_000, 25_000, 50_000)
MAX_DEVIATION = 0.008
# Angolo in gradi oltre il quale uno spigolo è vivo: i lati dei quad lo seguono.
CREASE_ANGLE = 20
# Un buco con al massimo questi lati diventa una faccia sola.
MAX_FACE_SIDES = 6
# Due triangoli di un tappo diventano un quad se nessun angolo si allontana troppo da quello retto (coseno).
SQUARE_COSINE = 0.8
# Un pezzo con pochi quad e più sottile di questa frazione di lato è una faccia rimasta staccata.
# Uno lungo invece è una parte vera del modello, per esempio un ramo, anche se nel reticolo è quasi piatto.
SCRAP_THICKNESS = 0.1
SCRAP_QUADS = 24
# Certe simmetrie fanno perdere a Instant Meshes un pezzo intero, per una divisione per zero. Spostando appena
# i vertici non succede quasi mai; se succede, si riprova con altri spostamenti.
SHAKE = 1e-3  # in lati dei quad
MAX_TRIES = 4
# Un pezzo è perso se il reticolo ne copre meno di questa frazione. Quelli con pochi quad non contano.
MIN_COVERED = 0.5
MIN_PIECE_QUADS = 50
TIMEOUT_S = 900
# Eseguito a parte: un errore grave di Instant Meshes non ferma meshclean, e i suoi messaggi restano fuori.
# I nomi sono relativi alla cartella temporanea, perché su Windows non sa aprire i percorsi con gli accenti.
SCRIPT = """
import os, sys, pyinstantmeshes
try:
    # extrinsic: i lati seguono spigoli e curve del modello. La lisciatura si fa dopo, senza perdere le parti sottili.
    pyinstantmeshes.remesh_file(
        "in.obj", "out.obj", target_face_count=int(sys.argv[1]), crease_angle=float(sys.argv[2]),
        extrinsic=True, smooth_iterations=0, deterministic=True,
    )
except RuntimeError:
    # Scritto il file, il pacchetto lo rilegge e si ferma se trova facce di due vertici: il file però è completo.
    if not os.path.exists("out.obj"):
        raise
"""


class QuadError(MeshcleanError):
    """La base a quad non si può fare. Gli altri file restano validi."""


def is_available() -> bool:
    return importlib.util.find_spec("pyinstantmeshes") is not None


def instant_meshes(vertices: np.ndarray, triangles: np.ndarray, faces: int) -> tuple[np.ndarray, list[list[int]]]:
    """Reticolo grezzo di circa faces facce: vertici ed elenco delle facce, quasi tutte di 4 lati."""
    with tempfile.TemporaryDirectory() as folder:
        write_obj(vertices, triangles, Path(folder) / "in.obj")
        command = [sys.executable, "-c", SCRIPT, str(faces), str(CREASE_ANGLE)]
        try:
            done = subprocess.run(command, cwd=folder, capture_output=True, text=True, errors="replace", timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired:
            raise QuadError(f"Instant Meshes non ha finito in {TIMEOUT_S // 60} minuti") from None
        result = Path(folder) / "out.obj"
        if done.returncode or not result.exists():
            lines = done.stderr.strip().splitlines()
            raise QuadError(f"Instant Meshes si è fermato: {lines[-1] if lines else f'codice {done.returncode}'}")
        vertices, polygons = [], []
        for line in result.read_text(encoding="ascii", errors="replace").splitlines():
            kind, *fields = line.split() or [""]
            if kind == "v":
                vertices.append([float(field) for field in fields[:3]])
            elif kind == "f":
                polygons.append([int(field.split("/")[0]) - 1 for field in fields])
    # L'OBJ ha Y verso l'alto: si torna agli assi di prima.
    vertices = np.array(vertices, dtype=np.float64).reshape(-1, 3)[:, [0, 2, 1]] * [1, -1, 1]
    if polygons and max(map(max, polygons)) >= len(vertices):
        raise QuadError("il file di Instant Meshes è incompleto")
    valid = np.isfinite(vertices).all(axis=1)
    return vertices, [polygon for polygon in polygons if valid[polygon].all()]


def make_grid(mesh: trimesh.Trimesh, faces: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Reticolo che copre tutti i pezzi del modello, come ventagli. Restituisce anche i tentativi fatti."""
    vertices, triangles = as_arrays(mesh)
    count, label = label_graph(np.concatenate([triangles[:, :2], triangles[:, 1:]]), len(vertices))
    piece, tree = label[triangles[:, 0]], build_tree(vertices, triangles)
    wanted = np.bincount(piece, weights=mesh.area_faces, minlength=count)
    side, random, best = np.sqrt(mesh.area / faces), np.random.default_rng(0), None
    big = wanted > MIN_PIECE_QUADS * side**2
    for tries in range(1, MAX_TRIES + 1):
        shaken = vertices + random.normal(scale=SHAKE * side, size=vertices.shape)
        points, fans = to_fans(*instant_meshes(shaken, triangles, faces))
        if len(fans) == 0:
            continue
        nearest = np.asarray(tree.squared_distance(vertices, triangles, points[fans[:, 2]])[1]).ravel()
        area = np.linalg.norm(cross_products(points, fans), axis=1) / 2
        covered = np.bincount(piece[nearest], weights=area, minlength=count) / wanted
        score = (covered[big] > MIN_COVERED).sum()
        if best is None or score > best[0]:
            best = score, points, fans
        if score == big.sum():
            break
    if best is None:
        raise QuadError("Instant Meshes non ha prodotto facce valide")
    return best[1], best[2], tries


# --- riparazione del reticolo ------------------------------------------------------------
# Ogni faccia è un ventaglio di triangoli (a, b, centro): il suo centro la identifica, e i controlli
# scritti per i triangoli valgono anche per lei.


def to_fans(vertices: np.ndarray, polygons: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    """Aggiunge il centro di ogni faccia. Salta quelle ripiegate o con meno di 3 lati."""
    polygons = [polygon for polygon in polygons if len(polygon) > 2 and len(set(polygon)) == len(polygon)]
    if not polygons:
        return vertices, np.zeros((0, 3), dtype=np.int64)
    centers = np.array([vertices[polygon].mean(axis=0) for polygon in polygons])
    fans = [(a, b, center) for center, polygon in enumerate(polygons, len(vertices)) for a, b in zip(polygon, polygon[1:] + polygon[:1])]
    return np.vstack([vertices, centers]), np.array(fans, dtype=np.int64)


def drop_tangles(fans: np.ndarray, n_vertices: int) -> np.ndarray:
    """Toglie le facce su spigoli con più di due facce, o con due facce di verso opposto."""
    edges = build_edges(fans, n_vertices)
    bad = edges.counts > 2
    pairs = np.flatnonzero(edges.counts == 2)
    first, second = (edges.order[edges.starts[pairs] + slot] for slot in range(2))
    bad[pairs] = edges.forward[first] == edges.forward[second]
    owners = fans[edges.order[np.repeat(bad, edges.counts)] % len(fans), 2]
    return fans[~np.isin(fans[:, 2], owners)]


def merge_squares(points: np.ndarray, triangles: np.ndarray) -> list[list[int]]:
    """Unisce a coppie i triangoli di un tappo, partendo dalle coppie più simili a un rettangolo."""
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


def close_tears(vertices: np.ndarray, fans: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Chiude ogni strappo con facce nuove. Restituisce anche il numero di strappi."""
    loops, _ = boundary_loops(fans, len(vertices))
    drawn = set(map(tuple, np.sort(fans[:, :2], axis=1).tolist()))
    patches = []
    for loop, beside in loops:
        polygons = [list(range(len(loop)))]
        if len(loop) > MAX_FACE_SIDES:
            forbidden = np.array([[(min(a, b), max(a, b)) in drawn for b in loop.tolist()] for a in loop.tolist()])
            triangles = cap(vertices[loop], forbidden, unit(cross_products(vertices, fans[beside])))
            if triangles is not None:  # altrimenti resta una faccia sola, con molti lati
                polygons = merge_squares(vertices[loop], triangles)
        for polygon in polygons:
            corners = loop[polygon].tolist()
            patches.append(corners)
            drawn.update((min(a, b), max(a, b)) for a, b in zip(corners, corners[1:] + corners[:1]))
    vertices, added = to_fans(vertices, patches)
    return vertices, np.concatenate([fans, added]), len(loops)


def drop_scraps(vertices: np.ndarray, fans: np.ndarray, side_mm: float) -> tuple[np.ndarray, np.ndarray]:
    """Toglie i pezzi senza spessore: singole facce rimaste staccate e richiuse su se stesse."""
    count, label = label_graph(np.concatenate([fans[:, :2], fans[:, 1:]]), len(vertices))
    owner, cross = label[fans[:, 0]], cross_products(vertices, fans)
    area = np.bincount(owner, weights=np.linalg.norm(cross, axis=1), minlength=count) / 2
    volume = np.bincount(owner, weights=(vertices[fans[:, 0]] * cross).sum(axis=1), minlength=count) / 6
    # Alla fine ogni triangolo di un ventaglio diventa un quad.
    keep = (np.bincount(owner, minlength=count) > SCRAP_QUADS) | (2 * np.abs(volume) > SCRAP_THICKNESS * side_mm * area)
    return compact(vertices, fans[keep[owner]])


def mend(vertices: np.ndarray, fans: np.ndarray, side_mm: float) -> tuple[Grid, int]:
    """Reticolo chiuso e senza difetti. Restituisce anche il numero di strappi ricuciti."""
    fans = drop_tangles(fans, len(vertices)) if len(fans) else fans
    if not len(fans):
        raise QuadError("il reticolo è tutto da rifare")
    vertices, fans, _ = split_pinches(vertices, fans)
    vertices, fans, tears = close_tears(vertices, fans)
    vertices, fans, _ = split_pinches(vertices, fans)
    vertices, fans = drop_scraps(vertices, fans, side_mm)
    if not len(fans):
        raise QuadError("la base non ha volume")
    return Grid.from_fans(vertices, fans), tears


# --- dal reticolo alla base ----------------------------------------------------------------


def lay_grid(vertices: np.ndarray, fans: np.ndarray, target: Target, side_mm: float) -> tuple[Grid, QuadMesh, int]:
    """Ripara il reticolo e lo adagia sul modello. Restituisce anche il numero di strappi ricuciti."""
    grid, tears = mend(vertices, fans, side_mm)
    for turn in range(CUT_ROUNDS + 1):
        base, owner, _ = grid.to_quads()
        base = lay(base, target)
        crossed = crossed_quads(base)
        if not len(crossed) or turn == CUT_ROUNDS:
            return grid, base, tears
        knotted = set(owner[crossed].tolist())
        faces = [face for index, face in enumerate(grid.faces) if index not in knotted]
        grid, more = mend(*to_fans(base.vertices[: len(grid.vertices)], faces), side_mm)
        tears += more


def wall_grid(mesh: trimesh.Trimesh, target: Target, quads: int, limit: int, wall_quads: int) -> tuple[Grid, QuadMesh, dict]:
    """Reticolo di circa quads quad dove il modello è spesso, e più fitto dove è sottile. In tutto circa limit al massimo."""
    side = float(np.sqrt(mesh.area / quads))
    inflated = Inflated(mesh, side, wall_quads)
    if quads * inflated.growth > limit:
        # Con quad più grandi le zone sottili aumentano: la crescita vera è un po' maggiore di quella stimata.
        side = float(np.sqrt(mesh.area * inflated.growth / limit))
        inflated = Inflated(mesh, side, wall_quads)
    vertices, fans, tries = make_grid(inflated.mesh, max(1, min(limit, round(inflated.growth * mesh.area / side**2)) // 4))
    grid, base, tears = lay_grid(inflated.restore(vertices, fans), fans, target, side)
    return grid, base, {"tries": tries, "tears_closed": tears, "wall_quads": wall_quads}


def make_start(mesh: trimesh.Trimesh, target: Target, quads: int, limit: int, show) -> tuple[Grid, QuadMesh, dict]:
    """Prova più reticoli e tiene quello con i fori e i pezzi più vicini a quelli del modello, già adagiato."""
    vertices, faces = as_arrays(mesh)
    count, label = label_graph(np.concatenate([faces[:, :2], faces[:, 1:]]), len(vertices))
    area = np.bincount(label[faces[:, 0]], weights=mesh.area_faces, minlength=count)
    pieces, holes = int((area > SCRAP_QUADS * mesh.area / quads).sum()), topology(mesh)["through_holes"]
    best = None
    for wall_quads in WALL_QUADS:
        grid, base, info = wall_grid(mesh, target, quads, limit, wall_quads)
        found = topology(base.triangles())
        wrong = abs(found["components"] - max(1, pieces))
        if None not in (holes, found["through_holes"]):  # si contano solo su una superficie chiusa
            wrong += abs(found["through_holes"] - holes)
        show({"quads": len(base.quads), "components": found["components"], "through_holes": found["through_holes"]})
        score = wrong, len(crossed_quads(base))
        if best is None or score < best[0]:
            best = score, grid, base, info
        if not wrong:
            break
    return best[1:]


def divide(grid: Grid, base: QuadMesh, bent: np.ndarray, limit: int) -> tuple[Grid, QuadMesh, bool]:
    """Divide le facce con bent maggiore di zero, tranne quelle che così si incrocerebbero con una parete vicina.

    Restituisce anche se il limite ha lasciato intere delle altre facce. Se non divide nulla, il reticolo è lo stesso.
    """
    _, _, halves = grid.to_quads()
    hanging = np.array([len(ring) > len(face) for ring, face in zip(grid.rings(), grid.faces)])
    whole = np.zeros(len(grid.faces), dtype=bool)
    while True:
        chosen = grid.choose(bent, limit, whole)
        limited = bool((bent[~chosen & ~whole] > 0).any())
        if not chosen.any():
            return grid, base, limited
        finer, divided, parent = grid.divide(chosen, base, halves)
        divided, changed = divided.rounded(), chosen & hanging
        crossed = crossed_quads(divided, np.flatnonzero(changed[parent])) if changed.any() else []
        knotted = np.zeros(len(whole), dtype=bool)
        knotted[parent[crossed]] = True
        if not (knotted & changed).any():
            return finer, divided, limited
        whole = grid.keep_whole(whole | (knotted & changed))


def refine(grid: Grid, base: QuadMesh, target: Target, limit: int, show) -> tuple[QuadMesh, bool]:
    """Adatta la base al modello e la infittisce dove le normali si scostano, senza superare limit quad.

    Restituisce anche se il limite ha lasciato intere delle facce da dividere.
    """
    limited = False
    for step in range(DIVISIONS + 1):
        base = sharpen(follow(base, target), target)
        quad, angle, _ = target.compare(base)
        show({"quads": len(base.quads), "bent_ratio": float((angle > MAX_ANGLE).mean())})
        if step == DIVISIONS:
            break
        _, owner, _ = grid.to_quads()
        face, size = owner[quad], len(grid.faces)
        points, bent = np.bincount(face, minlength=size), np.bincount(face[angle > MAX_ANGLE], minlength=size)
        bent[bent < np.maximum(MIN_BENT_POINTS, MAX_BENT_SHARE * points)] = 0
        before = grid
        grid, base, short = divide(grid, base, bent, limit)
        limited |= short
        if grid is before:
            break
    return base, limited


def quad_remesh(mesh: trimesh.Trimesh, target: Target, quads: int | None = None, even: bool = False, show=lambda stage: None) -> tuple[QuadMesh, dict]:
    """Base chiusa. mesh è la copia leggera, target il modello a piena risoluzione.

    even: quad tutti della stessa grandezza, circa quads. Altrimenti al massimo quads, più fitti dove c'è dettaglio.
    """
    if not is_available():
        raise QuadError("manca il pacchetto pyinstantmeshes")
    if even:
        vertices, fans, tries = make_grid(mesh, max(1, quads // 4))
        _, base, tears = lay_grid(vertices, fans, target, float(np.sqrt(mesh.area / quads)))
        base, info = sharpen(follow(base, target), target), {"tries": tries, "tears_closed": tears}
    else:
        limit = quads or MAX_QUADS
        grid, base, info = make_start(mesh, target, min(START_QUADS, limit // 2), limit // 2, show)
        base, info["limited"] = refine(grid, base, target, limit, show)
    return base, {**info, **check(base, target)}


def check(base: QuadMesh, target: Target) -> dict:
    """Controlli su una superficie a quad, da passare già arrotondata: così valgono anche per il file scritto.

    lost_ratio è la parte di modello che la base non raggiunge, bent_ratio quella con le normali fuori posto.
    """
    surface = base.triangles()
    info, side = topology(surface), float(np.sqrt(surface.area / len(base.quads)))
    lengths = np.linalg.norm(base.vertices[base.quads] - base.vertices[np.roll(base.quads, -1, axis=1)], axis=2).mean(axis=1)
    _, angle, distance = target.compare(base)
    return {
        "quads": len(base.quads), "vertices": len(base.vertices), "side_mm": side,
        "side_range_mm": np.percentile(lengths, [5, 95]).tolist(),
        **{key: info[key] for key in ("closed", "boundary_edges", "non_manifold_edges", "pinched_vertices", "components", "through_holes", "volume_mm3")},
        "self_intersecting_faces": len(crossed_quads(base)),
        "regular_vertices_ratio": float((np.bincount(base.quads.ravel()) == 4).mean()),
        "bent_ratio": float((angle > MAX_ANGLE).mean()), "lost_ratio": float((distance > side).mean()),
        "p99_mm": float(np.percentile(distance, 99)), "mean_mm": float(distance.mean()), "max_mm": float(distance.max()),
        "max_at_mm": target.points[distance.argmax()].tolist(),
    }


def make_base(mesh: trimesh.Trimesh, target: Target, quads: int | None = None, even: bool = False, show=lambda stage: None) -> tuple[QuadMesh, dict]:
    """Base con al massimo il numero di quad richiesto, o con quelli che servono a seguire la forma."""
    if not even or quads:
        return quad_remesh(mesh, target, quads, even, show)
    limit = MAX_DEVIATION * float(np.ptp(target.vertices, axis=0).max())
    for count in EVEN_STEPS:
        base, info = quad_remesh(mesh, target, count, even)
        show(info)
        if info["p99_mm"] <= limit:
            break
    return base, info
