"""Base a quad per la scultura.

Instant Meshes dà un reticolo regolare, ma con qualche triangolo o pentagono e con strappi dove la
superficie è più fitta dei quad. Lo si chiede quattro volte più rado, si ricuciono gli strappi, poi
ogni faccia si divide in quad attorno al suo centro e i punti tornano sulla superficie.
I quad sono più fitti dove c'è dettaglio: vedi density.py.
"""

import importlib.util
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh

from .density import Inflated, sums
from .deviation import Reference, build_tree, distances
from .diagnose import as_arrays, self_intersections, topology
from .errors import MeshcleanError
from .export import write_obj
from .fill import boundary_loops, unit
from .repair import cap, split_pinches
from .topology import build_edges, compact, cross_products, label_graph

# Facce della base: si prova dalla più leggera, tra le 10 e le 50 mila delle specifiche. Va bene la prima che
# lascia il 99% del modello entro questa frazione del lato maggiore. Da tarare.
QUAD_STEPS = (10_000, 25_000, 50_000)
MAX_DEVIATION = 0.008
# Angolo in gradi oltre il quale uno spigolo è vivo: i lati dei quad lo seguono.
CREASE_ANGLE = 20
# Un buco con al massimo questi lati diventa una faccia sola.
MAX_FACE_SIDES = 6
# Due triangoli di un tappo diventano un quad se nessun angolo si allontana troppo da quello retto (coseno).
SQUARE_COSINE = 0.8
# Passi in cui i vertici si distribuiscono meglio e tornano sulla superficie, e frazione di ogni passo.
RELAX_STEPS = 8
RELAX_FACTOR = 0.5
# Giri per sciogliere gli incroci rimasti, e passi in ogni giro. I primi muovono solo le facce incrociate,
# poi anche quelle attorno. Un vertice torna sulla superficie solo se guarda dalla sua parte (coseno).
UNTIE_ROUNDS = 12
UNTIE_STEPS = 4
UNTIE_COSINE = 0.3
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


@dataclass
class QuadMesh:
    vertices: np.ndarray
    quads: np.ndarray

    def triangles(self) -> trimesh.Trimesh:
        """La stessa superficie a triangoli: i triangoli i e i + Q sono il quad i."""
        return trimesh.Trimesh(self.vertices, split(self.quads), process=False)


def split(quads: np.ndarray) -> np.ndarray:
    return np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])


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


def to_quads(vertices: np.ndarray, fans: np.ndarray) -> QuadMesh:
    """Divide ogni faccia in tanti quad quanti sono i suoi angoli: angolo, metà lato, centro, metà lato."""
    edges = build_edges(fans, len(vertices))
    edge = np.empty(3 * len(fans), dtype=np.int64)
    edge[edges.order] = np.repeat(np.arange(len(edges.counts)), edges.counts)
    outer, middle = np.unique(edge[: len(fans)], return_inverse=True)
    middle += len(vertices)
    # Il triangolo precedente dello stesso ventaglio finisce dove questo comincia.
    start, end = (fans[:, 2] * len(vertices) + fans[:, corner] for corner in range(2))
    order = np.argsort(end)
    before = order[np.searchsorted(end[order], start)]
    quads = np.column_stack([fans[:, 0], middle, fans[:, 2], middle[before]])
    return QuadMesh(*compact(np.vstack([vertices, vertices[edges.ends[outer]].mean(axis=1)]), quads))


def drop_scraps(base: QuadMesh, side_mm: float) -> QuadMesh:
    """Toglie i pezzi senza spessore: singole facce rimaste staccate e richiuse su se stesse."""
    count, label = label_graph(np.concatenate([base.quads[:, :2], base.quads[:, 1:3], base.quads[:, 2:]]), len(base.vertices))
    triangles = split(base.quads)
    owner, cross = label[triangles[:, 0]], cross_products(base.vertices, triangles)
    area = np.bincount(owner, weights=np.linalg.norm(cross, axis=1), minlength=count) / 2
    volume = np.bincount(owner, weights=(base.vertices[triangles[:, 0]] * cross).sum(axis=1), minlength=count) / 6
    keep = (np.bincount(owner, minlength=count) > 2 * SCRAP_QUADS) | (2 * np.abs(volume) > SCRAP_THICKNESS * side_mm * area)
    return QuadMesh(*compact(base.vertices, base.quads[keep[label[base.quads[:, 0]]]]))


# --- ritorno sulla superficie --------------------------------------------------------------


def vertex_normals(base: QuadMesh) -> np.ndarray:
    a, b, c, d = (base.vertices[base.quads[:, corner]] for corner in range(4))
    cross, corners = np.cross(c - a, d - b), base.quads.ravel()
    return unit(np.column_stack([np.bincount(corners, weights=np.repeat(cross[:, axis], 4), minlength=len(base.vertices)) for axis in range(3)]))


def average_of_neighbours(base: QuadMesh):
    """Funzione che dà, per ogni vertice, la media di quelli a cui è unito."""
    pairs = np.concatenate([base.quads[:, [corner, (corner + 1) % 4]] for corner in range(4)])
    near, far = np.concatenate([pairs, pairs[:, ::-1]]).T
    count = np.bincount(near, minlength=len(base.vertices))[:, None]
    return lambda values: sums(near, values[far], len(count)) / count


def land(reference: Reference, facing: np.ndarray, points: np.ndarray, normals: np.ndarray, cosine: float) -> tuple[np.ndarray, np.ndarray]:
    """Punti più vicini sulla superficie, e quali guardano dalla stessa parte dei vertici."""
    _, face, places = (np.asarray(found) for found in reference.tree.squared_distance(reference.vertices, reference.faces, points))
    return places, (facing[face.ravel()] * normals).sum(axis=1) > cosine


def settle(base: QuadMesh, reference: Reference) -> QuadMesh:
    """Distribuisce i vertici lungo la superficie di riferimento, tenendoli sopra di essa, e scioglie gli incroci.

    Dove il punto più vicino è sull'altra faccia di una parete, il vertice segue i suoi vicini.
    """
    facing = unit(cross_products(reference.vertices, reference.faces))
    average = average_of_neighbours(base)
    good = np.ones(len(base.vertices), dtype=bool)
    for _ in range(RELAX_STEPS):
        normals = vertex_normals(base) * good[:, None]
        shift = average(base.vertices) - base.vertices
        shift -= (shift * normals).sum(axis=1)[:, None] * normals
        moved = QuadMesh(base.vertices + RELAX_FACTOR * shift, base.quads)
        points, good = land(reference, facing, moved.vertices, vertex_normals(moved), 0)
        moved.vertices[good] = points[good]
        base = moved
    return untie(base, reference, facing, average)


def crossed_quads(base: QuadMesh) -> np.ndarray:
    vertices, faces = as_arrays(base.triangles())
    found = self_intersections(vertices, faces, build_edges(faces, len(vertices)), build_tree(vertices, faces))
    return found["crossed_faces"] % len(base.quads)


def untie(base: QuadMesh, reference: Reference, facing: np.ndarray, average) -> QuadMesh:
    """Avvicina ai vicini i vertici delle facce incrociate, poi li riporta a metà strada verso la superficie."""
    vertices, best = base.vertices.copy(), None
    for turn in range(UNTIE_ROUNDS):
        crossed = crossed_quads(QuadMesh(vertices, base.quads))
        if best is None or len(crossed) < best[0]:
            best = len(crossed), vertices.copy()
        if not len(crossed):
            break
        moving = np.zeros(len(vertices), dtype=bool)
        moving[base.quads[crossed]] = True
        for _ in range(min(turn // 3, 2)):
            moving |= average(moving.astype(float)[:, None])[:, 0] > 0
        for _ in range(UNTIE_STEPS):
            vertices[moving] = average(vertices)[moving]
        places, good = land(reference, facing, vertices[moving], vertex_normals(QuadMesh(vertices, base.quads))[moving], UNTIE_COSINE)
        vertices[np.flatnonzero(moving)[good]] = (vertices[moving][good] + places[good]) / 2
    return QuadMesh(best[1], base.quads)


def quad_remesh(mesh: trimesh.Trimesh, reference: Reference, quads: int, even: bool = False, guide: QuadMesh | None = None) -> tuple[QuadMesh, dict]:
    """Base di circa quads facce, chiusa. mesh è la copia leggera, reference il modello a piena risoluzione.

    even: quad tutti della stessa grandezza. Altrimenti sono più fitti dove c'è dettaglio e dove guide,
    una base precedente, si scostava dal modello.
    """
    if not is_available():
        raise QuadError("manca il pacchetto pyinstantmeshes")
    side = float(np.sqrt(mesh.area / quads))
    if even:
        vertices, fans, tries = make_grid(mesh, max(1, quads // 4))
    else:
        inflated = Inflated(mesh, side, guide and guide.triangles())
        vertices, fans, tries = make_grid(inflated.mesh, max(1, quads // 4))
        vertices = inflated.restore(vertices, fans)
    fans = drop_tangles(fans, len(vertices))
    vertices, fans, _ = split_pinches(vertices, fans)
    vertices, fans, tears = close_tears(vertices, fans)
    vertices, fans, _ = split_pinches(vertices, fans)
    base = drop_scraps(to_quads(vertices, fans), side)
    if not len(base.quads):
        raise QuadError("la base non ha volume")
    base = settle(base, reference)
    # Precisione dell'OBJ: così i controlli valgono anche per il file scritto.
    base.vertices = base.vertices.astype(np.float32).astype(np.float64)
    return base, {"tries": tries, "tears_closed": tears, **check(base, reference, side)}


def check(base: QuadMesh, reference: Reference, side_mm: float) -> dict:
    """Controlli sulla base. lost_ratio è la parte di modello che la base non raggiunge."""
    surface = base.triangles()
    vertices, faces = as_arrays(surface)
    info = topology(surface)
    lengths = np.linalg.norm(base.vertices[base.quads] - base.vertices[np.roll(base.quads, -1, axis=1)], axis=2).mean(axis=1)
    there = distances(reference.points, vertices, faces, build_tree(vertices, faces))
    return {
        "quads": len(base.quads), "vertices": len(base.vertices), "side_mm": side_mm,
        "side_range_mm": np.percentile(lengths, [5, 95]).tolist(),
        **{key: info[key] for key in ("closed", "boundary_edges", "non_manifold_edges", "pinched_vertices", "components", "through_holes", "volume_mm3")},
        "self_intersecting_faces": len(np.unique(crossed_quads(base))),
        "regular_vertices_ratio": float((np.bincount(base.quads.ravel()) == 4).mean()),
        "lost_ratio": float((there > side_mm).mean()),
        "p99_mm": float(np.percentile(there, 99)), "mean_mm": float(there.mean()), "max_mm": float(there.max()),
        "max_at_mm": reference.points[there.argmax()].tolist(),
    }


def make_base(
    mesh: trimesh.Trimesh, reference: Reference, quads: int | None = None, show=lambda trial: None, even: bool = False
) -> tuple[QuadMesh, dict]:
    """Base con il numero di facce richiesto, o con quello che serve a seguire la forma."""
    limit = MAX_DEVIATION * float(np.ptp(reference.vertices, axis=0).max())
    # Con un numero solo, la prima base serve a sapere dove infittire la seconda.
    counts, base = [quads] * (1 if even else 2) if quads else QUAD_STEPS, None
    for count in counts:
        base, info = quad_remesh(mesh, reference, count, even, base)
        show(info)
        if not quads and info["p99_mm"] <= limit:
            break
    return base, info
