"""Riduzione delle facce: la mesh più leggera che resta entro la tolleranza e conserva la topologia.

Dove la riduzione crea un difetto, per esempio tra due pareti quasi a contatto, la superficie
resta densa solo in quel punto e tutto il resto si riduce lo stesso.
"""

from functools import cached_property

import fast_simplification
import numpy as np
import trimesh
from scipy.spatial import cKDTree

from . import diagnose
from .deviation import Reference, build_tree
from .topology import build_edges, compact, count_fans, label_graph

# Primo tentativo: le facce del workflow manuale. La ricerca può scendere o salire.
START_FACES = 500_000
MIN_FACES = 200
# La ricerca si ferma quando due tentativi distano meno di così.
CLOSE_ENOUGH = 1.1
MAX_TRIALS = 12
# Un tentativo parte da un risultato precedente se ha almeno queste volte le facce richieste.
REUSE_RATIO = 1.5
# Da un tentativo al successivo le facce si riducono al massimo di tante volte.
MAX_STEP = 8
# Facce della versione intermedia, per le mesh molto più pesanti.
FIRST_CUT_FACES = 1_000_000
# Scostamento massimo ammesso, in tolleranze: il 99° percentile non vede un difetto isolato.
MAX_RATIO = 4
# Quante volte si allargano le zone protette prima di scartare un tentativo.
MAX_PASSES = 10
# Raggio di una zona protetta, in dimensioni del difetto. Cresce a ogni passata.
BALL_SIZE = 1.5
BALL_GROWTH = 1.3
# Quota delle facce richieste che possono stare nelle zone protette.
MAX_PROTECTED = 0.8

COUNTS = {
    "self_intersecting_faces": "facce incrociate", "non_manifold_edges": "spigoli non-manifold",
    "boundary_edges": "si apre", "pinched_vertices": "vertici strozzati",
}
EQUAL = {"components": "cambiano le componenti", "through_holes": "cambiano i fori passanti"}


def same_triangle(faces: np.ndarray) -> np.ndarray:
    """Facce ripiegate a coppie una sull'altra: stessi vertici, versi opposti."""
    low, middle, high = np.sort(faces, axis=1).T
    order = np.lexsort((high, middle, low))
    same = (np.diff(low[order]) == 0) & (np.diff(middle[order]) == 0) & (np.diff(high[order]) == 0)
    group = np.cumsum(np.r_[True, ~same]) - 1
    paired = np.zeros(len(faces), dtype=bool)
    paired[order] = np.bincount(group)[group] == 2
    return paired


def around(points: np.ndarray) -> np.ndarray:
    """Sfere attorno a gruppi di punti (N, K, 3): centro, e raggio pari alla distanza maggiore."""
    center = points.mean(axis=1)
    return np.column_stack([center, np.linalg.norm(points - center[:, None], axis=2).max(axis=1)])


def broken_groups(vertices: np.ndarray, faces: np.ndarray, merges: np.ndarray) -> np.ndarray:
    """Sfere attorno ai gruppi di vertici fusi che non erano un disco.

    Fondere un disco in un punto non cambia la topologia. Fondere un anello chiude un tunnel o
    taglia un ponte, fondere una superficie chiusa la fa sparire. Li distingue il numero di
    Eulero del gruppo: 1 per un disco. Due facce ripiegate una sull'altra vengono tolte, quindi
    valgono come una fusione dei loro tre gruppi. Lo stesso vale per uno spigolo rimasto senza facce.
    """
    merges = np.asarray(merges, dtype=np.int64)
    label = label_graph(merges, len(vertices))[1]
    corners = label[faces]
    alive = (corners[:, 0] != corners[:, 1]) & (corners[:, 1] != corners[:, 2]) & (corners[:, 2] != corners[:, 0])
    folded = same_triangle(corners[alive])
    faces_left, folded = corners[alive][~folded], faces[alive][folded]
    ends = build_edges(faces, len(vertices)).ends
    sides = np.sort(label[ends], axis=1) @ [len(vertices), 1]
    sides_left = np.unique(np.sort(np.concatenate([faces_left[:, [0, 1]], faces_left[:, [1, 2]], faces_left[:, [2, 0]]]), axis=1) @ [len(vertices), 1])
    bare = ends[(label[ends[:, 0]] != label[ends[:, 1]]) & ~np.isin(sides, sides_left)]
    count, label = label_graph(np.concatenate([merges, folded[:, :2], folded[:, 1:], bare]), len(vertices))
    inner_edges = label[ends[label[ends[:, 0]] == label[ends[:, 1]], 0]]
    corners = label[faces]
    inner_faces = corners[(corners[:, 0] == corners[:, 1]) & (corners[:, 1] == corners[:, 2]), 0]
    euler = np.bincount(label, minlength=count) - np.bincount(inner_edges, minlength=count) + np.bincount(inner_faces, minlength=count)
    wrong = np.flatnonzero(euler != 1)
    members = np.flatnonzero(np.isin(label, wrong))
    group = np.searchsorted(wrong, label[members])
    points = vertices[members]
    balls = np.zeros((len(wrong), 4))
    for axis in range(3):
        balls[:, axis] = np.bincount(group, weights=points[:, axis], minlength=len(wrong))
    balls[:, :3] /= np.maximum(np.bincount(group, minlength=len(wrong)), 1)[:, None]
    np.maximum.at(balls[:, 3], group, np.linalg.norm(points - balls[group, :3], axis=1))
    return balls


class Source:
    """Mesh da ridurre e zone da lasciare come sono: sfere, una riga per centro e raggio."""

    def __init__(self, mesh: trimesh.Trimesh, balls: np.ndarray):
        self.vertices, self.faces = diagnose.as_arrays(mesh)
        self.balls = balls

    @cached_property
    def tree(self) -> cKDTree:
        return cKDTree(self.vertices)

    @cached_property
    def edge(self) -> float:
        a, b = self.vertices[self.faces[:, 0]], self.vertices[self.faces[:, 1]]
        return float(np.median(np.linalg.norm(a - b, axis=1)))

    def protected(self, balls: np.ndarray) -> np.ndarray:
        """Facce che toccano una delle sfere."""
        inside = np.zeros(len(self.vertices), dtype=bool)
        if len(balls):
            found = self.tree.query_ball_point(balls[:, :3], balls[:, 3], workers=-1)
            inside[np.concatenate([np.asarray(item, dtype=np.int64) for item in found])] = True
        return inside[self.faces].any(axis=1)

    def simplify(self, target: int, balls: np.ndarray) -> tuple[trimesh.Trimesh, np.ndarray]:
        """Riduce fuori dalle sfere e ricuce.

        Restituisce anche le sfere attorno ai vertici fusi che hanno cambiato la topologia.
        """
        kept = self.protected(balls)
        if kept.all():
            return trimesh.Trimesh(self.vertices, self.faces, process=False), np.zeros((0, 4))
        free = self.faces[~kept]
        used, local = np.unique(free, return_inverse=True)
        # Il bordo verso le zone protette non si muove: così le due parti combaciano.
        original, local = self.vertices[used], local.reshape(-1, 3).astype(np.int32)
        points, faces, merges = fast_simplification.simplify(
            original, local, return_collapses=True,
            target_count=int(np.clip(target - kept.sum(), 4, len(free))), preserve_border=bool(kept.any()),
        )
        changed = broken_groups(original, local, merges)
        faces = np.asarray(faces, dtype=np.int64)
        if kept.any():
            points, faces = self.sew(points, faces, used, self.faces[kept])
        points, faces = compact(points, faces[~same_triangle(faces)])
        # Precisione dell'STL: i controlli valgono anche per il file scritto.
        return trimesh.Trimesh(points.astype(np.float32), faces, process=False), changed

    def sew(self, points: np.ndarray, faces: np.ndarray, used: np.ndarray, kept: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Unisce la parte ridotta alle facce tenute, riconoscendo i vertici del bordo comune."""
        touched = np.zeros(len(self.vertices), dtype=bool)
        touched[kept] = True
        ring = used[touched[used]]
        edges = build_edges(faces, len(points))
        rim = np.unique(edges.ends[edges.counts % 2 == 1])
        # Nel bordo c'è anche quello di una mesh aperta, che non va cucito.
        rim = rim[cKDTree(self.vertices[ring]).query(points[rim])[0] == 0]

        def ordered(index, where):
            return index[np.lexsort(where[index].T)]  # stabile: i vertici coincidenti restano nel loro ordine

        ring, rim = ordered(ring, self.vertices), ordered(rim, points)
        renamed = np.arange(len(points)) + len(self.vertices)
        # Se qualche vertice non si ritrova, la cucitura resta aperta e il controllo scarta il tentativo.
        if len(ring) == len(rim):
            renamed[rim] = ring
        return np.concatenate([self.vertices, points]), np.concatenate([kept, renamed[faces]])


def crossings(mesh: trimesh.Trimesh) -> dict:
    vertices, faces = diagnose.as_arrays(mesh)
    return diagnose.self_intersections(vertices, faces, build_edges(faces, len(vertices)), build_tree(vertices, faces))


def find_defects(mesh: trimesh.Trimesh, info: dict, wanted: dict, changed: np.ndarray) -> tuple[list[str], np.ndarray]:
    """Difetti nati dalla riduzione: i nomi, e le sfere che li contengono."""
    vertices, faces = diagnose.as_arrays(mesh)
    reasons = [text for key, text in COUNTS.items() if info[key] > wanted[key]]
    balls = [changed]
    if info["self_intersecting_faces"] > wanted["self_intersecting_faces"]:
        balls.append(around(vertices[faces[info["crossed_faces"]]]))
    if any(info[key] > wanted[key] for key in ("non_manifold_edges", "boundary_edges", "pinched_vertices")):
        edges = build_edges(faces, len(vertices))
        balls.append(around(vertices[edges.ends[(edges.counts > 2) | (edges.counts == 1)]]))
        pinched = np.isin(faces, np.flatnonzero(count_fans(faces, edges, len(vertices)) > 1)).any(axis=1)
        balls.append(around(vertices[faces[pinched]]))
    # Con altri difetti il numero di fori non è calcolabile: lo si guarda solo quando sono risolti.
    same = [text for key, text in EQUAL.items() if wanted[key] is not None and info[key] not in (None, wanted[key])]
    if len(changed) and not same:
        same = ["cambia la topologia"]
    return reasons + same, np.concatenate(balls)


def reduce(source: Source, target: int, wanted: dict, reference: Reference, tolerance_mm: float) -> tuple:
    """Riduce fino a target facce, proteggendo i punti dove nasce un difetto.

    Con tolleranza infinita conta solo la topologia.

    Restituisce mesh, controlli, scostamento, sfere protette e il motivo dello scarto, se c'è.
    """
    balls, growth = source.balls, BALL_SIZE
    limit = MAX_RATIO * tolerance_mm
    for _ in range(MAX_PASSES):
        mesh, changed = source.simplify(target, balls)
        info = {**diagnose.topology(mesh), **crossings(mesh)}
        reasons, found = find_defects(mesh, info, wanted, changed)
        deviation, far = reference.locate(mesh, limit)
        if len(far):
            reasons.append("scostamento massimo")
            found = np.concatenate([found, np.column_stack([far, np.full(len(far), limit)])])
        if not reasons or len(found) == 0 or deviation["p99_mm"] > tolerance_mm:
            break  # riuscito, oppure non rimediabile proteggendo qualche punto
        # Un difetto minuscolo può non contenere nessun vertice: conta almeno il lato tipico.
        found[:, 3] = growth * np.maximum(found[:, 3], source.edge)
        balls = np.concatenate([balls, found])
        growth *= BALL_GROWTH
        if source.protected(balls).sum() > MAX_PROTECTED * target:
            reasons = ["troppe zone da proteggere"]
            break
    return mesh, info, deviation, balls, reasons[0] if reasons else None


def decimate(mesh: trimesh.Trimesh, wanted: dict, reference: Reference, tolerance_mm: float, faces: int | None = None, show=lambda trial: None):
    """Cerca il minimo di facce con il 99° percentile dello scostamento entro la tolleranza
    e il massimo entro MAX_RATIO tolleranze.

    wanted: controlli della mesh di partenza. faces: numero di facce imposto, senza ricerca.
    Restituisce mesh, controlli, scostamento e tentativi. La mesh è None se nessun tentativo va bene.
    """
    if "self_intersecting_faces" not in wanted:
        wanted = {**wanted, **crossings(mesh)}
    total = len(mesh.faces)
    sources, best, trials = [Source(mesh, np.zeros((0, 4)))], None, []
    # Versioni intermedie da cui partono i tentativi: costano una volta sola. Con un numero imposto
    # si scende a gradini, perché le zone protette abbiano meno facce.
    steps = [FIRST_CUT_FACES] if total > REUSE_RATIO * FIRST_CUT_FACES and (faces or 0) < FIRST_CUT_FACES / REUSE_RATIO else []
    while faces and (steps[-1] if steps else total) > MAX_STEP * faces:
        steps.append((steps[-1] if steps else total) // MAX_STEP)
    for step in steps:
        cut, _, _, balls, reason = reduce(sources[-1], step, wanted, reference, np.inf if faces else tolerance_mm)
        if reason is not None:
            break
        sources.append(Source(cut, balls))
    # bad e good sono i limiti dell'intervallo ancora incerto, in facce richieste.
    bad, good, target = MIN_FACES, total, faces or min(START_FACES, int(total / REUSE_RATIO))
    while len(trials) < MAX_TRIALS and (target < total if faces else MIN_FACES <= target <= total / REUSE_RATIO):
        source = min((item for item in sources if len(item.faces) >= REUSE_RATIO * target), key=lambda item: len(item.faces), default=sources[0])
        light, info, deviation, balls, reason = reduce(source, target, wanted, reference, np.inf if faces else tolerance_mm)
        if deviation["p99_mm"] > tolerance_mm and not faces:
            reason = "scostamento"
        trials.append({
            "target": int(target), "triangles": len(light.faces), "p99_mm": deviation["p99_mm"], "max_mm": deviation["max_mm"],
            "protected_spots": len(balls), "rejected": reason,
        })
        show(trials[-1])
        gain = 1.0
        if reason is None:
            gain = (len(best[0].faces) if best else total) / len(light.faces)
            if gain > 1:
                best = light, info, deviation
                sources.append(Source(light, balls))
        if faces or reason is None and gain < CLOSE_ENOUGH:
            break
        if reason is None:
            good = min(good, target)
        else:
            bad = max(bad, target)
        if good <= CLOSE_ENOUGH * bad:
            break
        # L'errore va all'incirca come l'inverso delle facce: da qui la stima del prossimo tentativo.
        guess = target * deviation["p99_mm"] / tolerance_mm * 1.03
        inside = np.sqrt(CLOSE_ENOUGH)
        if best and bad > MIN_FACES and not bad * inside < guess < good / inside or reason not in (None, "scostamento"):
            guess = np.sqrt(bad * good) if best else 2 * target  # la stima non aiuta: si va a metà
        target = int(np.clip(guess, max(bad * inside, target / MAX_STEP), min(good / inside, target * 4)))
    return *(best or (None, None, None)), trials
