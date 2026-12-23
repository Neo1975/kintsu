"""Riduzione delle facce: la mesh più leggera che resta entro la tolleranza e conserva la topologia."""

import fast_simplification
import igl
import numpy as np
import trimesh

from . import diagnose, repair
from .deviation import Reference, build_tree
from .topology import build_edges, compact

# Primo tentativo: le facce del workflow manuale. La ricerca può scendere o salire.
START_FACES = 500_000
MIN_FACES = 200
# La ricerca si ferma quando il limite buono e quello cattivo distano meno di così.
CLOSE_ENOUGH = 1.1
MAX_TRIALS = 12
# Un tentativo parte da un risultato precedente se ha almeno queste volte le facce richieste.
REUSE_RATIO = 1.5
# Facce della versione intermedia, per le mesh molto più pesanti.
FIRST_CUT_FACES = 1_000_000
KEPT = ("components", "through_holes")
CROSSED = "facce incrociate"
# libigl può evitare gli incroci mentre riduce, ma è lento: solo sulle mesh fino a queste facce.
MAX_BLOCKING_FACES = 300_000
# Scostamento massimo ammesso, in tolleranze: il 99° percentile non vede un difetto isolato.
MAX_RATIO = 4


def drop_flaps(faces: np.ndarray) -> np.ndarray:
    """Toglie le coppie di facce ripiegate una sull'altra: stessi vertici, versi opposti.

    La libreria ne lascia qualcuna sulle zone piatte. Senza, gli spigoli attorno combaciano.
    """
    low, middle, high = np.sort(faces, axis=1).T
    order = np.lexsort((high, middle, low))
    same = (np.diff(low[order]) == 0) & (np.diff(middle[order]) == 0) & (np.diff(high[order]) == 0)
    if not same.any():
        return faces
    group = np.cumsum(np.r_[True, ~same]) - 1
    return faces[np.sort(order[np.bincount(group)[group] != 2])]


def to_mesh(points: np.ndarray, faces: np.ndarray) -> trimesh.Trimesh:
    points, faces = compact(points, np.asarray(faces, dtype=np.int64))
    # Precisione dell'STL: i controlli valgono anche per il file scritto.
    return trimesh.Trimesh(points.astype(np.float32), faces, process=False)


def simplify_fast(mesh: trimesh.Trimesh, faces: int) -> trimesh.Trimesh:
    """fast-simplification: non ripiega le facce, ma dove il dettaglio è minuscolo può rompere la topologia."""
    points, triangles = fast_simplification.simplify(
        np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int32), target_count=int(faces)
    )[:2]
    return to_mesh(points, drop_flaps(np.asarray(triangles, dtype=np.int64)))


def simplify(mesh: trimesh.Trimesh, faces: int, block_crossings: bool = False) -> trimesh.Trimesh:
    """libigl: conserva sempre la topologia. È una decina di volte più lenta e sulle zone piatte può ripiegare qualche faccia."""
    vertices, triangles = diagnose.as_arrays(mesh)
    return to_mesh(*igl.qslim(vertices, triangles, int(faces), block_crossings)[:2])


def crossings(mesh: trimesh.Trimesh) -> dict:
    vertices, faces = diagnose.as_arrays(mesh)
    return diagnose.self_intersections(vertices, faces, build_edges(faces, len(vertices)), build_tree(vertices, faces))


def check(mesh: trimesh.Trimesh, wanted: dict, tolerance_mm: float) -> tuple[trimesh.Trimesh, dict, str | None]:
    """Controlla topologia e incroci, e scioglie i pochi incroci nati dalla riduzione.

    Restituisce mesh, controlli e il motivo dello scarto, se c'è.
    """
    info = {**diagnose.topology(mesh), **crossings(mesh)}
    crossed, max_crossed = info["crossed_faces"], wanted["self_intersecting_faces"]
    if len(crossed) > max_crossed or info["pinched_vertices"]:
        if len(crossed) <= repair.MAX_UNTANGLED and info["non_manifold_edges"] == 0:
            mesh, _ = repair.untangle(mesh, crossed, crossed[:0], min(tolerance_mm, repair.MAX_SHIFT_MM))
            info = {**diagnose.topology(mesh), **crossings(mesh)}
    if info["boundary_edges"] > wanted["boundary_edges"]:
        return mesh, info, "si apre"
    if info["non_manifold_edges"] > wanted["non_manifold_edges"]:
        return mesh, info, "spigoli non-manifold"
    for key, text in zip(KEPT, ("cambiano le componenti", "cambiano i fori passanti")):
        if wanted[key] is not None and info[key] != wanted[key]:
            return mesh, info, text
    if info["self_intersecting_faces"] > max_crossed:
        return mesh, info, CROSSED
    return mesh, info, None


def reduce(sources: list, target: int, wanted: dict, tolerance_mm: float) -> tuple[trimesh.Trimesh, dict, str | None, str]:
    """Riduce e controlla. Se la libreria veloce rompe qualcosa, riprova con libigl."""
    source = min((item for item in sources if len(item.faces) >= REUSE_RATIO * target), key=lambda item: len(item.faces), default=sources[0])
    mesh, info, reason = check(simplify_fast(source, target), wanted, tolerance_mm)
    if reason is None or not libigl_works(wanted):
        return mesh, info, reason, "fast-simplification"
    result = check(simplify(source, target), wanted, tolerance_mm)
    if result[2] == CROSSED and len(source.faces) <= MAX_BLOCKING_FACES:
        result = check(simplify(source, target, True), wanted, tolerance_mm)
    return *result, "libigl"


def libigl_works(wanted: dict) -> bool:
    """La decimazione di libigl richiede una mesh manifold."""
    return wanted["non_manifold_edges"] == 0


def too_far(deviation: dict, tolerance_mm: float) -> str | None:
    if deviation["p99_mm"] > tolerance_mm:
        return "scostamento"
    if deviation["max_mm"] > MAX_RATIO * tolerance_mm:
        return "scostamento massimo"
    return None


def decimate(mesh: trimesh.Trimesh, wanted: dict, reference: Reference, tolerance_mm: float, faces: int | None = None, show=lambda trial: None):
    """Cerca il minimo di facce con il 99° percentile dello scostamento entro la tolleranza
    e il massimo entro MAX_RATIO tolleranze.

    wanted: controlli della mesh di partenza. faces: numero di facce imposto, senza ricerca.
    Restituisce mesh, controlli, scostamento e tentativi. La mesh è None se nessun tentativo va bene.
    """
    if "self_intersecting_faces" not in wanted:
        wanted = {**wanted, **crossings(mesh)}
    total = len(mesh.faces)
    sources, best, trials = [mesh], None, []
    if total > REUSE_RATIO * FIRST_CUT_FACES and (faces or 0) < FIRST_CUT_FACES / REUSE_RATIO:
        # Versione intermedia da cui partono i tentativi: costa una volta sola.
        cut, _, reason, _ = reduce(sources, FIRST_CUT_FACES, wanted, tolerance_mm)
        if reason is None:
            sources.append(cut)
    bad, target = 0, faces or min(START_FACES, int(total / REUSE_RATIO))
    while len(trials) < MAX_TRIALS and (target < total if faces else MIN_FACES <= target <= total / REUSE_RATIO):
        candidate, info, reason, tool = reduce(sources, target, wanted, tolerance_mm)
        deviation = reference.compare(candidate)
        if reason is None:
            sources.append(candidate)
            if not faces:
                reason = too_far(deviation, tolerance_mm)
        trials.append({
            "target": int(target), "triangles": len(candidate.faces), "p99_mm": deviation["p99_mm"], "max_mm": deviation["max_mm"],
            "tool": tool, "rejected": reason,
        })
        show(trials[-1])
        if reason is None and (best is None or len(candidate.faces) < len(best[0].faces)):
            best = candidate, info, deviation
        if faces or len(candidate.faces) > 1.05 * target:  # nel secondo caso sotto non si può scendere
            break
        if reason is not None:
            bad = max(bad, target)
        low, high = max(bad, MIN_FACES), len(best[0].faces) if best else total
        if high <= CLOSE_ENOUGH * low:
            break
        # L'errore va all'incirca come l'inverso delle facce: da qui la stima del prossimo tentativo.
        guess = target * max(deviation["p99_mm"], deviation["max_mm"] / MAX_RATIO) / tolerance_mm * 1.03
        inside = np.sqrt(CLOSE_ENOUGH)
        if best and bad and not low * inside < guess < high / inside or reason and not reason.startswith("scostamento"):
            guess = np.sqrt(low * high) if best else 2 * target  # la stima non aiuta: si va a metà
        target = int(np.clip(guess, max(low * inside, target / 8), min(high / inside, target * 4)))
    return *(best or (None, None, None)), trials
