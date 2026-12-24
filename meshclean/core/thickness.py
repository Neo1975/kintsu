"""Spessori: raggi lungo la normale interna, fino alla faccia opposta.

Conta come parete solo ciò che ha davanti una faccia quasi parallela: verso uno spigolo o una
punta lo spessore va sempre a zero, e segnalarlo non direbbe nulla.
"""

import igl
import numpy as np
import trimesh
from scipy.spatial import cKDTree

from .topology import cross_products, label_graph, vertex_sum

SAMPLES = 200_000
# Distanza dalla superficie a cui si guarda se c'è altro materiale, come frazione della diagonale.
OUTSIDE_OFFSET = 1e-5
# Coseno dell'angolo oltre il quale due facce opposte non formano più una parete (30 gradi).
WALL_COSINE = 0.87
# Una zona sottile con meno punti di così è rumore.
MIN_ZONE_SAMPLES = 3
# Distanza a cui due punti sottili fanno parte della stessa zona, in spessori minimi e in distanze tra i punti.
ZONE_REACH, ZONE_SPACINGS = 2, 2.5
MAX_ZONES = 100
# Distanza massima tra due cubetti che si toccano, anche solo in un angolo.
NEXT_CELL = 1.8


def probe(vertices: np.ndarray, faces: np.ndarray, normals: np.ndarray, tree: igl.AABB, points: np.ndarray, inward: np.ndarray, limit_mm: float) -> np.ndarray:
    """Spessore della parete sotto ogni punto. Infinito se di fronte non c'è una faccia quasi parallela.

    Sotto il limite si controlla anche che ai due lati ci sia il vuoto: dove due pezzi si
    compenetrano la superficie nascosta di uno non è la fine del materiale.
    """
    diagonal = np.linalg.norm(np.ptp(vertices, axis=0))
    offset = 1e-6 * diagonal
    hit, distance, _ = tree.intersect_ray_first(vertices, faces, points + offset * inward, inward)
    hit = np.asarray(hit)
    ahead = normals[hit]
    # Una faccia che guarda verso il punto è l'ingresso in un altro pezzo, non la fine del materiale.
    facing = (ahead * inward).sum(axis=1) > WALL_COSINE * np.linalg.norm(ahead, axis=1)
    walls = np.where((hit >= 0) & facing, np.asarray(distance) + offset, np.inf)
    thin = np.flatnonzero(walls < limit_mm)
    if len(thin):
        start, step = points[thin], inward[thin]
        gap = OUTSIDE_OFFSET * diagonal
        outside = np.concatenate([start - gap * step, start + (walls[thin, None] + gap) * step])
        covered = np.asarray(igl.fast_winding_number(vertices, faces, outside)).reshape(2, -1).max(axis=0) > 0.5
        walls[thin[covered]] = np.inf
    return walls


def sample(vertices: np.ndarray, faces: np.ndarray, double_area: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Punti distribuiti sull'area e indice della loro faccia."""
    random = np.random.default_rng(0)  # stesso file, stesso risultato
    cumulative = np.cumsum(double_area)
    picked = np.searchsorted(cumulative, random.random(SAMPLES) * cumulative[-1], side="right")
    picked = np.minimum(picked, len(faces) - 1)
    picked = picked[double_area[picked] > 0]
    u, v = random.random((2, len(picked)))
    outside = u + v > 1
    u[outside], v[outside] = 1 - u[outside], 1 - v[outside]
    a, b, c = (vertices[faces[picked, i]] for i in range(3))
    return a + u[:, None] * (b - a) + v[:, None] * (c - a), picked


def measure(vertices: np.ndarray, faces: np.ndarray, normals: np.ndarray, tree: igl.AABB, limit_mm: float) -> dict:
    """Stima gli spessori del modello ed elenca le zone sotto il limite, dalla più ampia."""
    double_area = np.linalg.norm(normals, axis=1)
    points, picked = sample(vertices, faces, double_area)
    outward = normals[picked] / double_area[picked, None]
    walls = probe(vertices, faces, normals, tree, points, -outward, limit_mm)
    found = walls[np.isfinite(walls)]
    if len(found) == 0:
        return {"limit_mm": limit_mm, "min_mm": None, "p1_mm": None, "median_mm": None, "thin_area_ratio": 0.0, "thin_zones": []}
    thin = walls < limit_mm
    share = double_area.sum() / 2 / len(points)
    return {
        "limit_mm": limit_mm,
        "min_mm": float(found.min()),
        "p1_mm": float(np.percentile(found, 1)),
        "median_mm": float(np.median(found)),
        "thin_area_ratio": float(thin.mean()),
        "thin_zones": zones(points[thin], outward[thin], walls[thin], share, limit_mm),
    }


def zones(points: np.ndarray, outward: np.ndarray, walls: np.ndarray, share: float, limit_mm: float) -> list[dict]:
    """Raggruppa i punti sottili vicini. share: area rappresentata da ogni punto."""
    if len(points) == 0:
        return []
    # Si uniscono i cubetti vicini, non i singoli punti: se è sottile tutto il modello le coppie sarebbero troppe.
    side = max(ZONE_REACH * limit_mm, ZONE_SPACINGS * np.sqrt(share)) / 2
    cells, cell = np.unique(np.floor(points / side).astype(np.int64), axis=0, return_inverse=True)
    count, label = label_graph(cKDTree(cells).query_pairs(NEXT_CELL, output_type="ndarray"), len(cells))
    label = label[cell.ravel()]
    size = np.bincount(label, minlength=count)
    result = []
    for zone in np.argsort(-size, kind="stable")[:MAX_ZONES]:
        if size[zone] < MIN_ZONE_SAMPLES:
            break
        members = np.flatnonzero(label == zone)
        # Il punto da guardare è uno della zona: il centro potrebbe cadere nel vuoto.
        nearest = members[np.linalg.norm(points[members] - points[members].mean(axis=0), axis=1).argmin()]
        result.append({
            "area_mm2": float(size[zone] * share / 2),  # i punti stanno sulle due facce
            "thickness_mm": float(np.percentile(walls[members], 10)),  # un solo raggio può sbagliare
            "center_mm": points[nearest].tolist(), "axis": outward[nearest].tolist(),
            "radius_mm": float(np.linalg.norm(points[members] - points[nearest], axis=1).max()),
        })
    return result


def at_vertices(mesh: trimesh.Trimesh, limit_mm: float) -> np.ndarray:
    """Quanto manca allo spessore minimo in ogni vertice: 0 se basta, 1 se la parete non ha spessore."""
    vertices, faces = np.ascontiguousarray(mesh.vertices, dtype=np.float64), np.ascontiguousarray(mesh.faces, dtype=np.int64)
    normals = cross_products(vertices, faces)
    tree = igl.AABB()
    tree.init(vertices, faces)
    outward = vertex_sum(normals, faces, len(vertices))
    outward /= np.maximum(np.linalg.norm(outward, axis=1), np.finfo(float).tiny)[:, None]
    return np.clip(1 - probe(vertices, faces, normals, tree, vertices, -outward, limit_mm) / limit_mm, 0, 1)
