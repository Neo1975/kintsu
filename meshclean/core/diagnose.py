"""Diagnosi: topologia, buchi, gusci, autointersezioni e spessori."""

import igl
import numpy as np
import trimesh

from .holes import measure_holes, trace_holes
from .orient import count_shells
from .topology import Edges, build_edges, count_fans, cross_products, label_graph

THICKNESS_SAMPLES = 200_000
# Un triangolo è degenere se l'altezza è sotto questa frazione del lato maggiore.
DEGENERATE_RATIO = 1e-6
# Tratto trascurato alle estremità di ogni spigolo nella ricerca delle autointersezioni.
EDGE_MARGIN = 1e-4
MAX_LISTED = 10


def as_arrays(mesh: trimesh.Trimesh) -> tuple[np.ndarray, np.ndarray]:
    return np.ascontiguousarray(mesh.vertices, dtype=np.float64), np.ascontiguousarray(mesh.faces, dtype=np.int64)


def list_holes(vertices: np.ndarray, edges: Edges) -> dict:
    """Raggruppa gli spigoli di bordo in anelli, dal più lungo."""
    ends = edges.ends[edges.counts == 1]
    if len(ends) == 0:
        return {"holes": 0, "largest_holes": []}
    nodes, local = np.unique(ends, return_inverse=True)
    local = local.reshape(-1, 2)
    count, labels = label_graph(local, len(nodes))
    lengths = np.linalg.norm(vertices[ends[:, 0]] - vertices[ends[:, 1]], axis=1)
    perimeter = np.bincount(labels[local[:, 0]], weights=lengths, minlength=count)
    size = np.bincount(labels, minlength=count)
    center = np.column_stack([np.bincount(labels, weights=vertices[nodes, i]) for i in range(3)]) / size[:, None]
    largest = np.argsort(-perimeter)[:MAX_LISTED]
    return {
        "holes": count,
        "largest_holes": [
            {"perimeter_mm": float(perimeter[i]), "edges": int(size[i]), "center_mm": center[i].tolist()} for i in largest
        ],
    }


def list_components(vertices: np.ndarray, faces: np.ndarray, edges: Edges) -> dict:
    """Parti che non condividono alcun vertice, dalla più grande."""
    count, labels = label_graph(edges.ends, len(vertices))
    triangles = np.bincount(labels[faces[:, 0]], minlength=count)
    low, high = np.full((count, 3), np.inf), np.full((count, 3), -np.inf)
    np.minimum.at(low, labels, vertices)
    np.maximum.at(high, labels, vertices)
    size = high - low
    real = np.flatnonzero(triangles)  # i vertici isolati non contano
    largest = real[np.argsort(-size[real].max(axis=1), kind="stable")][:MAX_LISTED]
    return {
        "components": len(real),
        "largest_components": [{"triangles": int(triangles[i]), "size_mm": size[i].tolist()} for i in largest],
    }


def topology(mesh: trimesh.Trimesh) -> dict:
    """Controlli veloci, adatti anche al risultato da milioni di facce."""
    vertices, faces = as_arrays(mesh)
    return measure(vertices, faces, cross_products(vertices, faces), build_edges(faces, len(vertices)))


def measure(vertices: np.ndarray, faces: np.ndarray, normals: np.ndarray, edges: Edges) -> dict:
    used = np.zeros(len(vertices), dtype=bool)
    used[faces] = True
    boundary = int((edges.counts == 1).sum())
    non_manifold = int((edges.counts > 2).sum())
    lengths = np.linalg.norm(vertices[edges.ends[:, 0]] - vertices[edges.ends[:, 1]], axis=1)
    fans = count_fans(faces, edges, len(vertices))
    info = {
        "vertices": int(used.sum()),
        "triangles": len(faces),
        "size_mm": np.ptp(vertices[used], axis=0).tolist(),
        "area_mm2": float(np.linalg.norm(normals, axis=1).sum() / 2),
        "volume_mm3": float((vertices[faces[:, 0]] * normals).sum() / 6),
        "median_edge_mm": float(np.median(lengths)),
        "closed": boundary == 0,
        "boundary_edges": boundary,
        "non_manifold_edges": non_manifold,
        "pinched_vertices": int((fans > 1).sum()),
        **list_holes(vertices, edges),
        **list_components(vertices, faces, edges),
    }
    # Fori passanti dalla formula di Eulero: ha senso solo su superfici chiuse e manifold.
    # Un vertice strozzato conta una volta per ogni punta, come se le punte fossero staccate.
    info["through_holes"] = None
    if info["closed"] and non_manifold == 0:
        euler = int(fans.sum()) - len(edges.ends) + len(faces)
        surfaces = label_graph(np.column_stack([edges.faces_of(slice(None), 0), edges.faces_of(slice(None), 1)]), len(faces))[0]
        if euler % 2 == 0:  # dispari solo se la superficie non è orientabile
            info["through_holes"] = surfaces - euler // 2
    return info


def self_intersections(vertices: np.ndarray, faces: np.ndarray, edges: Edges, tree: igl.AABB) -> dict:
    """Facce attraversate da uno spigolo di un'altra faccia.

    Due triangoli non complanari si intersecano solo se uno spigolo di uno attraversa
    l'altro. Le facce sovrapposte ed esattamente complanari non vengono viste.
    """
    start = vertices[edges.ends[:, 0]]
    span = vertices[edges.ends[:, 1]] - start
    origin, direction = start + EDGE_MARGIN * span, (1 - 2 * EDGE_MARGIN) * span
    hit = np.asarray(tree.intersect_ray_first(vertices, faces, origin, direction, 1.0)[0]).copy()

    def adjacent(edge, face):
        return (faces[face][:, :, None] == edges.ends[edge][:, None, :]).any(axis=(1, 2))

    crossed = np.flatnonzero(hit >= 0)
    # Una faccia vicina colpita per arrotondamento può nasconderne un'altra: si guardano tutte.
    for edge in crossed[adjacent(crossed, hit[crossed])]:
        found = tree.intersect_ray(vertices, faces, origin[edge : edge + 1], direction[edge : edge + 1])[0]
        others = np.array([face for face, t, *_ in found if 0 <= t <= 1], dtype=np.int64)
        others = others[~adjacent(np.full(len(others), edge), others)]
        hit[edge] = others[0] if len(others) else -1
    crossed = np.flatnonzero(hit >= 0)
    involved = [hit[crossed]]
    for slot in range(int(edges.counts[crossed].max(initial=0))):
        involved.append(edges.faces_of(crossed[edges.counts[crossed] > slot], slot))
    involved = np.unique(np.concatenate(involved))
    where = vertices[faces[involved[0]]].mean(axis=0).tolist() if len(involved) else None
    return {"self_intersecting_faces": len(involved), "self_intersection_example_mm": where, "crossed_faces": involved}


def thickness(vertices: np.ndarray, faces: np.ndarray, normals: np.ndarray, tree: igl.AABB, limit_mm: float) -> dict:
    """Stima gli spessori: raggi lungo la normale interna da punti distribuiti sull'area."""
    double_area = np.linalg.norm(normals, axis=1)
    random = np.random.default_rng(0)  # stesso file, stesso risultato
    cumulative = np.cumsum(double_area)
    picked = np.searchsorted(cumulative, random.random(THICKNESS_SAMPLES) * cumulative[-1], side="right")
    picked = np.minimum(picked, len(faces) - 1)
    picked = picked[double_area[picked] > 0]
    u, v = random.random((2, len(picked)))
    outside = u + v > 1
    u[outside], v[outside] = 1 - u[outside], 1 - v[outside]
    a, b, c = (vertices[faces[picked, i]] for i in range(3))
    points = a + u[:, None] * (b - a) + v[:, None] * (c - a)
    inward = -normals[picked] / double_area[picked, None]
    offset = 1e-6 * np.linalg.norm(np.ptp(vertices, axis=0))
    hit, distance, _ = tree.intersect_ray_first(vertices, faces, points + offset * inward, inward)
    found = np.asarray(hit) >= 0
    distance, points = np.asarray(distance)[found] + offset, points[found]
    if len(distance) == 0:
        return {"limit_mm": limit_mm, "min_mm": None, "p1_mm": None, "median_mm": None, "thin_area_ratio": None, "thinnest_mm": None}
    return {
        "limit_mm": limit_mm,
        "min_mm": float(distance.min()),
        "p1_mm": float(np.percentile(distance, 1)),
        "median_mm": float(np.median(distance)),
        "thin_area_ratio": float((distance < limit_mm).mean()),
        "thinnest_mm": points[distance.argmin()].tolist(),
    }


def add_walls(vertices: np.ndarray, faces: np.ndarray, holes: list[dict]) -> None:
    """Spessore minimo del materiale attorno a ogni foro: dice se a chiuderlo è solo un filo."""
    if not holes:
        return
    tree = igl.AABB()
    tree.init(vertices, faces)
    offset = 1e-6 * np.linalg.norm(np.ptp(vertices, axis=0))
    random = np.random.default_rng(0)
    for hole in holes:
        # Un raggio esattamente parallelo agli assi può passare tra due facce: lo si inclina appena.
        inward = -hole["loop_normals"] + random.normal(scale=1e-3, size=hole["loop"].shape)
        inward /= np.linalg.norm(inward, axis=1)[:, None]
        hit, distance, _ = tree.intersect_ray_first(vertices, faces, hole["loop"] + offset * inward, inward)
        distance = np.where(np.asarray(hit) >= 0, np.asarray(distance) + offset, np.inf)
        hole["loop_walls"] = distance
        # Mediana di tre punti vicini: un solo raggio può uscire da uno spigolo.
        smooth = np.median([np.roll(distance, 1), distance, np.roll(distance, -1)], axis=0).min()
        hole["wall_mm"] = float(smooth) if np.isfinite(smooth) else None


def through_holes(mesh: trimesh.Trimesh, info: dict, limit_mm: float, known: list[dict] = ()) -> dict:
    """Misura i fori passanti contati in info. Quelli fino alla soglia sono da chiudere.

    I fori già in known tengono la decisione presa allora: il loro "known" ne dà la posizione.
    """
    count = info["through_holes"] or 0
    vertices, faces = as_arrays(mesh)
    measured = measure_holes(vertices, faces, count, known)
    add_walls(vertices, faces, measured["holes"])
    for hole in measured["holes"]:
        hole["small"] = hole["defect"] = hole["diameter_mm"] <= limit_mm
        if hole.get("known") is not None:
            hole["defect"] = known[hole["known"]]["defect"]
    return {
        "through_hole_limit_mm": limit_mm,
        "unmeasured_through_holes": count - measured["located"],
        "through_holes_reliable": measured["reliable"],
        "small_through_holes": sum(hole["small"] for hole in measured["holes"]),
        "through_hole_list": measured["holes"],
        "hole_frame": measured["frame"],
    }


def mark_new_holes(original: trimesh.Trimesh, before: dict, after: dict, voxel_mm: float) -> None:
    """Segna i fori del risultato che nell'originale non c'erano."""
    holes = after["through_hole_list"]
    for hole, old in zip(holes, trace_holes(*as_arrays(original), before["hole_frame"], holes, voxel_mm)):
        hole["new"] = not old


def find_defects(info: dict) -> list[str]:
    """Motivi per cui la mesh non è "chiusa e sana". Elenco vuoto: il voxel remesh non serve."""
    # Gli incroci sciolti prima di misurare i fori non sono più difetti.
    crossed = info["self_intersecting_faces"]
    if "untangled" in info and not info["untangled"]["spots_failed"]:
        crossed = 0
    checks = [
        (info.get("opened", info)["holes"], "aperta: {} buchi"),
        (info["non_manifold_edges"], "{} spigoli non-manifold"),
        (info["non_orientable_shells"], "{} gusci senza un dentro e un fuori"),
        (crossed, "{} facce che si intersecano"),
        (info["inner_shells"], "{} gusci dentro un altro solido"),
        (sum(hole["defect"] for hole in info["through_hole_list"]), "{} fori passanti da chiudere"),
    ]
    return [text.format(value) for value, text in checks if value]


def set_verdict(info: dict) -> None:
    info["defects"] = find_defects(info)
    info["healthy"] = not info["defects"]


def inspect(mesh: trimesh.Trimesh, min_thickness_mm: float) -> dict:
    """Diagnosi di una mesh normalizzata, esclusa la misura dei fori passanti."""
    vertices, faces = as_arrays(mesh)
    edges = build_edges(faces, len(vertices))
    normals = cross_products(vertices, faces)
    info = measure(vertices, faces, normals, edges)
    double_area = np.linalg.norm(normals, axis=1)  # doppio dell'area
    sides = np.stack([((vertices[faces[:, i]] - vertices[faces[:, i - 1]]) ** 2).sum(axis=1) for i in range(3)])
    info["flat_faces"] = np.flatnonzero(double_area <= DEGENERATE_RATIO * sides.max(axis=0))
    info["degenerate_faces"] = len(info["flat_faces"])
    info.update(count_shells(vertices, faces, normals, edges))
    tree = igl.AABB()
    tree.init(vertices, faces)
    info.update(self_intersections(vertices, faces, edges, tree))
    info["thickness"] = thickness(vertices, faces, normals, tree, min_thickness_mm)
    return info


def diagnose(mesh: trimesh.Trimesh, min_thickness_mm: float, hole_limit_mm: float) -> dict:
    """Diagnosi completa di una mesh normalizzata."""
    info = inspect(mesh, min_thickness_mm)
    info.update(through_holes(mesh, info, hole_limit_mm))
    set_verdict(info)
    return info
