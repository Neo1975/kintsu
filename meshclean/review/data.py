"""Dati della pagina: modello alleggerito, dettaglio a piena risoluzione, scelte salvate."""

import json
from pathlib import Path

import numpy as np
import trimesh

from meshclean.core.diagnose import MAX_LISTED
from meshclean.core.errors import MeshcleanError
from meshclean.core.io import drop_duplicates
from meshclean.core.report import for_json
from meshclean.core.seam import CHOICES, Seams
from meshclean.core.topology import compact, cross_products, vertex_sum

# Triangoli del modello alleggerito: abbastanza per orientarsi, pochi per qualunque scheda video.
LIGHT_TRIANGLES = 600_000
# Triangoli al massimo in una zona a piena risoluzione. Oltre si restringe il raggio.
PATCH_TRIANGLES = 1_500_000
# Di una zona sottile lunga, per esempio un cordone, si guarda da vicino solo questo raggio in mm.
MAX_THIN_REACH_MM = 3
# Lo stesso per una zona in cui due superfici si toccano a tratti.
MAX_ZONE_REACH_MM = 6
SEAM_PARTS = ("cells", "points", "normals", "gap", "solid", "core", "zone", "options")


def pack(vertices: np.ndarray, normals: np.ndarray, faces: np.ndarray, shift: np.ndarray | None = None) -> bytes:
    """Formato letto dalla pagina: due conteggi, poi vertici, normali, indici e, se ci sono, gli spostamenti."""
    return b"".join([
        np.array([len(vertices), len(faces)], dtype="<u4").tobytes(),
        vertices.astype("<f4").tobytes(), normals.astype("<f4").tobytes(), faces.astype("<u4").tobytes(),
        b"" if shift is None else shift.astype("<f4").tobytes(),
    ])


def unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1), np.finfo(float).tiny)[:, None]


def lighten(vertices: np.ndarray, faces: np.ndarray, shift: np.ndarray | None = None, target: int = LIGHT_TRIANGLES) -> tuple:
    """Copia leggera, solo da guardare: unisce i vertici che cadono nello stesso cubetto.

    Le normali sono la somma di quelle originali, quindi le ombre restano dettagliate.
    I due lati di una parete sottile restano separati grazie al verso della normale.
    """
    cross = cross_products(vertices, faces)
    normals = vertex_sum(cross, faces, len(vertices))
    if len(faces) > target:
        area = np.linalg.norm(cross, axis=1).sum() / 2
        low = vertices.min(axis=0)
        # Con meno di 2^20 cubetti per lato la chiave sta in 63 bit.
        side = max(np.sqrt(3 * area / target), np.ptp(vertices, axis=0).max() / 2**19)
        cell = ((vertices - low) / side).astype(np.int64)
        # Su una faccia piana parallela a un asse il segno delle componenti nulle sarebbe casuale.
        facing = (unit(normals) > -0.02) @ np.array([1, 2, 4])
        key = (((cell[:, 0] << 20 | cell[:, 1]) << 20 | cell[:, 2]) << 3) | facing
        _, group, size = np.unique(key, return_inverse=True, return_counts=True)
        vertices = np.column_stack([np.bincount(group, weights=vertices[:, axis]) for axis in range(3)]) / size[:, None]
        normals = np.column_stack([np.bincount(group, weights=normals[:, axis]) for axis in range(3)])
        if shift is not None:
            shift = np.bincount(group, weights=shift) / size
        faces = group[faces]
        a, b, c = faces.T
        faces = drop_duplicates(faces[(a != b) & (b != c) & (c != a)])
    return vertices, unit(normals), faces, shift


class Detail:
    """Mesh a piena risoluzione, da cui si prende la zona attorno a un punto."""

    def __init__(self, folder: Path, name: str):
        # Letti per intero: su Windows un file mappato in memoria non si può riscrivere.
        self.vertices = np.load(folder / f"{name}_vertices.npy")
        self.faces = np.load(folder / f"{name}_faces.npy")
        shift = folder / f"{name}_shift.npy"
        self.shift = np.load(shift) if shift.is_file() else None

    def patch(self, center: np.ndarray, radius: float) -> tuple[float, bytes]:
        """Facce che toccano la sfera data, e il raggio davvero coperto."""
        distance = np.linalg.norm(self.vertices - np.asarray(center, dtype=np.float32), axis=1)
        nearest = distance[self.faces].min(axis=1)
        # Un po' di margine: le facce sul confine servono per le normali.
        chosen = np.flatnonzero(nearest <= radius * 1.05)
        if len(chosen) > PATCH_TRIANGLES:
            order = np.argpartition(nearest[chosen], PATCH_TRIANGLES)
            radius = float(nearest[chosen[order[PATCH_TRIANGLES]]] / 1.05)
            chosen = np.sort(chosen[order[:PATCH_TRIANGLES]])
        if len(chosen) == 0:
            return radius, pack(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3)))
        used, faces = np.unique(self.faces[chosen], return_inverse=True)
        vertices, faces = np.asarray(self.vertices[used], dtype=np.float64), faces.reshape(-1, 3)
        normals = unit(vertex_sum(cross_products(vertices, faces), faces, len(vertices)))
        return radius, pack(vertices, normals, faces, None if self.shift is None else self.shift[used])


def comma(value: float, digits: int) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def spots(info: dict) -> list[dict]:
    """Altri punti da guardare, oltre ai fori passanti."""
    found = [
        {"label": f"Buco nella superficie, perimetro {comma(hole['perimeter_mm'], 1)} mm", "center_mm": hole["center_mm"],
         "radius_mm": hole["perimeter_mm"] / np.pi}
        for hole in info["largest_holes"]
    ] + [
        {"label": f"Buco già chiuso, perimetro {comma(hole['perimeter_mm'], 1)} mm", "center_mm": hole["center_mm"], "axis": hole["axis"],
         "radius_mm": hole["perimeter_mm"] / np.pi / 2}
        for hole in info.get("opened", {"filled": []})["filled"][:MAX_LISTED]
    ]
    if info.get("self_intersecting_faces") and info.get("untangled", {"spots_failed": 1})["spots_failed"]:
        found.append({"label": f"Facce incrociate ({info['self_intersecting_faces']}): un esempio",
                      "center_mm": info["self_intersection_example_mm"], "radius_mm": 0.5})
    return found


def fixed_zones(results: list[dict]) -> list[dict]:
    """Le zone corrette, per la vista del risultato."""
    return [
        {"label": f"Zona {zone['number']}: {fixed_about(zone)}", "center_mm": zone["center_mm"], "axis": zone["axis"], "radius_mm": min(zone["radius_mm"], MAX_ZONE_REACH_MM)}
        for zone in results if zone["done"]
    ]


def fixed_about(zone: dict) -> str:
    before, after = zone["holes_before"], zone["holes_after"]
    parts = [f"fori da {before} a {after}"] if before != after else []
    parts += [f"{comma(zone[key], 1)} mm³ {text}" for key, text in (("added_mm3", "riempiti"), ("removed_mm3", "tolti")) if zone[key] >= 0.05]
    return ", ".join(parts) or "ritocchi minimi"


def save_geometry(folder: Path, name: str, vertices: np.ndarray, faces: np.ndarray, shift: np.ndarray | None = None) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / f"{name}_vertices.npy", vertices.astype(np.float32))
    np.save(folder / f"{name}_faces.npy", faces.astype(np.int32))
    if shift is not None:
        np.save(folder / f"{name}_shift.npy", shift.astype(np.float32))
    (folder / f"{name}_light.bin").write_bytes(pack(*lighten(vertices, faces, shift)))
    return {"name": name, "triangles": len(faces), "low_mm": vertices.min(axis=0).tolist(), "high_mm": vertices.max(axis=0).tolist()}


def save_view(folder: Path, name: str, title: str, mesh: trimesh.Trimesh, info: dict) -> dict:
    """Scrive la geometria di una vista e restituisce la sua descrizione per la pagina."""
    vertices, faces = compact(np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64))
    view = save_geometry(folder, name, vertices, faces)
    holes = [{**for_json(hole), "loop": np.round(hole["loop"], 4).tolist(), "loop_index": hole["loop_index"].tolist()} for hole in info["through_hole_list"]]
    return {
        **view, "title": title,
        "through_holes": info["through_holes"], "unmeasured": info["unmeasured_through_holes"],
        "reliable": info["through_holes_reliable"], "limit_mm": info["through_hole_limit_mm"],
        "holes": holes, "closed": info.get("closed_holes", []), "spots": spots(info),
        "zones": for_json(info.get("seams", {"zones": []})["zones"]), "fixed": fixed_zones(info.get("fixed_seams", [])),
        "zone_results": for_json(info.get("fixed_seams", [])),
    }


def save_shifts(folder: Path, mesh: trimesh.Trimesh, shift: np.ndarray, metrics: dict) -> dict:
    """Vista della spianatura: la mesh spianata, prima della decimazione, colorata secondo gli spostamenti."""
    used, faces = np.unique(mesh.faces, return_inverse=True)
    view = save_geometry(folder, "flatten", np.asarray(mesh.vertices)[used], faces.reshape(-1, 3), shift[used])
    spots = [{"label": f"Spostamento massimo, {comma(metrics['max_mm'], 2)} mm", "center_mm": metrics["max_at_mm"], "axis": metrics["max_normal"], "radius_mm": 1.5}]
    bent = [
        {"label": f"{comma(plane['area_mm2'] / 100, 1)} cm² in cui servono circa {comma(plane['needed_mm'], 2)} mm",
         "center_mm": plane["center_mm"], "axis": plane["normal"], "radius_mm": np.sqrt(plane["area_mm2"]) / 2}
        for plane in metrics["bent_planes"]
    ]
    keys = ("limit_mm", "curves", "planes", "planes_area_ratio", "mean_mm")
    return {**view, "title": "Spianatura", "holes": [], "closed": [], "spots": spots, "bent": bent, "flattening": {key: metrics[key] for key in keys}}


def save_thin(folder: Path, mesh: trimesh.Trimesh, missing: np.ndarray, thickness: dict) -> dict:
    """Vista degli spessori, prima della decimazione: ogni punto è colorato secondo quanto manca al minimo."""
    used, faces = np.unique(mesh.faces, return_inverse=True)
    view = save_geometry(folder, "thin", np.asarray(mesh.vertices)[used], faces.reshape(-1, 3), missing[used])
    zones = thickness["thin_zones"]
    thin = [
        {"label": f"{comma(zone['area_mm2'], 1)} mm² spessi da {comma(zone['thickness_mm'], 2)} mm",
         "center_mm": zone["center_mm"], "axis": zone["axis"], "wall_mm": zone["thickness_mm"], "radius_mm": min(max(0.5, zone["radius_mm"]), MAX_THIN_REACH_MM)}
        for zone in zones
    ]
    about = {"limit_mm": thickness["limit_mm"], "thin_area_ratio": thickness["thin_area_ratio"], "zones": len(zones)}
    return {**view, "title": "Spessori", "holes": [], "closed": [], "spots": [], "thin": thin, "thickness": about}


def save_base(folder: Path, base, metrics: dict) -> dict:
    """Vista della base a quad. La pagina disegna i lati contando che i triangoli i e i + Q formino il quad i."""
    surface = base.triangles()
    view = save_geometry(folder, "quads", np.asarray(surface.vertices), np.asarray(surface.faces))
    spots = [{"label": f"Punto del modello più lontano dalla base, {comma(metrics['max_mm'], 2)} mm", "center_mm": metrics["max_at_mm"], "radius_mm": 3 * metrics["side_mm"]}]
    keys = ("quads", "side_mm", "side_range_mm", "regular_vertices_ratio", "bent_ratio")
    return {**view, "title": "Base a quad", "holes": [], "closed": [], "spots": spots, "base": {key: metrics[key] for key in keys}}


def write_json(path: Path, value) -> None:
    """Scrittura in due tempi: se si interrompe, il file precedente resta intero."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=1, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def save_scene(folder: Path, scene: dict) -> None:
    write_json(folder / "scene.json", scene)


def load_scene(folder: Path) -> dict:
    return json.loads((folder / "scene.json").read_text(encoding="utf-8"))


def applied_choices(view: dict) -> tuple[list, list]:
    """Le scelte sull'originale come contano per la riparazione: se cambiano, il risultato non è più aggiornato."""
    zones = view.get("zones", [])
    # Un foro che l'utente vuole tenere conta anche per le zone attorno.
    holes = ["kept" if zones and hole.get("chosen") and not hole["defect"] else bool(hole["defect"]) for hole in view["holes"]]
    return holes, [zone["choice"] for zone in zones]


def load_view(folder: Path, view: dict) -> tuple[trimesh.Trimesh, list[dict]]:
    """Mesh a piena risoluzione e fori di una vista salvata."""
    vertices, faces = (np.load(folder / f"{view['name']}_{part}.npy") for part in ("vertices", "faces"))
    holes = [{**hole, "loop": np.array(hole["loop"]), "loop_index": np.array(hole["loop_index"], dtype=np.int64)} for hole in view["holes"]]
    return trimesh.Trimesh(vertices, faces, process=False), holes


def save_job(folder: Path, settings: dict, report: dict, frame: dict | None) -> None:
    """Quanto serve per rifare la riparazione senza ripetere la diagnosi."""
    write_json(folder / "job.json", {"settings": settings, "report": for_json(report)})
    parts = {}
    if frame:
        parts = {"outer": np.concatenate(frame["outer"]), "lengths": [len(loop) for loop in frame["outer"]],
                 "component": frame["component"], "face_component": frame["face_component"]}
    np.savez(folder / "frame.npz", **parts)


def load_job(folder: Path) -> tuple[dict, dict, dict | None]:
    job = json.loads((folder / "job.json").read_text(encoding="utf-8"))
    with np.load(folder / "frame.npz") as parts:
        frame = None
        if "outer" in parts:
            frame = {"outer": np.split(parts["outer"], np.cumsum(parts["lengths"])[:-1]),
                     "component": parts["component"], "face_component": parts["face_component"]}
    return job["settings"], job["report"], frame


def save_seams(folder: Path, seams: Seams | None) -> None:
    """Le zone in cui due superfici si toccano a tratti. Descrizioni e scelte stanno nella vista dell'originale."""
    path = folder / "seams.npz"
    path.unlink(missing_ok=True)
    if seams:
        np.savez(path, gap_mm=seams.gap_mm, **{name: getattr(seams, name) for name in SEAM_PARTS})


def load_seams(folder: Path, zones: list[dict]) -> Seams | None:
    path = folder / "seams.npz"
    if not path.is_file():
        return None
    with np.load(path) as parts:
        return Seams(gap_mm=float(parts["gap_mm"]), zones=zones, **{name: parts[name] for name in SEAM_PARTS})


def save_choices(path: Path, size_mm: float, holes: list[dict], zones: list[dict] = ()) -> None:
    """Salva solo le scelte fatte dall'utente: le altre seguono la soglia, o restano automatiche."""
    keys = ("center_mm", "diameter_mm", "defect")
    chosen = [{key: hole[key] for key in keys} for hole in holes if hole.get("chosen")]
    keys = ("center_mm", "radius_mm", "choice")
    write_json(path, {"size_mm": size_mm, "holes": chosen, "zones": [{key: zone[key] for key in keys} for zone in zones if zone["choice"] != "auto"]})


def choose_hole(hole: dict, defect: bool | None) -> None:
    """Registra se un foro è un difetto. None torna alla scelta automatica."""
    hole["chosen"] = defect is not None
    hole["defect"] = hole["small"] if defect is None else bool(defect)


def choose_by_number(folder: Path, choices: list[tuple[str, int, str]]) -> None:
    """Salva le scelte indicate con i numeri delle immagini: ("zone", 13, "split") o ("hole", 37, "keep")."""
    if not (folder / "scene.json").is_file():
        raise MeshcleanError(f"{folder} non contiene una revisione leggibile. Rifalla con --pictures.")
    scene = load_scene(folder)
    original = scene["views"][0]
    places = {"zone": {zone["number"]: zone for zone in original.get("zones", [])}, "hole": dict(enumerate(original["holes"], 1))}
    # Prima si controllano tutte, così un numero sbagliato non lascia le scelte a metà.
    for kind, number, _ in choices:
        if number not in places[kind]:
            name = {"zone": "la zona", "hole": "il foro"}[kind]
            raise MeshcleanError(f"{name} {number} non c'è: in {folder} i numeri arrivano a {max(places[kind], default=0)}.")
    for kind, number, choice in choices:
        if kind == "zone":
            places[kind][number]["choice"] = choice
        else:
            choose_hole(places[kind][number], {"auto": None, "keep": False, "close": True}[choice])
    save_scene_choices(folder, scene)


def save_scene_choices(folder: Path, scene: dict) -> None:
    """Salva le scelte della scena, sia nel loro file sia nella cartella di revisione."""
    original = scene["views"][0]
    save_choices(folder.parent / scene["choices"], scene["size_mm"], original["holes"], original.get("zones", []))
    save_scene(folder, scene)


def load_choices(path: Path, size_mm: float) -> tuple[list[dict], list[dict]]:
    """Le scelte salvate su fori e zone, riportate alla dimensione attuale del modello."""
    if not path.is_file():
        return [], []
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        scale = size_mm / saved["size_mm"]
        holes = [
            {"center_mm": [scale * x for x in hole["center_mm"]], "diameter_mm": scale * hole["diameter_mm"], "defect": bool(hole["defect"])}
            for hole in saved["holes"]
        ]
        zones = [
            {"center_mm": [scale * x for x in zone["center_mm"]], "radius_mm": scale * zone["radius_mm"], "choice": CHOICES[CHOICES.index(zone["choice"])]}
            for zone in saved.get("zones", [])  # manca nei file delle versioni precedenti
        ]
        return holes, zones
    except (ValueError, KeyError, TypeError) as exc:
        raise MeshcleanError(f"{path} è danneggiato. Cancellalo per ripartire dalle scelte automatiche.") from exc


def mark_choices(holes: list[dict]) -> int:
    """Segna i fori che seguono una scelta salvata. Restituisce quanti sono."""
    chosen = [hole for hole in holes if hole.pop("known", None) is not None]
    for hole in chosen:
        hole["chosen"] = True
    return len(chosen)


def mark_zone_choices(zones: list[dict], known: list[dict]) -> int:
    """Riporta le scelte salvate sulle zone di adesso, ognuna su quella più vicina. Restituisce quante ne ritrova."""
    pairs = sorted(
        (np.linalg.norm(np.subtract(zone["center_mm"], old["center_mm"])), index, place)
        for index, old in enumerate(known) for place, zone in enumerate(zones)
    )
    found = {}
    for away, index, place in pairs:
        if index not in found and place not in found.values() and away <= max(known[index]["radius_mm"], zones[place]["radius_mm"]):
            found[index] = place
            zones[place]["choice"] = known[index]["choice"]
    return len(found)
