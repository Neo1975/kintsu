"""Lettura dei file, normalizzazione e scrittura di STL e 3MF."""

from pathlib import Path

import numpy as np
import trimesh

from .errors import MeshcleanError
from .orient import orient
from .threemf import save_3mf
from .topology import compact

# Distanza di saldatura, come frazione della diagonale.
WELD_TOLERANCE = 1e-6


# Formati letti e asse verso l'alto più comune. Solo il glTF lo prescrive.
UP_AXIS = {".glb": "y", ".gltf": "y", ".obj": "y", ".stl": "z", ".ply": "z"}


def load(path: Path) -> trimesh.Trimesh:
    """Legge il file, applica le trasformazioni della scena e unisce i nodi."""
    path = Path(path)
    if path.suffix.lower() not in UP_AXIS:
        raise MeshcleanError(f"Formato non gestito: {path.suffix or path.name}. Servono GLB, glTF, OBJ, STL o PLY.")
    if not path.is_file():
        raise MeshcleanError(f"File non trovato: {path}")
    try:
        # Senza questo trimesh cercherebbe anche i file dei materiali e le texture.
        options = {"skip_materials": True} if path.suffix.lower() == ".obj" else {}
        scene = trimesh.load_scene(path, process=False, **options)
        meshes = [part for part in scene.dump() if isinstance(part, trimesh.Trimesh) and len(part.faces)]
    except Exception as exc:
        raise MeshcleanError(f"Lettura di {path.name} non riuscita: {type(exc).__name__}: {exc}") from exc
    if not meshes:
        raise MeshcleanError(f"{path.name} non contiene triangoli.")
    # Solo geometria: UV, colori e texture non servono.
    starts = np.cumsum([0] + [len(part.vertices) for part in meshes])
    vertices = np.concatenate([np.asarray(part.vertices) for part in meshes])
    faces = np.concatenate([np.asarray(part.faces) + start for part, start in zip(meshes, starts)])
    if not np.isfinite(vertices).all():
        raise MeshcleanError(f"{path.name} contiene coordinate non valide.")
    return trimesh.Trimesh(vertices, faces, process=False)


def weld(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Salda i vertici coincidenti ed elimina le facce che collassano."""
    diagonal = np.linalg.norm(np.ptp(vertices, axis=0))
    if diagonal == 0:
        raise MeshcleanError("La mesh ha dimensione nulla.")
    keys = np.round((vertices - vertices.min(axis=0)) / (diagonal * WELD_TOLERANCE)).astype(np.int64)
    # Le tre coordinate stanno in 21 bit ciascuna: una chiave intera è molto più veloce da ordinare.
    packed = (keys[:, 0] << 42) | (keys[:, 1] << 21) | keys[:, 2]
    _, first, inverse = np.unique(packed, return_index=True, return_inverse=True)
    faces = inverse[faces]
    a, b, c = faces.T
    faces = faces[(a != b) & (b != c) & (c != a)]
    if len(faces) == 0:
        raise MeshcleanError("La mesh non contiene triangoli validi.")
    return vertices[first], faces


def drop_duplicates(faces: np.ndarray) -> np.ndarray:
    """Tiene una sola faccia per ogni terna di vertici, qualunque sia il verso."""
    low, middle, high = np.sort(faces, axis=1).T
    order = np.lexsort((high, middle, low))
    low, middle, high = low[order], middle[order], high[order]
    repeated = (np.diff(low) == 0) & (np.diff(middle) == 0) & (np.diff(high) == 0)
    if not repeated.any():
        return faces
    keep = np.ones(len(faces), dtype=bool)
    keep[order[1:][repeated]] = False
    return faces[keep]


def normalize(mesh: trimesh.Trimesh, size_mm: float, up: str = "y") -> tuple[trimesh.Trimesh, dict]:
    """Salda, pulisce, orienta, porta Z verso l'alto, scala in mm e appoggia sul piano Z = 0."""
    vertices, faces = compact(np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64))
    before = len(vertices), len(faces)
    vertices, faces = weld(vertices, faces)
    welded = len(vertices), len(faces)
    faces = drop_duplicates(faces)
    vertices, faces = compact(vertices, faces)
    faces, orientation = orient(vertices, faces)
    if up == "y":  # rotazione di +90 gradi attorno a X
        vertices = np.column_stack([vertices[:, 0], -vertices[:, 2], vertices[:, 1]])
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    scale = size_mm / (high - low).max()
    origin = np.array([(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2]])
    metrics = {
        "up_axis": up,
        "scale": float(scale),
        "vertices_before_weld": before[0],
        "vertices_after_weld": welded[0],
        "collapsed_faces_removed": before[1] - welded[1],
        "duplicate_faces_removed": welded[1] - len(faces),
        "flipped_faces": orientation["flipped_faces"],
    }
    # Precisione dell'STL: così i controlli valgono anche per il file scritto.
    return trimesh.Trimesh(((vertices - origin) * scale).astype(np.float32), faces, process=False), metrics


def save_mesh(mesh: trimesh.Trimesh, path: Path) -> None:
    """Scrive un STL binario o un 3MF, secondo l'estensione."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".3mf":
        save_3mf(mesh, path)
    else:
        mesh.export(path, file_type="stl")


def shift_colors(shift: np.ndarray, full_mm: float) -> np.ndarray:
    """Colori RGB: rosso dove si è aggiunto materiale, blu dove si è tolto, pieni da full_mm in su."""
    level = np.clip(shift / full_mm, -1, 1)[:, None]
    neutral, more, less = np.array([225, 225, 225]), np.array([196, 32, 32]), np.array([32, 72, 200])
    return np.round(neutral + np.abs(level) * (np.where(level > 0, more, less) - neutral)).astype(np.uint8)


def save_colored_ply(mesh: trimesh.Trimesh, shift: np.ndarray, full_mm: float, path: Path) -> None:
    """Scrive un PLY binario con la mappa a colori degli spostamenti."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    trimesh.Trimesh(mesh.vertices, mesh.faces, vertex_colors=shift_colors(shift, full_mm), process=False).export(path)
