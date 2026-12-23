"""Lettura di GLB/glTF, normalizzazione e scrittura STL."""

from pathlib import Path

import numpy as np
import trimesh

from .errors import MeshcleanError

# Distanza di saldatura, come frazione della diagonale.
WELD_TOLERANCE = 1e-6


def load_glb(path: Path) -> trimesh.Trimesh:
    """Legge la scena, applica le trasformazioni e unisce i nodi."""
    path = Path(path)
    if path.suffix.lower() not in (".glb", ".gltf"):
        raise MeshcleanError(f"Formato non gestito dal prototipo: {path.suffix or path.name}. Serve un GLB o glTF.")
    if not path.is_file():
        raise MeshcleanError(f"File non trovato: {path}")
    try:
        scene = trimesh.load_scene(path, process=False)
        mesh = scene.to_mesh()
    except Exception as exc:
        raise MeshcleanError(f"Lettura di {path.name} non riuscita: {type(exc).__name__}: {exc}") from exc
    if len(mesh.faces) == 0:
        raise MeshcleanError(f"{path.name} non contiene triangoli.")
    if not np.isfinite(mesh.vertices).all():
        raise MeshcleanError(f"{path.name} contiene coordinate non valide.")
    # Solo geometria: UV, colori e texture non servono.
    return trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)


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


def normalize(mesh: trimesh.Trimesh, size_mm: float) -> tuple[trimesh.Trimesh, dict]:
    """Salda, porta Z verso l'alto, scala in mm e appoggia il modello sul piano Z = 0."""
    vertices, faces = weld(np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces))
    # glTF ha Y verso l'alto: rotazione di +90 gradi attorno a X.
    vertices = np.column_stack([vertices[:, 0], -vertices[:, 2], vertices[:, 1]])
    used = vertices[np.unique(faces)]
    low, high = used.min(axis=0), used.max(axis=0)
    scale = size_mm / (high - low).max()
    origin = np.array([(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2]])
    metrics = {"vertices_before_weld": len(mesh.vertices), "vertices_after_weld": len(vertices), "scale": float(scale)}
    return trimesh.Trimesh((vertices - origin) * scale, faces, process=False), metrics


def save_stl(mesh: trimesh.Trimesh, path: Path) -> None:
    """Scrive un STL binario."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(path, file_type="stl")
