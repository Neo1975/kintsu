"""Immagini del modello senza scheda video: viste ombreggiate con raggi paralleli e sezioni piane."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter, minimum_filter

from .seam import Solid

SHARP = 2  # raggi per pixel, su ogni lato
# Salto di profondità, in pixel, che si disegna come un contorno: fa vedere fessure e pezzi staccati.
EDGE = 8
BACKGROUND = np.array([0.89, 0.92, 0.95])
MATERIAL = np.array([0.80, 0.82, 0.86])
INSIDE = np.array([0.95, 0.62, 0.25])  # interno del materiale, dove la vista lo taglia


def unit(vector) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64)
    return vector / max(np.linalg.norm(vector), np.finfo(float).tiny)


@dataclass
class View:
    """Da dove si guarda: verso toward sta l'osservatore, l'alto del modello resta in alto."""

    center: np.ndarray
    toward: np.ndarray
    width_mm: float
    size: tuple[int, int]
    # Se c'è, si toglie tutto ciò che sta davanti al centro oltre questa distanza.
    near_mm: float | None = None

    def __post_init__(self):
        self.center, self.toward = np.asarray(self.center, dtype=np.float64), unit(self.toward)
        # Dall'alto e dal basso "in alto" non vuol dire nulla: si usa l'asse Y.
        above = np.array([0.0, 0, 1]) if abs(self.toward[2]) < 0.95 else np.array([0.0, 1, 0])
        self.right = unit(np.cross(above, self.toward))
        self.up = np.cross(self.toward, self.right)

    @property
    def pixel_mm(self) -> float:
        return self.width_mm / self.size[0]

    def project(self, points: np.ndarray) -> np.ndarray:
        """Posizione dei punti nell'immagine, in pixel dall'angolo in alto a sinistra."""
        off = np.asarray(points, dtype=np.float64) - self.center
        return np.column_stack([off @ self.right, -(off @ self.up)]) / self.pixel_mm + np.array(self.size) / 2


class Look:
    """Ciò che si vede da una vista. I raggi si tirano una volta sola, poi si può colorare in più modi."""

    def __init__(self, solid: Solid, view: View):
        self.view = view
        self.wide, self.high = (SHARP * side for side in view.size)
        step = view.pixel_mm / SHARP
        x, y = np.meshgrid((np.arange(self.wide) + 0.5 - self.wide / 2) * step, (self.high / 2 - np.arange(self.high) - 0.5) * step)
        # Senza taglio si parte da fuori del modello.
        start = np.ptp(solid.vertices, axis=0).sum() + np.linalg.norm(view.center - solid.vertices[0]) if view.near_mm is None else view.near_mm
        origins = view.center + x.reshape(-1, 1) * view.right + y.reshape(-1, 1) * view.up + start * view.toward
        face, depth = solid.cast(origins, np.tile(-view.toward, (len(origins), 1)))
        self.seen = np.flatnonzero(face >= 0)
        self.points = origins[self.seen] - depth[self.seen, None] * view.toward
        self.normals = solid.normals[face[self.seen]]
        level = np.full(len(origins), -1e3 * view.pixel_mm - depth[self.seen].max(initial=0))
        level[self.seen] = -depth[self.seen]
        level = level.reshape(self.high, self.wide)
        self.lines = (maximum_filter(level, 3) - minimum_filter(level, 3) > EDGE * view.pixel_mm).ravel()

    def shade(self, paint: Callable | None = None, relief: float = 1.0) -> Image.Image:
        """Vista ombreggiata. paint riceve i punti visibili e restituisce un colore e quanto pesa per ognuno.

        relief moltiplica le pendenze viste di fronte, solo per la luce: un'incisione bassa diventa leggibile.
        """
        view, seen, normals = self.view, self.seen, self.normals
        cut = normals @ view.toward < 0  # il raggio è partito dal materiale e ne esce
        base = np.where(cut[:, None], INSIDE, MATERIAL)
        if paint and len(seen):
            # Un punto per pixel basta: gli altri raggi prendono lo stesso colore.
            row, column = np.divmod(seen, self.wide)
            lead = np.flatnonzero((row % SHARP == 0) & (column % SHARP == 0))
            color, weight = paint(self.points[lead])
            spread = np.zeros((*view.size[::-1], 4))
            spread[row[lead] // SHARP, column[lead] // SHARP] = np.column_stack([color * weight[:, None], weight])
            found = spread[row // SHARP, column // SHARP]
            base = np.where(cut[:, None], base, base * (1 - found[:, 3:]) + found[:, :3])
        # Una luce dall'alto a sinistra e una più debole da destra.
        if relief != 1:
            ahead = np.outer(normals @ view.toward, view.toward)
            normals = ahead + relief * (normals - ahead)
            normals /= np.linalg.norm(normals, axis=1)[:, None]
        lamps = unit(0.6 * view.toward + 0.7 * view.up - 0.6 * view.right), unit(0.5 * view.toward + 0.9 * view.right)
        light = np.where(cut, 0.95, 0.4 + 0.52 * np.clip(normals @ lamps[0], 0, 1) + 0.22 * np.clip(normals @ lamps[1], 0, 1))
        image = np.tile(BACKGROUND, (self.wide * self.high, 1))
        image[seen] = np.clip(base * light[:, None], 0, 1)
        image[self.lines] *= 0.45
        return picture(image.reshape(self.high, self.wide, 3), view.size)


def picture(colors: np.ndarray, size: tuple[int, int]) -> Image.Image:
    return Image.fromarray((np.clip(colors, 0, 1) * 255).astype(np.uint8)).resize(size, Image.Resampling.LANCZOS)


def section(solid: Solid, view: View) -> np.ndarray:
    """Quali pixel, SHARP per lato, stanno nel materiale sul piano che passa per il centro della vista e la guarda di fronte."""
    wide, high = (SHARP * side for side in view.size)
    above = (solid.vertices - view.center) @ view.toward >= 0
    corner = above[solid.faces]
    crossed = np.flatnonzero(corner.any(axis=1) & ~corner.all(axis=1))
    faces, corner = solid.faces[crossed], corner[crossed]
    # Il vertice solo dalla sua parte va per primo: i due lati che ne partono attraversano il piano.
    alone = np.where(corner.sum(axis=1) == 1, corner.argmax(axis=1), corner.argmin(axis=1))
    tip, second, third = (solid.vertices[faces[np.arange(len(faces)), (alone + turn) % 3]] for turn in range(3))
    height = [(point - view.center) @ view.toward for point in (tip, second, third)]
    ends = [SHARP * view.project(tip + (height[0] / (height[0] - other))[:, None] * (point - tip)) - 0.5 for point, other in ((second, height[1]), (third, height[2]))]
    turn = np.where(corner[np.arange(len(faces)), alone], 1, -1)
    # In ogni riga si contano le pareti attraversate da sinistra, con il loro verso: dove il conto non è zero c'è materiale.
    low, top = (pick(ends[0][:, 1], ends[1][:, 1]) for pick in (np.minimum, np.maximum))
    first, last = (np.clip(np.ceil(edge), 0, high).astype(np.int64) for edge in (low, top))
    count = last - first
    which = np.repeat(np.arange(len(faces)), count)
    row = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count) + first[which]
    a, b = ends[0][which], ends[1][which]
    column = np.clip(np.ceil(a[:, 0] + (row - a[:, 1]) / (b[:, 1] - a[:, 1]) * (b[:, 0] - a[:, 0])), 0, wide).astype(np.int64)
    sign = turn[which] * np.where(b[:, 1] > a[:, 1], 1, -1)
    walls = np.bincount(row * (wide + 1) + column, weights=sign, minlength=high * (wide + 1)).reshape(high, wide + 1)
    return np.cumsum(walls, axis=1)[:, :wide].round() != 0
