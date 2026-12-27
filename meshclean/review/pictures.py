"""Immagini delle zone, dei fori e dei dettagli da controllare, dalla cartella della pagina di revisione.

Servono a decidere senza aprire la pagina: a chi guarda, o a Claude. Qui non si cambia nulla del modello né delle scelte.
"""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_opening, distance_transform_edt, median_filter, zoom
from scipy.spatial import cKDTree

from meshclean.core.deviation import sample
from meshclean.core.errors import MeshcleanError
from meshclean.core.holes import match_by_place
from meshclean.core.render import SHARP, Look, View, picture, section, unit
from meshclean.core.seam import Seams, Solid

from . import data

TILE = (500, 390)
HOLE_TILE = (372, 300)
PLACE = (112, 100)  # riquadro con il modello intero, dentro quello di un foro
HOLE_GRID = (4, 3)  # colonne e righe di una tavola di fori
MAX_HOLE_SHEETS = 10
SPACE = 8
# Larghezza del riquadro da vicino, in vuoti minimi.
CLOSE = (12, 30)
SLICE = 16  # larghezza della sezione, in vuoti minimi
AROUND = 2.5  # fin dove si cercano i cambiamenti di una zona, in vuoti minimi
HOLE_WIDTH = 5  # larghezza del riquadro di un foro, in diametri
MIN_HOLE_WIDTH_MM = 3
DIRECTIONS = 150
SAMPLES = 250
# Sotto questa quota di punti visibili da fuori si taglia via ciò che sta davanti.
MIN_SEEN = 0.1
MIN_BLOCKED = 0.05  # parte della zona ferma attorno ai fori da tenere che merita di essere detta
# Dettagli: lato delle caselle in cui si cerca dove la superficie è cambiata di più, e larghezza del riquadro, in lati massimi del modello.
DETAIL_CELL = 1 / 30
DETAIL_WIDTH = 1 / 7
# Quanti punti per ognuno dei due motivi: disegni persi, poi superfici sfaccettate.
DETAIL_PLACES = {"lost": 2, "turned": 1}
MIN_DETAIL_SAMPLES = 20
MIN_TURN = 2.0  # sotto questi gradi in media non c'è nulla da vedere
# Variazione delle normali, in gradi, sotto la quale un disegno è appena accennato: conta meno.
FAINT = 8.0
# La profondità di un disegno si misura dalla superficie attorno: la mediana in un quadrato largo tanto, in larghezze del riquadro.
RELIEF_AROUND = 0.25
RELIEF_STEP = 4  # la mediana si calcola su un pixel ogni tanti
RELIEF_RANGE_MM = (0.05, 0.5)  # profondità minima e massima per il colore pieno
RED, BLUE, YELLOW, GOLD, INK = (np.array(color) / 255 for color in ((205, 30, 25), (30, 90, 215), (255, 205, 60), (245, 170, 0), (30, 40, 55)))


@dataclass
class Changes:
    """Che cosa è cambiato tra l'originale e il risultato."""

    before: Solid
    after: Solid
    # Scostamenti fino a qui vengono dalla riduzione delle facce o dalla spianatura: non si colorano.
    ignored_mm: float
    full_mm: float  # da qui in su il colore è pieno

    def __post_init__(self):
        corners = self.after.vertices[self.after.faces]
        middle = corners.mean(axis=1)
        strength = self.strength(middle)
        moved = np.flatnonzero(strength)
        self.points, self.normals = middle[moved], self.after.normals[moved]
        areas = np.linalg.norm(np.cross(corners[moved, 1] - corners[moved, 0], corners[moved, 2] - corners[moved, 0]), axis=1) / 2
        self.weights = areas * strength[moved]

    def strength(self, points: np.ndarray) -> np.ndarray:
        """Quanto conta lo scostamento dall'originale, da 0 a 1."""
        return np.clip((self.before.distance(points) - self.ignored_mm) / (self.full_mm - self.ignored_mm), 0, 1)

    def paint(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Rosso dove c'è materiale in più, blu dove ce n'è in meno."""
        weight = self.strength(points)
        color = np.tile(RED, (len(points), 1))
        moved = np.flatnonzero(weight > 0)
        color[moved[self.before.inside(points[moved])]] = BLUE
        return color, 0.85 * weight


def directions() -> np.ndarray:
    turn = np.arange(DIRECTIONS) + 0.5
    height, angle = 1 - 2 * turn / DIRECTIONS, np.pi * (1 + 5**0.5) * turn
    return np.column_stack([np.sqrt(1 - height**2) * np.cos(angle), np.sqrt(1 - height**2) * np.sin(angle), height])


def pick(count: int, most: int, weights: np.ndarray | None = None) -> np.ndarray:
    """Una scelta di posti, sempre la stessa a parità di dati. Con i pesi preferisce i più pesanti."""
    if count <= most:
        return np.arange(count)
    if weights is None:
        return np.linspace(0, count - 1, most).astype(np.int64)
    reached = np.cumsum(weights)
    return np.unique(np.searchsorted(reached, (np.arange(most) + 0.5) / most * reached[-1]))


def visible(solid: Solid, points: np.ndarray, looks: np.ndarray) -> np.ndarray:
    """Per ogni punto e direzione dice se da lì il punto si vede da fuori."""
    lift = 1e-4 * np.ptp(solid.vertices, axis=0).max()
    starts = np.repeat(points, len(looks), axis=0) + lift * np.tile(looks, (len(points), 1))
    return (solid.cast(starts, np.tile(looks, (len(points), 1)))[0] < 0).reshape(len(points), len(looks))


def best_sides(solid: Solid, points: np.ndarray, normals: np.ndarray | None = None, likes: np.ndarray | None = None) -> tuple[list[np.ndarray], float]:
    """Le due direzioni diverse da cui i punti si vedono meglio, e che quota se ne vede dalla prima.

    Con le normali contano di più le superfici guardate di fronte, con likes le direzioni vicine a quella.
    """
    looks = directions()
    if likes is not None:
        looks = np.concatenate([[likes, -likes], looks])
    seen = visible(solid, points, looks)
    score = seen.astype(np.float64)
    if normals is not None:
        score *= np.clip(normals @ looks.T, 0, 1)
    score = score.mean(axis=0) + 1e-3 * seen.mean(axis=0)
    if likes is not None:
        score *= 0.2 + (looks @ likes) ** 4
    else:
        # Tra direzioni simili si preferisce quella in mezzo alle altre buone, e un poco quelle dall'alto.
        score = np.maximum(looks @ looks.T - 0.8, 0) @ score * (1 + 0.1 * looks[:, 2])
    first = int(score.argmax())
    second = int(np.where(looks @ looks[first] < 0.6, score, -1).argmax())
    return [looks[first], looks[second]], float(seen[:, first].mean())


def crowded(points: np.ndarray, weights: np.ndarray, radius: float) -> np.ndarray:
    """Il punto con più peso attorno."""
    some = pick(len(points), 2000, weights)
    near = cKDTree(points[some])
    totals = [weights[some][near.query_ball_point(point, radius)].sum() for point in points[some]]
    return points[some[int(np.argmax(totals))]]


def whole_view(solid: Solid, toward: np.ndarray, size: tuple[int, int]) -> View:
    """La vista più stretta che contiene tutto il modello."""
    low, high = solid.vertices.min(axis=0), solid.vertices.max(axis=0)
    view = View((low + high) / 2, toward, 1, size)
    reach = np.abs(view.project(solid.vertices[pick(len(solid.vertices), 50_000)]) - np.array(size) / 2)
    # Con una larghezza di 1 mm, project dà le distanze in pixel per mm: quello che serve è il rapporto più grande.
    return replace(view, width_mm=float((2.1 * reach / np.array(size)).max()))


# --- disegno ------------------------------------------------------------------------------


def font(size: int):
    return ImageFont.load_default(size)


def ink(color: np.ndarray) -> tuple[int, ...]:
    return tuple(int(255 * part) for part in color)


def label(image: Image.Image, text: str, size: int = 17) -> Image.Image:
    """Scrive in alto a sinistra. Il carattere incluso in Pillow non ha le lettere accentate."""
    draw, letters = ImageDraw.Draw(image), font(size)
    draw.rectangle((0, 0, draw.textlength(text, font=letters) + 14, size + 9), fill="white")
    draw.text((7, 3), text, fill=ink(INK), font=letters)
    return image


def ruler(image: Image.Image, view: View) -> Image.Image:
    """Un righello in basso a destra, con una misura tonda."""
    room = view.width_mm / 4
    step = 10 ** np.floor(np.log10(room))
    length = step * max(part for part in (1, 2, 5) if part * step <= room)
    draw, text, letters = ImageDraw.Draw(image), f"{length:g} mm".replace(".", ","), font(14)
    right, base = image.width - 12, image.height - 12
    left = right - length / view.pixel_mm
    wide = max(right - left, draw.textlength(text, font=letters))
    draw.rectangle((right - wide - 6, base - 24, image.width, image.height), fill="white")
    draw.line((left, base, right, base), fill=ink(INK), width=3)
    draw.text((right - wide, base - 21), text, fill=ink(INK), font=letters)
    return image


def frame(image: Image.Image, view: View, inner: View) -> Image.Image:
    """Segna dove sta il riquadro di un'altra vista."""
    x, y = view.project(inner.center[None])[0]
    half = np.maximum(np.array(inner.size) * inner.pixel_mm / view.pixel_mm / 2, 9)
    ImageDraw.Draw(image).rectangle((x - half[0], y - half[1], x + half[0], y + half[1]), outline=ink(RED), width=3)
    return image


def cut_line(image: Image.Image, view: View, center: np.ndarray, across: np.ndarray, width_mm: float) -> Image.Image:
    """Segna dove passa la sezione."""
    ends = view.project(center + np.outer([-0.5, 0.5], across) * width_mm)
    draw = ImageDraw.Draw(image)
    for part in np.linspace(0, 1, 12, endpoint=False):
        a, b = (ends[0] + (ends[1] - ends[0]) * at for at in (part, part + 0.045))
        draw.line((*a, *b), fill=ink(BLUE), width=3)
    return image


def sheet(title: str, rows: list[list[Image.Image]]) -> Image.Image:
    top, letters = 40, font(20)
    width = max(sum(image.width + SPACE for image in row) for row in rows) + SPACE
    width = max(width, int(ImageDraw.Draw(rows[0][0]).textlength(title, font=letters)) + 3 * SPACE)
    whole = Image.new("RGB", (width, top + sum(max(image.height for image in row) + SPACE for row in rows)), "white")
    ImageDraw.Draw(whole).text((SPACE + 2, 8), title, fill=ink(INK), font=letters)
    y = top
    for row in rows:
        x = SPACE
        for image in row:
            whole.paste(image, (x, y))
            x += image.width + SPACE
        y += max(image.height for image in row) + SPACE
    return whole


def number(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


# --- zone ---------------------------------------------------------------------------------


@dataclass
class Book:
    """Quanto serve per disegnare: l'originale, il risultato se c'è, e le zone."""

    before: Solid
    changes: Changes | None
    seams: Seams | None
    gap_mm: float

    @property
    def after(self) -> Solid:
        return self.changes.after if self.changes else self.before

    def slices(self, center: np.ndarray, across: np.ndarray, toward: np.ndarray) -> list[Image.Image]:
        """La stessa sezione prima e dopo. In alto c'è l'esterno."""
        width = SLICE * self.gap_mm
        view = View(center, np.cross(across, toward), width, TILE)
        # La sezione tiene in alto l'osservatore, non l'alto del modello.
        view.right, view.up = across, toward
        masks = [section(self.before, view)] + ([section(self.changes.after, view)] if self.changes else [])
        images = []
        for mask in masks:
            colors = np.where(mask[:, :, None], np.array([0.62, 0.66, 0.72]), 1.0)
            if mask is not masks[0]:
                # Le striscioline sottili vengono dalla riduzione delle facce.
                radius = int(np.ceil(self.changes.ignored_mm / view.pixel_mm * SHARP))
                thick = np.hypot(*np.mgrid[-radius:radius + 1, -radius:radius + 1]) <= radius + 0.5
                for part, color in ((mask & ~masks[0], RED), (masks[0] & ~mask, 0.5 + 0.5 * BLUE)):
                    colors[binary_opening(part, thick)] = color
            images.append(ruler(picture(colors, TILE), view))
        return images


def zone_picture(book: Book, index: int, zone: dict, result: dict | None) -> Image.Image:
    """Tutto quello che serve per decidere una zona, in un'immagine sola."""
    nodes = np.flatnonzero(book.seams.zone == index)
    points, across = book.seams.points[nodes], book.seams.normals[nodes]
    near = cKDTree(points)
    done = bool(result and result["done"] and book.changes)
    normals = None
    if done:
        reach = near.query(book.changes.points, distance_upper_bound=AROUND * book.gap_mm)[0]
        mine = np.isfinite(reach)
        done = bool(mine.any())
    if done:
        spots, weights, normals = book.changes.points[mine], book.changes.weights[mine], book.changes.normals[mine]
    else:
        # Dove non è cambiato nulla interessano i nodi che la scelta automatica avrebbe cambiato, o il bordo tra pieno e vuoto.
        solid = book.seams.solid[nodes]
        edge = (book.seams.options[0][nodes] != solid) | (~solid & (book.seams.gap[nodes] < book.gap_mm))
        spots = points[edge] if edge.any() else points
        weights = np.ones(len(spots))
    some = pick(len(spots), SAMPLES, weights)
    sides, share = best_sides(book.after, spots[some], None if normals is None else normals[some])
    toward = sides[0]
    # Da vicino si va dove c'è più da vedere, tra i punti che da lì si vedono.
    shown = visible(book.after, spots[some], toward[None])[:, 0]
    if normals is not None:
        shown &= normals[some] @ toward > 0.1
    chosen = some[shown] if shown.any() else some
    spread = 2.5 * np.percentile(np.linalg.norm(spots - np.median(spots, axis=0), axis=1), 90)
    close_mm = float(np.clip(spread, *(np.array(CLOSE) * book.gap_mm)))
    center = crowded(spots[chosen], weights[chosen], close_mm / 4)
    hidden = {"near_mm": book.gap_mm} if share < MIN_SEEN else {}
    close = View(center, toward, close_mm, TILE, **hidden)
    middle = (points.min(axis=0) + points.max(axis=0)) / 2
    wide = View(middle, toward, max(1.5 * close_mm, 2.4 * float(np.percentile(np.linalg.norm(points - middle, axis=1), 95))), TILE)
    whole = whole_view(book.before, toward, TILE)

    def mark(where: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        far = near.query(where, distance_upper_bound=1.5 * book.gap_mm)[0]
        return np.tile(YELLOW, (len(where), 1)), 0.8 * np.isfinite(far)

    # La sezione attraversa la fessura: parte dalla direzione tra le due superfici, vista di taglio.
    gap_way = across[near.query(center)[1]]
    gap_way = gap_way - (gap_way @ toward) * toward
    gap_way = unit(gap_way) if np.linalg.norm(gap_way) > 0.3 else close.right
    gap_way = gap_way if gap_way @ close.right >= 0 else -gap_way
    slices = book.slices(center, gap_way, toward)
    slice_mm = SLICE * book.gap_mm

    looks = {}

    def tile(solid: Solid, view: View, text: str, paint=None) -> Image.Image:
        key = id(solid), id(view)
        looks[key] = look = looks.get(key) or Look(solid, view)
        return label(ruler(look.shade(paint), view), text)

    place = frame(tile(book.before, whole, "Dove si trova", mark), whole, wide)
    zoomed = frame(tile(book.before, wide, "In giallo la zona", mark), wide, close)
    first = cut_line(tile(book.before, close, "Da vicino, prima" if done else "Da vicino"), close, center, gap_way, slice_mm)
    if hidden:
        first = label(first, "Da vicino, tagliato (arancio = pieno): da fuori si vede poco")
    other = replace(close, toward=sides[1], near_mm=None)
    if done:
        def paint(where: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            # Solo attorno alla zona: più lontano gli scostamenti hanno altre cause.
            color, weight = book.changes.paint(where)
            return color, weight * np.isfinite(near.query(where, distance_upper_bound=AROUND * book.gap_mm)[0])

        rows = [
            [place, zoomed, tile(book.after, wide, "Dopo: rosso aggiunto, blu tolto", paint)],
            [first, tile(book.after, close, "Da vicino, dopo"), tile(book.after, close, "Dopo: rosso aggiunto, blu tolto", paint)],
            [label(slices[0], "Sezione sul tratteggio, prima"), label(slices[1], "Sezione, dopo"), tile(book.after, other, "Da un altro lato, dopo", paint)],
        ]
    else:
        rows = [[place, zoomed, first], [label(slices[0], "Sezione sul tratteggio"), tile(book.before, other, "Da un altro lato"), tile(book.before, other, "Da un altro lato, in giallo la zona", mark)]]
    return sheet(zone_title(zone, result), rows)


def zone_title(zone: dict, result: dict | None) -> str:
    parts = [f"Zona {zone['number']}"]
    if zone["choice"] != "auto":
        parts.append("scelta: " + {"keep": "lascia com'era", "join": "unisci", "split": "separa"}[zone["choice"]])
    if result and result["done"]:
        parts.append(f"fori attorno da {result['holes_before']} a {result['holes_after']}")
        parts.append(f"aggiunti {number(result['added_mm3'], 2)} mm3, tolti {number(result['removed_mm3'], 2)}")
    else:
        parts.append(f"fori attorno: {zone['holes']}")
        if result:
            parts.append("lasciata com'era")
    if result and result.get("blocked", 0) > MIN_BLOCKED:
        parts.append(f"ferma per il {result['blocked']:.0%} attorno ai fori da tenere")
    if zone["choice"] == "auto" and zone["held"]:
        parts.append("per separarla si taglierebbero troppi attacchi")
    return "  |  ".join(parts)


# --- fori ---------------------------------------------------------------------------------


def hole_tile(solid: Solid, hole: dict, text: str, color: np.ndarray) -> Image.Image:
    """Il foro visto lungo il suo asse, con il suo punto più stretto segnato."""
    loop = np.asarray(hole["loop"], dtype=np.float64)
    sides, share = best_sides(solid, loop[pick(len(loop), 40)], likes=unit(hole["axis"]))
    # Un foro grande si inquadra al massimo con tutto il modello.
    width = max(min(HOLE_WIDTH * hole["diameter_mm"], 1.3 * np.ptp(solid.vertices, axis=0).max()), MIN_HOLE_WIDTH_MM)
    view = View(hole["center_mm"], sides[0], width, HOLE_TILE, near_mm=0.3 * hole["diameter_mm"] if share < 0.3 else None)
    image = Look(solid, view).shade()
    path = [tuple(point) for point in view.project(np.concatenate([loop, loop[:1]]))]
    ImageDraw.Draw(image).line(path, fill=ink(color), width=3)
    # In basso a sinistra il modello intero dallo stesso lato: da vicino non si capisce dove si è.
    whole = whole_view(solid, sides[0], PLACE)
    place = Look(solid, whole).shade()
    x, y = whole.project(np.asarray(hole["center_mm"], dtype=np.float64)[None])[0]
    draw = ImageDraw.Draw(place)
    draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=ink(RED), outline="white", width=1)
    draw.rectangle((0, 0, PLACE[0] - 1, PLACE[1] - 1), outline="white", width=2)
    image.paste(place, (0, HOLE_TILE[1] - PLACE[1]))
    return label(ruler(image, view), text, 15)


def hole_fates(holes: list[dict], view: dict | None) -> list[str]:
    """Che fine ha fatto ogni foro: ancora aperto, chiuso, o sparito con la correzione di una zona."""
    if view is None:
        return ["open"] * len(holes)
    left = [{**hole, "known": None, "fate": fate} for fate, group in (("closed", view["closed"]), ("open", view["holes"])) for hole in group]
    match_by_place(left, holes)
    fates = {hole["known"]: hole["fate"] for hole in left}
    return [fates.get(index, "gone") for index in range(len(holes))]


# --- dettagli -----------------------------------------------------------------------------


def middle_of(points: np.ndarray, weights: np.ndarray, center: np.ndarray, reach: float) -> np.ndarray:
    """Sposta il centro verso il mezzo di ciò che pesa lì attorno: un disegno è più largo della casella in cui si trova."""
    for _ in range(4):
        near = np.linalg.norm(points - center, axis=1) < reach
        if not weights[near].any():
            break
        center = np.average(points[near], axis=0, weights=weights[near])
    return center


def most_changed(changes: Changes) -> list[dict]:
    """I punti in cui la riduzione delle facce ha cambiato di più la superficie.

    Lo scostamento non basta: una scritta incisa può rovinarsi restando dentro la tolleranza. Contano le normali.
    Prima i disegni persi, dove l'errore è grande rispetto a quanto la superficie varia lì: su un tubo, che gira
    in tutte le direzioni, le stesse sfaccettature contano poco. Poi il punto con le normali più girate.
    """
    before, after = changes.before, changes.after
    points, picked = sample(before.vertices, before.faces)
    normals = before.normals[picked]
    squared, face, _ = after.tree.squared_distance(after.vertices, after.faces, points)
    found = after.normals[np.asarray(face).ravel()]
    turn = np.degrees(np.arccos(np.clip((normals * found).sum(axis=1), -1, 1)))
    error = ((normals - found) ** 2).sum(axis=1)
    # Le zone riparate hanno le loro tavole.
    same = np.asarray(squared).ravel() <= changes.ignored_mm**2
    points, normals, turn, error = points[same], normals[same], turn[same], error[same]
    if not len(points):
        return []
    size = np.ptp(before.vertices, axis=0).max()
    cells = np.floor((points - points.min(axis=0)) / (DETAIL_CELL * size)).astype(np.int64)
    _, cell, count = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    cell = cell.ravel()

    def mean(values: np.ndarray) -> np.ndarray:
        return np.bincount(cell, weights=values) / count

    turned = np.where(count >= MIN_DETAIL_SAMPLES, mean(turn), 0)
    variety = 1 - sum(mean(normals[:, axis]) ** 2 for axis in range(3))
    scores = {"lost": np.where(turned >= MIN_TURN, mean(error) / (variety + np.radians(FAINT) ** 2), 0), "turned": turned}
    places = []
    for reason, wanted in DETAIL_PLACES.items():
        for index in np.argsort(-scores[reason], kind="stable"):
            if turned[index] < MIN_TURN or not wanted:
                break
            mine = np.flatnonzero(cell == index)
            center = crowded(points[mine], turn[mine] + 1e-9, DETAIL_CELL * size / 2)
            if any(np.linalg.norm(center - place["center_mm"]) < DETAIL_WIDTH * size for place in places):
                continue
            some = mine[pick(len(mine), SAMPLES)]
            sides, share = best_sides(before, points[some], normals[some])
            if share >= MIN_SEEN:
                wanted -= 1
                if reason == "lost":
                    center = middle_of(points, turn * (normals @ sides[0] > 0.7), center, DETAIL_WIDTH * size / 2)
                places.append({"center_mm": center, "reason": reason, "turned_deg": float(turned[index]), "toward": sides[0]})
    return places


class Relief:
    """Quanto ogni punto visibile sporge dalla superficie attorno o vi rientra, in mm.

    La luce inganna: poche sfaccettature quasi piatte fanno sembrare rovinato un disegno che ha ancora la sua profondità.
    """

    def __init__(self, look: Look):
        self.view = look.view
        pixels = self.pixels(look.points)
        height = np.full(self.view.size[::-1], np.nan)
        height[pixels] = 0
        self.seen = np.isfinite(height)
        # Si misura lungo la normale della faccia al centro: vista di sbieco, la sua pendenza sembrerebbe profondità.
        facing = look.normals[self.middle()[pixels] & (look.normals @ self.view.toward > 0.5)]
        ahead = unit(np.median(facing, axis=0)) if len(facing) else self.view.toward
        height[pixels] = (look.points - self.view.center) @ ahead
        if self.seen.any():
            height = height[tuple(distance_transform_edt(~self.seen, return_distances=False, return_indices=True))]
            coarse = height[::RELIEF_STEP, ::RELIEF_STEP]
            around = median_filter(coarse, int(RELIEF_AROUND * coarse.shape[1]) | 1, mode="nearest")
            height = height - zoom(around, np.array(height.shape) / around.shape, order=1, mode="nearest", grid_mode=True)
        self.height = height

    def pixels(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        column, row = np.clip(self.view.project(points).astype(np.int64), 0, np.array(self.view.size) - 1).T
        return row, column

    def middle(self) -> np.ndarray:
        """Pixel visibili nella metà centrale del riquadro: ai lati possono esserci altre parti."""
        rows, columns = (slice(side // 4, side - side // 4) for side in self.seen.shape)
        inside = np.zeros_like(self.seen)
        inside[rows, columns] = self.seen[rows, columns]
        return inside

    def full_mm(self) -> float:
        """Profondità da colorare in pieno."""
        values = abs(self.height[self.middle()])
        return float(np.clip(np.percentile(values, 90), *RELIEF_RANGE_MM)) if len(values) else RELIEF_RANGE_MM[1]

    def painter(self, full_mm: float):
        def paint(points):
            height = self.height[self.pixels(points)]
            return np.where(height[:, None] < 0, INK, np.ones(3)), np.minimum(abs(height) / full_mm, 1) * 0.85
        return paint

    def kept(self, after: "Relief", full_mm: float) -> float:
        """Quanta parte del disegno si ritrova dopo: 1 se la profondità è la stessa ovunque. I salti tra una parte e l'altra non contano."""
        both = self.middle() & after.seen & (abs(self.height) < 1.5 * full_mm)
        first, second = (np.clip(relief.height[both], -full_mm, full_mm) for relief in (self, after))
        return float(1 - abs(first - second).sum() / max(abs(first).sum(), np.finfo(float).tiny))


def details_picture(changes: Changes, places: list[dict]) -> Image.Image:
    """Una colonna per punto: dove si trova, com'era e com'è. Aggiunge ai disegni la profondità e quanta parte ne resta."""
    rows = [[], [], []]
    size = np.ptp(changes.before.vertices, axis=0).max()
    for index, place in enumerate(places, 1):
        close = View(place["center_mm"], place["toward"], DETAIL_WIDTH * size, TILE)
        whole = whole_view(changes.before, place["toward"], TILE)
        title = f"Punto {index}: " + ("disegno perso?" if place["reason"] == "lost" else "sfaccettature")
        rows[0].append(frame(label(ruler(Look(changes.before, whole).shade(), whole), title), whole, close))
        looks = [Look(solid, close) for solid in (changes.before, changes.after)]
        paints, note = (None, None), ""
        if place["reason"] == "lost":
            reliefs = [Relief(look) for look in looks]
            full_mm = reliefs[0].full_mm()
            paints = [relief.painter(full_mm) for relief in reliefs]
            place |= {"depth_mm": full_mm, "kept_ratio": reliefs[0].kept(reliefs[1], full_mm)}
            note = f": scuro = {full_mm:.2f} mm in dentro".replace(".", ",")
        for row, look, paint, text in zip(rows[1:], looks, paints, ("prima", "dopo")):
            row.append(label(ruler(look.shade(paint), close), f"Punto {index}, {text}{note}"))
    return sheet("Dettagli: dove la riduzione delle facce ha cambiato maggiormente la superficie", rows)


# --- cartella -----------------------------------------------------------------------------


def to_check(zone: dict) -> bool:
    """Una zona dubbia, o su cui c'è già una scelta da verificare."""
    return not zone["sure"] or zone["choice"] != "auto"


def draw(folder: Path, show=lambda text: None) -> Path:
    """Disegna le zone e i fori da controllare di una cartella di revisione. Restituisce la cartella delle immagini."""
    folder = Path(folder)
    try:
        scene, settings = data.load_scene(folder), data.load_job(folder)[0]
        original = scene["views"][0]
        result = next((view for view in scene["views"] if view["name"] == "result"), None)
        mesh, holes = data.load_view(folder, original)
        zones = original.get("zones", [])
        seams = data.load_seams(folder, zones)
        if result:
            # Nelle revisioni fatte con le versioni precedenti questi dati mancano.
            outcomes, ignored = result["zone_results"] or [{"done": False}] * len(zones), scene["noise_mm"]
        else:
            outcomes = [None] * len(zones)
    except (OSError, ValueError, KeyError) as exc:
        raise MeshcleanError(f"{folder} non contiene una revisione leggibile. Rifalla con --pictures.") from exc
    before, changes = Solid(mesh), None
    gap_mm = seams.gap_mm if seams else 0.3
    if result:
        changes = Changes(before, Solid(data.load_view(folder, result)[0]), ignored, ignored + gap_mm / 2)
    book = Book(before, changes, seams, gap_mm)
    out = folder.with_name(folder.name.removesuffix("_review") + "_pictures")
    out.mkdir(parents=True, exist_ok=True)
    for old in (*out.glob("zone_*.png"), *out.glob("holes_*.png"), *out.glob("details.png")):
        old.unlink()

    listed = []
    for index, (zone, outcome) in enumerate(zip(zones, outcomes)):
        if not to_check(zone):
            continue
        name = f"zone_{zone['number']:02}.png"
        zone_picture(book, index, zone, outcome).save(out / name)
        show(f"  {name}")
        about = {key: zone[key] for key in ("number", "choice", "sure", "held", "holes", "joined_mm2", "split_mm2", "center_mm", "radius_mm")}
        about |= {key: outcome[key] for key in ("done", "error", "holes_after", "added_mm3", "removed_mm3", "blocked") if key in outcome} if outcome else {}
        listed.append({"picture": name, **about})

    fates = hole_fates(holes, result)
    # Un foro da tenere che è sparito con una zona va guardato: può essere voluto.
    remaining = [index for index, fate in enumerate(fates) if fate != "gone" or not holes[index]["defect"]]
    columns, lines = HOLE_GRID
    entries = []
    for page, start in enumerate(range(0, min(len(remaining), MAX_HOLE_SHEETS * columns * lines), columns * lines), 1):
        tiles, name = [], f"holes_{page:02}.png"
        for index in remaining[start:start + columns * lines]:
            hole = holes[index]
            state, color = ("sparito con la zona", GOLD) if fates[index] == "gone" else ("da chiudere", RED) if hole["defect"] else ("da tenere", BLUE)
            tiles.append(hole_tile(before, hole, f"Foro {index + 1}: {number(hole['diameter_mm'], 2)} mm, {state}", color))
            entries.append({"picture": name, "number": index + 1, "diameter_mm": hole["diameter_mm"], "center_mm": hole["center_mm"],
                            "choice": "close" if hole["defect"] else "keep", "chosen": bool(hole.get("chosen")), "now": fates[index]})
        title = "Fori nel modello originale. Anello rosso: da chiudere; blu: da tenere; giallo: sparito con una zona. Arancio: pieno, tagliato per vedere il foro"
        sheet(title, [tiles[at:at + columns] for at in range(0, len(tiles), columns)]).save(out / name)
        show(f"  {name}")
    # Per la scultura il dettaglio sta negli altri file: qui il risultato è solo la copia leggera.
    places = most_changed(changes) if changes and settings.get("target") != "sculpt" else []
    if places:
        details_picture(changes, places).save(out / "details.png")
        show("  details.png")
    data.write_json(out / "pictures.json", data.for_json({
        "model": scene["model"], "size_mm": scene["size_mm"], "min_gap_mm": gap_mm, "hole_limit_mm": settings["hole_limit"],
        "zones": listed, "holes": entries,
        "details": [{"picture": "details.png", "center_mm": place["center_mm"].tolist(), **{key: place[key] for key in ("reason", "turned_deg", "depth_mm", "kept_ratio") if key in place}} for place in places],
        # Falso se dopo l'ultima riparazione è stata cambiata qualche scelta: le immagini del risultato sono ancora quelle di prima.
        "up_to_date": result is None or list(data.applied_choices(original)) == [scene["applied"], scene["applied_zones"]],
        "zones_not_pictured": len(zones) - len(listed), "holes_not_pictured": len(remaining) - len(entries), "holes_gone_with_zones": len(holes) - len(remaining),
    }))
    return out
