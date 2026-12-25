"""La base a quad prende la forma del modello, senza incrociarsi.

Portare ogni vertice sul punto più vicino non basta: i rilievi più stretti di un quad restano scoperti e gli
spigoli diventano seghettati. Perciò i punti del modello rimasti lontani tirano a sé la base, e i vertici
vicini a uno spigolo ci si agganciano.
"""

import igl
import numpy as np

from .deviation import Reference, build_tree, sample
from .fill import unit
from .quadmesh import Links, QuadMesh, crossed_quads, split, subdivide
from .topology import cross_products, sums

# Punti sparsi sul modello, su cui si confrontano le superfici. Tutti i numeri qui sotto sono da tarare.
SAMPLES = 600_000
# Passi in cui i vertici si distribuiscono meglio e tornano sulla superficie, e frazione di ogni passo.
RELAX_STEPS = 8
RELAX_FACTOR = 0.5
# Un punto del modello è scoperto se dista dalla base più di questa frazione di lato. Tira a sé la faccia più
# vicina, tranne quelle che guardano dalla parte opposta (coseno).
UNCOVERED_SIDES = 0.12
PULL_ROUNDS = 4
PULL_FACTOR = 0.7
PULL_COSINE = -0.7
PULL_SMOOTHING = 0.4
# Aggancio agli spigoli: ogni vertice guarda il modello fino a metà dei suoi lati e si sposta al massimo
# altrettanto. HOLD lo trattiene dove la superficie è piana, perché lì ogni posizione va bene.
SNAP_ROUNDS = 3
SNAP_REACH = 0.5
SNAP_LIMIT = 0.5
SNAP_HOLD = 0.03
SNAP_COSINE = -0.2
# Giri per togliere gli spostamenti che creano incroci.
GUARD_ROUNDS = 16
# Giri per sciogliere gli incroci che c'erano già, e passi in ogni giro. I primi muovono solo le facce incrociate,
# poi anche quelle attorno. Un vertice torna verso la superficie solo se guarda dalla sua parte (coseno), della
# frazione BACK, che cala a ogni giro.
UNTIE_ROUNDS = 24
UNTIE_STEPS = 4
UNTIE_COSINE = 0.3
UNTIE_BACK = 0.6


class Target:
    """Il modello da seguire, con le normali e tanti punti sparsi sulla superficie."""

    def __init__(self, reference: Reference):
        self.vertices, self.faces, self.tree = reference.vertices, reference.faces, reference.tree
        self.normals = unit(cross_products(self.vertices, self.faces))
        self.points, picked = sample(self.vertices, self.faces, SAMPLES)
        self.facing = self.normals[picked]

    def nearest(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Punti più vicini sul modello, con la normale e la distanza."""
        squared, face, places = (np.asarray(found) for found in self.tree.squared_distance(self.vertices, self.faces, points))
        return places, self.normals[face.ravel()], np.sqrt(np.maximum(squared.ravel(), 0))

    def compare(self, base: QuadMesh) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per ogni punto sparso: il quad più vicino, l'angolo in gradi tra le due normali e la distanza."""
        triangles = split(base.quads)
        squared, face, _ = build_tree(base.vertices, triangles).squared_distance(base.vertices, triangles, self.points)
        face = np.asarray(face).ravel()
        cosine = (unit(cross_products(base.vertices, triangles))[face] * self.facing).sum(axis=1)
        return face % len(base.quads), np.degrees(np.arccos(np.clip(cosine, -1, 1))), np.sqrt(np.maximum(np.asarray(squared).ravel(), 0))


def relax(base: QuadMesh, target: Target, links: Links, steps: int) -> QuadMesh:
    """Distribuisce i vertici lungo la superficie del modello, tenendoli sopra di essa.

    Dove il punto più vicino è sull'altra faccia di una parete, il vertice segue i suoi vicini.
    """
    good = np.ones(len(base.vertices), dtype=bool)
    for _ in range(steps):
        normals = base.normals() * good[:, None]
        shift = links.average(base.vertices) - base.vertices
        shift -= (shift * normals).sum(axis=1)[:, None] * normals
        moved = QuadMesh(base.vertices + RELAX_FACTOR * shift, base.quads)
        places, facing, _ = target.nearest(moved.vertices)
        good = (facing * moved.normals()).sum(axis=1) > 0
        moved.vertices[good] = places[good]
        base = moved
    return base


def pull(base: QuadMesh, target: Target, links: Links) -> QuadMesh:
    """I punti del modello rimasti scoperti tirano a sé la base, che così sale sui rilievi e scende negli incavi."""
    vertices, triangles = base.vertices.copy(), split(base.quads)
    points, facing = target.points, target.facing
    for turn in range(PULL_ROUNDS):
        sides = links.sides(vertices)
        squared, face, places = (np.asarray(found) for found in build_tree(vertices, triangles).squared_distance(vertices, triangles, points))
        face, distance = face.ravel(), np.sqrt(np.maximum(squared.ravel(), 0))
        far = distance > UNCOVERED_SIDES * sides[triangles[face]].mean(axis=1)
        if turn == 0:  # nei giri seguenti si guardano solo questi
            points, facing, face, places, distance, far = (values[far] for values in (points, facing, face, places, distance, far))
        far = far & ((unit(cross_products(vertices, triangles))[face] * facing).sum(axis=1) > PULL_COSINE)
        if not far.any():
            break
        corners = triangles[face[far]]
        shares = np.asarray(igl.barycentric_coordinates(places[far], *(vertices[corners[:, corner]] for corner in range(3))))
        # Un triangolo schiacciato non ha coordinate: vale come il suo centro.
        shares = np.where(np.isfinite(shares), shares, 1 / 3).clip(0, 1)
        weights = (shares * distance[far, None]).ravel()
        total = np.bincount(corners.ravel(), weights=weights, minlength=len(vertices))
        shift = sums(corners.ravel(), np.repeat(points[far] - places[far], 3, axis=0) * weights[:, None], len(vertices)) / np.maximum(total, 1e-9)[:, None]
        vertices += PULL_FACTOR * shorten(shift, sides)
        # Chi si è mosso si distribuisce tra i vicini, lungo la superficie.
        moved, normals = total > 0, QuadMesh(vertices, base.quads).normals()
        shift = links.average(vertices) - vertices
        shift -= (shift * normals).sum(axis=1)[:, None] * normals
        vertices[moved] += PULL_SMOOTHING * shift[moved]
    return QuadMesh(vertices, base.quads)


def shorten(shift: np.ndarray, limit: np.ndarray) -> np.ndarray:
    length = np.linalg.norm(shift, axis=1)
    return shift * np.minimum(1, limit / np.maximum(length, 1e-12))[:, None]


def snap(base: QuadMesh, target: Target, links: Links) -> QuadMesh:
    """Porta ogni vertice nel punto che sta meglio su tutti i piani del modello attorno a lui.

    Su una superficie liscia cambia poco; vicino a uno spigolo o a un angolo i piani si incontrano proprio lì.
    """
    vertices, quads, size = base.vertices, base.quads, len(base.vertices)
    sides = links.sides(vertices)
    owner = np.concatenate([links.near, quads.ravel(), np.arange(size)])
    toward = np.concatenate([vertices[links.far], np.repeat(vertices[quads].mean(axis=1), 4, axis=0), vertices])
    places, normals, distance = target.nearest(vertices[owner] + SNAP_REACH * (toward - vertices[owner]))
    use = ((normals * base.normals()[owner]).sum(axis=1) > SNAP_COSINE) & (distance < sides[owner])
    owner, places, normals = owner[use], places[use], normals[use]
    # Minimi quadrati delle distanze dai piani, trattenuti verso la posizione attuale.
    matrix = sums(owner, normals[:, :, None] * normals[:, None, :], size).reshape(-1, 3, 3)
    wanted = sums(owner, normals * (normals * (places - vertices[owner])).sum(axis=1)[:, None], size)
    matrix += np.eye(3) * (SNAP_HOLD * np.maximum(np.bincount(owner, minlength=size), 1))[:, None, None]
    shift = np.linalg.solve(matrix, wanted[:, :, None])[:, :, 0]
    return QuadMesh(vertices + shorten(shift, SNAP_LIMIT * sides), quads)


def guard(base: QuadMesh, moved: QuadMesh, target: Target, links: Links) -> QuadMesh:
    """moved, ma senza gli spostamenti che creano incroci: attorno a ognuno si torna verso la posizione che aveva in base."""
    shift, part, look = moved.vertices - base.vertices, np.ones(len(base.vertices)), None
    for turn in range(GUARD_ROUNDS):
        now = QuadMesh(base.vertices + part[:, None] * shift, base.quads).rounded()
        crossed = crossed_quads(now, look)
        if not len(crossed):
            return now
        hit = np.zeros(len(part), dtype=bool)
        hit[base.quads[crossed]] = True
        for _ in range(turn - 2):
            hit |= links.average(hit)[:, 0] > 0
        # Attorno lo spostamento sfuma, altrimenti il bordo farebbe altri incroci.
        before, part = part, np.where(hit, 0 if turn else part / 2, np.minimum(part, (1 + links.average(part)[:, 0]) / 2))
        look = np.union1d(crossed, np.flatnonzero((part != before)[base.quads].any(axis=1)))
    # Restano solo se c'erano già.
    return untie(now, target, links, crossed)


def untie(base: QuadMesh, target: Target, links: Links, crossed: np.ndarray | None = None) -> QuadMesh:
    """Avvicina ai vicini i vertici delle facce incrociate, poi li riporta in parte verso la superficie.

    crossed: i quad incrociati, se si sanno già.
    """
    base = base.rounded()
    vertices = base.vertices.copy()
    crossed = crossed_quads(base) if crossed is None else crossed
    best = len(crossed), base.vertices
    for turn in range(UNTIE_ROUNDS):
        if not len(crossed):
            break
        moving = np.zeros(len(vertices), dtype=bool)
        moving[base.quads[crossed]] = True
        for _ in range(min(turn // 3, 2)):
            moving |= links.average(moving)[:, 0] > 0
        for _ in range(UNTIE_STEPS):
            vertices[moving] = links.average(vertices)[moving]
        places, facing, _ = target.nearest(vertices[moving])
        good = (facing * QuadMesh(vertices, base.quads).normals()[moving]).sum(axis=1) > UNTIE_COSINE
        back = UNTIE_BACK * (1 - turn / UNTIE_ROUNDS)
        vertices[np.flatnonzero(moving)[good]] += back * (places[good] - vertices[moving][good])
        now = QuadMesh(vertices, base.quads).rounded()
        crossed = crossed_quads(now, np.flatnonzero(moving[base.quads].any(axis=1)))
        if len(crossed) < best[0]:
            best = len(crossed), now.vertices
    return QuadMesh(best[1], base.quads)


def lay(base: QuadMesh, target: Target) -> QuadMesh:
    """Adagia sul modello un reticolo appena fatto."""
    links = Links(base)
    return untie(relax(base, target, links, RELAX_STEPS), target, links)


def follow(base: QuadMesh, target: Target, steps: int = RELAX_STEPS) -> QuadMesh:
    """Segue rilievi e incavi del modello. base è già adagiata."""
    links = Links(base)
    moved = pull(relax(base, target, links, 2), target, links)
    return guard(base, relax(moved, target, links, steps), target, links)


def sharpen(base: QuadMesh, target: Target) -> QuadMesh:
    """Aggancia i vertici agli spigoli."""
    links, moved = Links(base), base
    for _ in range(SNAP_ROUNDS):
        moved = snap(moved, target, links)
    return guard(base, moved, target, links)


def dress(base: QuadMesh, target: Target) -> QuadMesh:
    """La base con ogni quad diviso in quattro e il dettaglio del modello: quello che in Blender fa «Shrinkwrap»."""
    return sharpen(follow(subdivide(base), target, 1), target)
