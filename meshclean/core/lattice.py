"""Reticolo di facce che si può infittire per zone.

Una faccia si divide in tante facce quanti sono i suoi angoli. Se quella accanto resta intera, sul lato
in comune ha un vertice in più, a metà: quando alla fine ogni faccia diventa quad non restano fessure.
"""

import numpy as np

from .quadmesh import QuadMesh

# Una faccia con almeno questi lati accanto a facce scelte si divide anche lei: niente isole.
SURROUNDED_SIDES = 3
# Quante facce scelte restano a ogni giro, finché i quad non rientrano nel limite.
KEPT = 0.85


def side(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a < b else (b, a)


def around(corners: list[int]) -> zip:
    """Lati di una faccia, in ordine."""
    return zip(corners, corners[1:] + corners[:1])


class Grid:
    def __init__(self, vertices: np.ndarray, faces: list[list[int]], level: np.ndarray | None = None, middles: dict | None = None):
        self.vertices = vertices
        self.faces = faces  # gli angoli di ognuna, senza i vertici a metà lato
        self.level = np.zeros(len(faces), dtype=np.int64) if level is None else level  # quante volte è stata divisa
        self.middles = middles or {}  # vertice a metà di un lato, dove da una parte ci sono facce più piccole

    @classmethod
    def from_fans(cls, vertices: np.ndarray, fans: np.ndarray) -> "Grid":
        """Dai ventagli di triangoli (a, b, centro) di una superficie chiusa."""
        following = {}
        for a, b, center in fans.tolist():
            following.setdefault(center, {})[a] = b
        faces = []
        for after in following.values():
            face = [next(iter(after))]
            while (corner := after[face[-1]]) != face[0]:
                face.append(corner)
            faces.append(face)
        return cls(vertices, faces).compact()

    def compact(self) -> "Grid":
        """Toglie i vertici che nessuna faccia usa."""
        used = np.unique([corner for ring in self.rings() for corner in ring])
        new = np.full(len(self.vertices), -1)
        new[used] = np.arange(len(used))
        new = new.tolist()
        middles = {side(new[a], new[b]): new[middle] for (a, b), middle in self.middles.items() if min(new[a], new[b], new[middle]) >= 0}
        return Grid(self.vertices[used], [[new[corner] for corner in face] for face in self.faces], self.level, middles)

    def rings(self) -> list[list[int]]:
        """Contorno di ogni faccia: gli angoli e i vertici a metà lato."""
        rings = []
        for face in self.faces:
            ring = []
            for a, b in around(face):
                ring.append(a)
                if (middle := self.middles.get(side(a, b))) is not None:
                    ring.append(middle)
            rings.append(ring)
        return rings

    def to_quads(self) -> tuple[QuadMesh, np.ndarray, dict]:
        """Divide ogni faccia in quad attorno al suo centro: angolo, metà lato, centro, metà lato.

        Restituisce anche la faccia da cui viene ogni quad e i vertici aggiunti a metà dei lati. I vertici
        della base sono quelli del reticolo, poi un centro per faccia, poi le metà dei lati.
        """
        rings, middles, quads, owner = self.rings(), {}, [], []
        first_center, first_middle = len(self.vertices), len(self.vertices) + len(self.faces)
        for index, ring in enumerate(rings):
            halves = [middles.setdefault(side(a, b), first_middle + len(middles)) for a, b in around(ring)]
            quads += [(corner, halves[place], first_center + index, halves[place - 1]) for place, corner in enumerate(ring)]
            owner += [index] * len(ring)
        centers = np.array([self.vertices[ring].mean(axis=0) for ring in rings])
        halfway = self.vertices[np.array(list(middles))].mean(axis=1)
        return QuadMesh(np.vstack([self.vertices, centers, halfway]), np.array(quads)), np.array(owner), middles

    def neighbours(self) -> np.ndarray:
        """Coppie di facce con un lato in comune."""
        owners = {}
        for index, ring in enumerate(self.rings()):
            for a, b in around(ring):
                owners.setdefault(side(a, b), []).append(index)
        return np.array([pair for pair in owners.values() if len(pair) == 2])

    def keep_whole(self, whole: np.ndarray) -> np.ndarray:
        """Aggiunge a whole le facce più piccole lì accanto: dividerle obbligherebbe a dividere anche quelle."""
        pairs, whole = self.neighbours(), whole.copy()
        first, second = np.concatenate([pairs, pairs[:, ::-1]]).T
        while len(smaller := second[whole[first] & ~whole[second] & (self.level[first] < self.level[second])]):
            whole[smaller] = True
        return whole

    def choose(self, error: np.ndarray, limit: int, whole: np.ndarray | None = None) -> np.ndarray:
        """Facce da dividere: quelle con error maggiore di zero, dalla peggiore, finché i quad non superano limit.

        whole: le facce da non toccare, come le dà keep_whole.
        """
        pairs, count = self.neighbours(), len(self.faces)
        whole = np.zeros(count, dtype=bool) if whole is None else whole
        error = np.where(whole, 0, error)
        first, second = np.concatenate([pairs, pairs[:, ::-1]]).T
        corners, ring = np.array([len(face) for face in self.faces]), np.array([len(ring) for ring in self.rings()])
        order = np.argsort(-error, kind="stable")[: np.count_nonzero(error > 0)]
        while len(order):
            chosen = np.zeros(count, dtype=bool)
            chosen[order] = True
            chosen |= np.bincount(first, weights=chosen[second], minlength=count) >= SURROUNDED_SIDES
            chosen &= ~whole
            # Due facce vicine differiscono al massimo di una divisione.
            while len(larger := first[~chosen[first] & chosen[second] & (self.level[first] < self.level[second])]):
                chosen[larger] = True
            # Ogni faccia divisa ne dà una di 4 lati per angolo, e un vertice in più a quelle intere accanto.
            beside = ~chosen[first] & chosen[second] & (self.level[first] == self.level[second])
            if ring.sum() + (4 * corners - ring)[chosen].sum() + beside.sum() <= limit:
                return chosen
            order = order[: int(KEPT * len(order))]
        return np.zeros(count, dtype=bool)

    def divide(self, chosen: np.ndarray, base: QuadMesh, halves: dict) -> tuple["Grid", QuadMesh, np.ndarray]:
        """Divide le facce scelte. base e halves: i quad di questo reticolo, già adagiati sul modello.

        Restituisce il nuovo reticolo, i suoi quad e la faccia di prima da cui viene ognuno. La superficie
        resta quella di base, tranne nelle facce scelte che avevano un vertice a metà di un lato: lì cambia
        la diagonale dei quad.
        """
        faces, level, centers, parents, middles = [], [], [], [], dict(self.middles)
        for index, face in enumerate(self.faces):
            center = len(self.vertices) + index
            parents += [index] * (len(face) if chosen[index] else 1)
            if not chosen[index]:
                faces.append(face)
                level.append(self.level[index])
                centers.append(base.vertices[center])
                continue
            middle = [middles.setdefault(key, halves.get(key)) for key in (side(a, b) for a, b in around(face))]
            faces += [[corner, middle[place], center, middle[place - 1]] for place, corner in enumerate(face)]
            level += [self.level[index] + 1] * len(face)
            centers += [(base.vertices[corner] + base.vertices[center]) / 2 for corner in face]
        grid = Grid(base.vertices, faces, np.array(level), middles)
        # Le metà dei lati rimasti interi c'erano già; quelle dei lati nuovi stanno a metà davvero.
        added = [base.vertices[halves[key]] if key in halves else (base.vertices[key[0]] + base.vertices[key[1]]) / 2 for key in grid.to_quads()[2]]
        grid = grid.compact()
        smaller, owner, _ = grid.to_quads()
        smaller.vertices[len(grid.vertices) :] = np.concatenate([centers, added])
        return grid, smaller, np.array(parents)[owner]
