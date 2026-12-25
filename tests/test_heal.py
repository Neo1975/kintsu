"""Fori e pezzi che il reticolo ha sbagliato: ritagli di superficie e loro cucitura nella base."""

import itertools
import unittest
from collections import Counter
from unittest import mock

import igl
import numpy as np
import trimesh
from trimesh.creation import annulus, icosphere

from meshclean.core import heal as heal_module
from meshclean.core.deviation import Reference
from meshclean.core.diagnose import topology
from meshclean.core.fill import boundary_loops
from meshclean.core.fit import Target
from meshclean.core.heal import Healer, Skin, far_apart, heal, replace
from meshclean.core.lattice import Grid
from meshclean.core.patch import densify, quality, sew, thin_out
from meshclean.core.quadmesh import crossed_quads, split

LIMIT = 100_000


def blocks(size, empty=()):
    """Superficie di cubetti di lato 1 che riempiono size, meno le colonne in empty: vertici e facce a quattro lati."""
    full = {place for place in itertools.product(*map(range, size)) if place[:2] not in empty}
    vertices, faces = {}, []
    for place in sorted(full):
        for axis, step in itertools.product(range(3), (0, 1)):
            beside = tuple(value + (2 * step - 1) * (index == axis) for index, value in enumerate(place))
            if beside in full:
                continue
            face = []
            for i, j in ((0, 0), (1, 0), (1, 1), (0, 1)):
                corner = list(place)
                corner[axis] += step
                corner[(axis + 1) % 3] += i
                corner[(axis + 2) % 3] += j
                face.append(vertices.setdefault(tuple(corner), len(vertices)))
            faces.append(face if step else face[::-1])
    return np.array(list(vertices), dtype=float), faces


def model_of(size, empty=()):
    vertices, faces = blocks(size, empty)
    return trimesh.Trimesh(vertices, split(np.array(faces)), process=False)


def lattice_of(size, empty=()):
    grid = Grid(*blocks(size, empty))
    return grid, grid.to_quads()[0]


def square(i, j, side=2):
    return {(i + a, j + b) for a in range(side) for b in range(side)}


def filled_at(base, x, y):
    """Se in (x, y), a metà spessore, c'è materiale."""
    surface = base.triangles()
    return bool(igl.fast_winding_number(np.array(surface.vertices), np.array(surface.faces), np.array([[x, y, 1.0]]))[0] > 0.5)


class PatchTest(unittest.TestCase):
    def test_long_triangles_are_divided(self):
        mesh = trimesh.creation.box((40, 3, 1))
        vertices, faces = densify(mesh.vertices.view(np.ndarray), mesh.faces.view(np.ndarray), np.full(len(mesh.vertices), 1.5))
        dense = trimesh.Trimesh(vertices, faces, process=False)
        self.assertTrue(dense.is_watertight and dense.is_winding_consistent)
        self.assertAlmostEqual(dense.volume, mesh.volume)
        self.assertAlmostEqual(dense.area, mesh.area)
        self.assertLessEqual(dense.edges_unique_length.max(), 1.5 + 1e-9)

    def test_only_long_sides_near_the_limit_are_divided(self):
        mesh = trimesh.creation.box((40, 40, 1)).subdivide().subdivide()
        limit = np.where(mesh.vertices[:, 0] > 0, 100.0, 2.0)
        vertices, faces = densify(mesh.vertices.view(np.ndarray), mesh.faces.view(np.ndarray), limit)
        middle = vertices[faces].mean(axis=1)[:, 0]
        self.assertTrue(trimesh.Trimesh(vertices, faces, process=False).is_watertight)
        self.assertGreater((middle < -10).sum(), 20 * (middle > 10).sum())

    def test_a_dense_patch_is_thinned_and_keeps_its_shape(self):
        ring = annulus(5, 12, 4, sections=60)
        vertices, faces = densify(ring.vertices.view(np.ndarray), ring.faces.view(np.ndarray), np.full(len(ring.vertices), 0.8))
        faces = faces[vertices[faces].mean(axis=1)[:, 0] < 6]  # aperto da un lato
        thin = thin_out(vertices, faces, 2.0)
        self.assertLess(len(thin), 0.4 * len(faces))
        before, after = (Skin(vertices[np.unique(part)], np.unique(part, return_inverse=True)[1].reshape(-1, 3)) for part in (faces, thin))
        self.assertEqual(before.shape(), after.shape())
        self.assertEqual(*(len(boundary_loops(skin.faces, len(skin.vertices))[0]) for skin in (before, after)))
        self.assertAlmostEqual(after.area.sum() / before.area.sum(), 1, delta=0.06)
        self.assertGreater(np.median([quality(*map(tuple, vertices[face])) for face in thin]), 0.7)

    def test_two_loops_are_sewn_without_using_a_side_twice(self):
        random = np.random.default_rng(0)
        for _ in range(200):
            loops = []
            for sides in random.integers(3, 12, 2):
                angle = 2 * np.pi * np.arange(sides) / sides
                circle = random.uniform(0.3, 2) * np.column_stack([np.cos(angle), np.sin(angle), 0 * angle])
                loops.append(circle + random.normal(size=3) * random.uniform(0, 3) + random.normal(size=(sides, 3)) * 0.2)
            first, second = loops
            strip = sew(first, second)
            sides = Counter(tuple(sorted(pair)) for a, b, c in strip.tolist() for pair in ((a, b), (b, c), (c, a)))
            self.assertEqual(len(strip), len(first) + len(second))
            self.assertEqual(sorted(Counter(sides.values()).items()), [(1, len(strip)), (2, len(strip))])


class HealTest(unittest.TestCase):
    """Reticoli costruiti a mano: non serve Instant Meshes."""

    SIZE = (24, 14, 2)

    def heal(self, model, grid, base, limit=LIMIT):
        base, info = heal(grid, base, model.vertices.view(np.ndarray), model.faces.view(np.ndarray), Target(Reference(model)), limit)
        found = topology(base.triangles())
        self.assertEqual([found[key] for key in ("closed", "non_manifold_edges", "pinched_vertices")], [True, 0, 0])
        self.assertEqual(len(crossed_quads(base)), 0)
        self.assertEqual(len(np.unique(base.quads)), len(base.vertices))  # nessun vertice sciolto
        return base, info, (found["components"], found["through_holes"])

    def test_a_right_base_is_not_touched(self):
        hole = square(6, 6)
        grid, base = lattice_of(self.SIZE, hole)
        healed, info, _ = self.heal(model_of(self.SIZE, hole), grid, base)
        self.assertEqual(info, {"patches": 0, "wrong_zones": 0})
        np.testing.assert_array_equal(healed.vertices, base.vertices)

    def test_a_lost_hole_comes_back(self):
        base, info, shape = self.heal(model_of(self.SIZE, square(6, 6)), *lattice_of(self.SIZE))
        self.assertEqual((shape, info), ((1, 1), {"patches": 1, "wrong_zones": 0}))
        self.assertFalse(filled_at(base, 7.01, 7.02))

    def test_an_invented_hole_is_closed(self):
        base, _, shape = self.heal(model_of(self.SIZE), *lattice_of(self.SIZE, square(6, 6)))
        self.assertEqual(shape, (1, 0))
        self.assertTrue(filled_at(base, 7.01, 7.02))

    def test_a_right_count_does_not_hide_two_errors(self):
        base, info, shape = self.heal(model_of(self.SIZE, square(4, 6)), *lattice_of(self.SIZE, square(18, 6)))
        self.assertEqual((shape, info["patches"]), ((1, 1), 2))
        self.assertFalse(filled_at(base, 5.01, 7.02))
        self.assertTrue(filled_at(base, 19.01, 7.02))

    def test_a_piece_can_be_replaced_entirely(self):
        size, hole = (6, 6, 2), square(2, 2)
        with mock.patch.object(heal_module, "MIN_HOLE_FACES", 1000):
            base, info, shape = self.heal(model_of(size, hole), *lattice_of(size))
        self.assertEqual((shape, info), ((1, 1), {"patches": 1, "wrong_zones": 0}))
        self.assertFalse(filled_at(base, 3.01, 3.02))

    def test_faces_that_stay_do_not_move(self):
        grid, base = lattice_of(self.SIZE)
        base.vertices[:, 2] += 0.02 * np.sin(base.vertices[:, 0])
        model = model_of(self.SIZE, square(4, 6))
        healer = Healer(model.vertices.view(np.ndarray), model.faces.view(np.ndarray), grid, base)
        patches = [(zone, healer.model.faces[triangles], pairs) for zone, triangles, pairs in healer.find_patches()[0]]
        new_grid, new_base, origin = replace(grid, base, healer, patches)
        owner = origin[new_grid.to_quads()[1]]
        before, after = (set(map(tuple, corners.reshape(-1, 12))) for corners in (base.vertices[base.quads], new_base.vertices[new_base.quads[owner < 0]]))
        self.assertLessEqual(after, before)
        self.assertGreater((owner < 0).mean(), 0.7)

    def test_welded_parts_are_separated(self):
        gap = {(i, j) for i in (11, 12) for j in range(14)}
        bridge = {(i, j) for i in (11, 12) for j in (6, 7)}
        _, _, shape = self.heal(model_of(self.SIZE, gap), *lattice_of(self.SIZE, gap - bridge))
        self.assertEqual(shape, (2, 0))

    def test_a_zone_that_grows_too_much_is_left(self):
        with mock.patch.object(heal_module, "MAX_ZONE", 0), mock.patch.object(heal_module, "SEAMS", ()):
            _, info, shape = self.heal(model_of(self.SIZE, square(6, 6)), *lattice_of(self.SIZE))
        self.assertEqual((shape, info), ((1, 0), {"patches": 0, "wrong_zones": 1}))

    def test_one_doubt_with_the_right_count_is_a_false_alarm(self):
        # Due invece potrebbero compensarsi: restano da controllare.
        for holes, wrong, left in ((square(6, 6), 1, 0), (set(), 1, 1), (square(6, 6), 2, 2)):
            grid, base = lattice_of(self.SIZE, square(6, 6))
            model = model_of(self.SIZE, holes)
            with mock.patch.object(Healer, "find_patches", return_value=([], wrong)):
                _, info, _ = self.heal(model, grid, base)
            self.assertEqual(info, {"patches": 0, "wrong_zones": left})

    def test_the_number_of_quads_is_not_exceeded(self):
        grid, base = lattice_of(self.SIZE)
        healed, info, shape = self.heal(model_of(self.SIZE, square(6, 6)), grid, base, len(base.quads))
        self.assertEqual((shape, info), ((1, 0), {"patches": 0, "wrong_zones": 1}))
        self.assertIs(healed, base)
        # Con posto per un foro solo resta l'altro.
        grid, base = lattice_of(self.SIZE)
        two = model_of(self.SIZE, square(4, 6) | square(16, 4, 4))
        full, info, _ = self.heal(two, grid, base)
        self.assertEqual(info, {"patches": 2, "wrong_zones": 0})
        healed, info, shape = self.heal(two, grid, base, len(full.quads) - 1)
        self.assertEqual((shape, info), ((1, 1), {"patches": 1, "wrong_zones": 1}))
        self.assertLess(len(healed.quads), len(full.quads))

    def test_lost_grains_are_left_out(self):
        model = model_of(self.SIZE)
        grain = icosphere(1, 0.4)
        grain.apply_translation((12, 7, 1))
        model = trimesh.util.concatenate([model, grain])
        grid, base = lattice_of(self.SIZE)
        healer = Healer(model.vertices.view(np.ndarray), model.faces.view(np.ndarray), grid, base)
        self.assertEqual(healer.model.shape(), healer.base.shape())
        self.assertFalse(healer.doubtful.any())

    def test_steps_between_faces(self):
        chain = np.column_stack([np.arange(9), np.arange(1, 10)])
        pairs = np.array([[0, 4], [0, 5], [3, 3], [9, 4]])
        self.assertEqual(far_apart(pairs, chain, 10, 4).tolist(), [False, True, False, True])


if __name__ == "__main__":
    unittest.main()
