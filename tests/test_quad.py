"""Base a quad: riparazione del reticolo, ritorno sulla superficie e uso dalla riga di comando."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from trimesh.creation import box, cylinder, icosphere, torus
from trimesh.transformations import rotation_matrix
from trimesh.util import concatenate

from meshclean.cli import job
from meshclean.cli.main import main
from meshclean.cli.show import show_base
from meshclean.core import density, diagnose, fit, quad
from meshclean.core.density import Inflated
from meshclean.core.deviation import Reference
from meshclean.core.fit import Target
from meshclean.core.quadmesh import Links, QuadMesh, crossed_quads, subdivide

HAS_PACKAGE = quad.is_available()


def grid(size=12, missing=()):
    """Scatola di size x size x 2 quad di lato 1, come elenco di facce. missing: facce da togliere, per indice."""
    vertices, polygons = {}, []

    def corner(*place):
        return vertices.setdefault(place, len(vertices))

    for axis, sizes in enumerate(((size, size, 2),) * 3):
        first, second = (axis + 1) % 3, (axis + 2) % 3
        for level in (0, sizes[axis]):
            for i in range(sizes[first]):
                for j in range(sizes[second]):
                    face = []
                    for di, dj in ((0, 0), (1, 0), (1, 1), (0, 1)):
                        place = [0, 0, 0]
                        place[axis], place[first], place[second] = level, i + di, j + dj
                        face.append(corner(*place))
                    polygons.append(face if level else face[::-1])
    polygons = [face for index, face in enumerate(polygons) if index not in missing]
    return np.array(list(vertices), dtype=float), polygons


def mend(vertices, polygons):
    return quad.mend(*quad.to_fans(vertices, polygons), 0.5)


def to_base(vertices, polygons):
    return mend(vertices, polygons)[0].to_quads()[0]


def slab(size=(12, 12, 2)):
    """La forma di grid(), come modello."""
    mesh = box(size)
    mesh.apply_translation(np.array(size) / 2)
    return mesh


class RepairTest(unittest.TestCase):
    """Reticoli costruiti a mano: non serve Instant Meshes."""

    def repair(self, vertices, polygons):
        lattice, tears = mend(vertices, polygons)
        return lattice.to_quads()[0], tears

    def assert_sound(self, base, components=1):
        info = diagnose.topology(base.triangles())
        found = [info[key] for key in ("boundary_edges", "non_manifold_edges", "pinched_vertices", "components", "through_holes")]
        self.assertEqual(found, [0, 0, 0, components, 0])
        self.assertGreater(info["volume_mm3"], 0)

    def test_every_face_becomes_quads(self):
        vertices, polygons = grid()
        base, tears = self.repair(vertices, polygons)
        self.assertEqual((len(base.quads), tears), (4 * len(polygons), 0))
        self.assert_sound(base)
        self.assertAlmostEqual(base.triangles().volume, 12 * 12 * 2)
        # Anche triangoli e pentagoni: un quad per ogni angolo.
        mixed = [polygons[0][:3], [polygons[0][0], *polygons[0][2:]], *polygons[1:]]
        base, _ = self.repair(vertices, mixed)
        self.assertEqual(len(base.quads), 4 * len(polygons) + 2)
        self.assert_sound(base)

    def test_tears_are_closed(self):
        vertices, polygons = grid()
        flat = [index for index, face in enumerate(polygons) if (vertices[face, 2] == 2).all()]
        one, two, wide = [flat[0]], [flat[40], flat[41]], [flat[i + 12 * j] for i in (6, 7, 8) for j in (8, 9)]
        base, tears = self.repair(*grid(missing=one + two + wide))
        self.assertEqual(tears, 3)
        self.assert_sound(base)
        self.assertAlmostEqual(base.triangles().volume, 12 * 12 * 2)
        # Il buco largo si chiude con quad, non con una faccia sola da 10 lati.
        self.assertLessEqual(np.bincount(base.quads.ravel()).max(), 6)

    def test_tangled_faces_are_replaced(self):
        vertices, polygons = grid()
        # Una faccia in più su un lato già occupato, una ripiegata e una di due vertici.
        polygons += [[polygons[60][0], polygons[60][1], polygons[200][2]], [3, 4, 3, 5], [7, 8]]
        base, _ = self.repair(vertices, polygons)
        self.assert_sound(base)
        self.assertAlmostEqual(base.triangles().volume, 12 * 12 * 2, delta=1)

    def test_loose_face_goes_but_a_flat_branch_stays(self):
        vertices, polygons = grid()
        loose = np.array([[20, 0, 0], [21, 0, 0], [21, 1, 0], [20, 1, 0]], dtype=float)
        branch = np.array([[30, y, z] for z in range(16) for y in (0, 1)], dtype=float)
        n, m = len(vertices), len(vertices) + 4
        strip = [[m + 2 * k, m + 2 * k + 1, m + 2 * k + 3, m + 2 * k + 2] for k in range(15)]
        base, _ = self.repair(np.vstack([vertices, loose, branch]), [*polygons, [n, n + 1, n + 2, n + 3], *strip])
        self.assertEqual(diagnose.topology(base.triangles())["components"], 2)
        self.assertEqual(base.vertices[:, 0].max(), 30)
        self.assertFalse(((base.vertices[:, 0] > 15) & (base.vertices[:, 0] < 25)).any())

    def test_knotted_faces_are_cut_and_sewn(self):
        # Una faccia del lato di sopra passa sotto quello di sotto: se nessuno la scioglie, si toglie e si ricuce.
        vertices, polygons = grid()
        vertices[np.linalg.norm(vertices - [6, 6, 2], axis=1).argmin(), 2] = -1
        with mock.patch.object(quad, "lay", side_effect=lambda base, target: base):
            _, base, tears = quad.lay_grid(*quad.to_fans(vertices, polygons), Target(Reference(slab())), 0.5)
        self.assertGreater(tears, 0)
        self.assertEqual(len(crossed_quads(base)), 0)
        self.assert_sound(base)


class LatticeTest(unittest.TestCase):
    """Il reticolo che si infittisce per zone."""

    def setUp(self):
        self.lattice, _ = mend(*grid())
        self.centers = np.array([self.lattice.vertices[face].mean(axis=0) for face in self.lattice.faces])

    def divide(self, lattice, error, limit):
        chosen = lattice.choose(error, limit)
        base, _, halves = lattice.to_quads()
        return *lattice.divide(chosen, base, halves)[:2], chosen

    def assert_closed(self, base):
        info = diagnose.topology(base.triangles())
        self.assertEqual([info[key] for key in ("closed", "non_manifold_edges", "pinched_vertices", "components", "through_holes")], [True, 0, 0, 1, 0])
        self.assertAlmostEqual(base.triangles().volume, 12 * 12 * 2)

    def test_zones_are_divided_without_cracks(self):
        lattice, before = self.lattice, len(self.lattice.to_quads()[0].quads)
        for _ in range(3):
            centers = np.array([lattice.vertices[face].mean(axis=0) for face in lattice.faces])
            lattice, base, chosen = self.divide(lattice, (np.linalg.norm(centers - [6, 6, 2], axis=1) < 1).astype(float), 10**6)
            self.assertTrue(chosen.any())
            self.assert_closed(base)
        self.assertEqual(lattice.level.max(), 3)
        pairs = lattice.neighbours()
        self.assertEqual(abs(lattice.level[pairs[:, 0]] - lattice.level[pairs[:, 1]]).max(), 1)
        # Lontano non cambia nulla: si aggiungono quad solo lì attorno.
        self.assertLess(len(lattice.to_quads()[0].quads), 1.8 * before)

    def test_dividing_keeps_a_bumpy_surface(self):
        """Anche con quad storti la superficie resta la stessa: tornare indietro toglie sempre gli incroci."""
        base, _, halves = self.lattice.to_quads()
        base.vertices += np.random.default_rng(0).normal(scale=0.1, size=base.vertices.shape)
        chosen = self.lattice.choose((self.centers[:, 0] < 5).astype(float), 10**6)
        surface = base.triangles()
        for smaller in (self.lattice.divide(chosen, base, halves)[1], subdivide(base)):
            self.assertGreater(len(smaller.quads), 1.3 * len(base.quads))
            points = smaller.triangles().triangles_center
            gap = Reference(surface).tree.squared_distance(np.asarray(surface.vertices), np.asarray(surface.faces), points)[0]
            self.assertLess(np.sqrt(np.max(gap)), 1e-6)
            self.assertAlmostEqual(smaller.triangles().volume, surface.volume)

    def test_dividing_twice_does_not_cross_a_close_wall(self):
        """Accanto a facce già divise la diagonale dei quad cambia: dove la parete è sottilissima la faccia resta intera."""
        lattice, base, _ = self.divide(self.lattice, (np.abs(self.centers - [6, 6, 1]) < [2.5, 4, 2]).all(axis=1).astype(float), 10**6)
        # Lamina ondulata: sopra e sotto hanno gli stessi quad e le stesse onde, a distanza minima. Poi si divide solo sopra.
        bumps, place = np.random.default_rng(1).normal(scale=0.1, size=(100, 100)), np.round(base.vertices[:, :2] * 8).astype(int)
        base.vertices[:, 2] = base.vertices[:, 2] * 0.002 + bumps[place[:, 0], place[:, 1]]
        above = np.array([lattice.vertices[face][:, 2].min() == 2 for face in lattice.faces])
        halves, bent = lattice.to_quads()[2], (above & (lattice.level == 0)).astype(float)
        self.assertEqual(len(crossed_quads(base)), 0)
        self.assertGreater(len(crossed_quads(lattice.divide(lattice.choose(bent, 10**6), base, halves)[1])), 0)
        _, divided, limited = quad.divide(lattice, base, bent, 10**6)
        self.assertEqual(len(crossed_quads(divided)), 0)
        self.assertGreater(len(divided.quads), 1.2 * len(base.quads))
        self.assertFalse(limited)

    def test_the_limit_holds_and_the_worst_go_first(self):
        error = np.where(self.centers[:, 2] == 2, 1 + self.centers[:, 0], 0)
        for limit in (10**6, 3000, 1800):
            _, base, chosen = self.divide(self.lattice, error, limit)
            self.assertLessEqual(len(base.quads), limit)
            self.assert_closed(base)
        self.assertTrue(chosen.any())
        self.assertGreater(self.centers[chosen, 0].min(), 6)
        self.assertFalse(self.lattice.choose(error, 0).any())


class FitTest(unittest.TestCase):
    """La base prende la forma del modello."""

    def test_vertices_return_to_the_right_side_of_a_wall(self):
        # Parete spessa 0,2 con quad di lato 0,5: la faccia opposta è più vicina del vertice accanto.
        base = to_base(*grid())
        base.vertices[:, 2] *= 0.1
        top = np.isclose(base.vertices[:, 2], 0.2)
        inside = top & (abs(base.vertices[:, :2] - 6) < 5).all(axis=1)
        base.vertices[inside, 2] += np.random.default_rng(0).uniform(-0.15, 0.1, inside.sum())
        settled = fit.lay(base, Target(Reference(slab((12, 12, 0.2)))))
        np.testing.assert_allclose(settled.vertices[inside, 2], 0.2, atol=1e-6)

    def test_crossings_are_untied(self):
        # Un vertice spinto oltre la parete opposta: le sue facce la attraversano.
        base, target = to_base(*grid()), Target(Reference(slab()))
        base.vertices[np.linalg.norm(base.vertices - [6, 6, 2], axis=1).argmin(), 2] = -1
        self.assertGreater(len(crossed_quads(base)), 0)
        base = fit.untie(base, target, Links(base))
        self.assertEqual(len(crossed_quads(base)), 0)
        self.assertAlmostEqual(base.triangles().volume, 12 * 12 * 2, delta=0.5)

    def test_crossings_near_a_place_are_the_same(self):
        base = to_base(*grid())
        for place in ([2, 2, 2], [10, 10, 2]):
            base.vertices[np.linalg.norm(base.vertices - place, axis=1).argmin(), 2] = -1
        every = crossed_quads(base)
        middle = base.vertices[base.quads[every]].mean(axis=1)[:, 0] < 6
        np.testing.assert_array_equal(crossed_quads(base, every), every)
        np.testing.assert_array_equal(crossed_quads(base, every[middle][:1]), every[middle])
        self.assertTrue(0 < middle.sum() < len(every))

    def test_shifts_that_cross_are_stopped(self):
        base, target = to_base(*grid()), Target(Reference(slab()))
        moved = QuadMesh(base.vertices.copy(), base.quads)
        low, high = (np.linalg.norm(base.vertices - place, axis=1).argmin() for place in ([3, 3, 2], [9, 9, 2]))
        moved.vertices[low, 2], moved.vertices[high, 2] = -1, 3
        kept = fit.guard(base, moved, target, Links(base))
        self.assertEqual(len(crossed_quads(kept)), 0)
        self.assertGreater(kept.vertices[low, 2], 0)
        self.assertEqual(kept.vertices[high, 2], 3)  # questo non incrociava nulla

    def test_a_low_relief_and_its_edges_are_followed(self):
        """Un listello più stretto di due quad: proiettando soltanto resta scoperto."""
        vertices, polygons = grid(120)
        vertices[:, :2] /= 10
        bar = (vertices[:, 2] == 2) & (abs(vertices[:, 0] - 6) < 4) & (abs(vertices[:, 1] - 6.1) < 0.35)
        vertices[bar, 2] += 0.4
        model = QuadMesh(vertices, np.array(polygons)).triangles()
        target, base = Target(Reference(model)), to_base(*grid())
        flat = fit.lay(base, target)
        followed = fit.sharpen(fit.follow(flat, target), target)
        detailed = fit.dress(followed, target)
        found = [target.compare(surface)[1:] for surface in (flat, followed, detailed)]
        bent, distance = [(angle > quad.MAX_ANGLE).mean() for angle, _ in found], [gap.mean() for _, gap in found]
        self.assertLess(bent[1], 0.9 * bent[0])
        self.assertLess(distance[1], 0.6 * distance[0])
        self.assertLess(bent[2], 0.1 * bent[0])
        self.assertEqual(len(detailed.quads), 4 * len(base.quads))
        self.assertEqual(len(crossed_quads(detailed)), 0)
        self.assertAlmostEqual(detailed.triangles().volume / model.volume, 1, delta=0.005)

    def test_dividing_keeps_the_surface(self):
        base = to_base(*grid())
        smaller = subdivide(base)
        self.assertEqual(len(smaller.quads), 4 * len(base.quads))
        np.testing.assert_array_equal(smaller.vertices[: len(base.vertices)], base.vertices)
        info = diagnose.topology(smaller.triangles())
        self.assertTrue(info["closed"] and not info["non_manifold_edges"])
        self.assertAlmostEqual(info["volume_mm3"], 12 * 12 * 2)


def dumbbell():
    """Due sfere, di raggio 30 e 5, su pezzi separati, e una lastra sottile."""
    small, plate = icosphere(4, 5), box((40, 40, 1)).subdivide_to_size(1.5)
    small.apply_translation((50, 0, 0))
    plate.apply_translation((0, 80, 0))
    return concatenate([icosphere(5, 30), small, plate])


class DensityTest(unittest.TestCase):
    """La forma gonfiata: non serve Instant Meshes."""

    def test_thin_walls_grow(self):
        mesh = dumbbell()
        inflated = Inflated(mesh, 2, 4)
        plate = mesh.vertices[:, 1] > 50
        middle = plate & (abs(mesh.vertices[:, :2] - [0, 80]) < 15).all(axis=1)
        np.testing.assert_allclose(inflated.scale[~plate], 1, atol=1e-3)
        self.assertGreater(inflated.scale[middle].min(), 3)
        # Gli spigoli si allungano di quanto chiesto, e l'area aumenta come i quad.
        ends = mesh.edges_unique
        ratio = np.linalg.norm(np.diff(inflated.mesh.vertices[ends], axis=1)[:, 0], axis=1) / mesh.edges_unique_length
        np.testing.assert_allclose(np.percentile(ratio / inflated.scale[ends].mean(axis=1), [5, 95]), 1, atol=0.1)
        self.assertAlmostEqual(inflated.mesh.area / mesh.area / inflated.growth, 1, delta=0.05)

    def test_points_return_to_the_model(self):
        """Dove due pareti si attraversano, ogni punto torna su quella dei suoi vicini."""
        first, second = icosphere(4, 10), icosphere(4, 10)
        second.apply_translation((50, 0, 0))
        mesh = concatenate([first, second])
        inflated, half = Inflated(mesh, 2, 4), len(first.vertices)
        places = first.vertices * inflated.scale[0]
        inflated.mesh.vertices = np.vstack([places, places + [3, 0, 0]])
        points, fans = quad.to_fans(np.asarray(inflated.mesh.vertices), mesh.faces.tolist())
        points[: 2 * half] += np.random.default_rng(0).normal(scale=0.2, size=(2 * half, 3))
        wrong = {}
        for steps in (0, density.RESTORE_STEPS):
            with mock.patch.object(density, "RESTORE_STEPS", steps):
                found = inflated.restore(points, fans)
            wrong[steps > 0] = (np.linalg.norm(found[: 2 * half] - mesh.vertices, axis=1) > 2).mean()
        self.assertGreater(wrong[False], 0.01)
        self.assertLess(wrong[True], 0.1 * wrong[False])
        np.testing.assert_allclose(found[2 * half :], found[mesh.faces].mean(axis=1), atol=1e-9)


class RetryTest(unittest.TestCase):
    def test_a_lost_part_is_tried_again(self):
        """Se nel reticolo manca un pezzo intero si riprova; se manca sempre, resta il risultato migliore."""
        far = box((12, 12, 2)).subdivide().subdivide()
        near = far.copy()
        far.apply_translation((40, 0, 0))
        model = concatenate([near, far])
        vertices, polygons = grid()
        both = np.vstack([vertices, vertices + (40, 0, 0)]) - (6, 6, 1), polygons + [[i + len(vertices) for i in face] for face in polygons]
        half = vertices - (6, 6, 1), polygons
        for answers, tries, faces in (([both], 1, 2), ([half, both], 2, 2), ([half] * quad.MAX_TRIES, quad.MAX_TRIES, 1)):
            with mock.patch.object(quad, "instant_meshes", side_effect=answers):
                _, fans, tried = quad.make_grid(model, 2 * len(polygons))
            self.assertEqual((tried, len(np.unique(fans[:, 2]))), (tries, faces * len(polygons)))
        with mock.patch.object(quad, "instant_meshes", return_value=(np.zeros((0, 3)), [])), self.assertRaises(quad.QuadError):
            quad.make_grid(model, 100)


@unittest.skipUnless(HAS_PACKAGE, "manca pyinstantmeshes")
class InstantMeshesTest(unittest.TestCase):
    def test_shapes(self):
        ring, can = torus(30, 10, major_sections=200, minor_sections=80), cylinder(10, 40, sections=120).subdivide_to_size(1.5)
        for mesh, holes in ((icosphere(5, 30), 0), (ring, 1), (can, 0)):
            base, info = quad.make_base(mesh, Target(Reference(mesh)), 4000, even=True)
            self.assertEqual([info[key] for key in ("closed", "non_manifold_edges", "pinched_vertices", "components", "through_holes")], [True, 0, 0, 1, holes])
            self.assertAlmostEqual(len(base.quads), 4000, delta=800)
            self.assertGreater(info["regular_vertices_ratio"], 0.95)
            self.assertEqual((info["self_intersecting_faces"], info["lost_ratio"]), (0, 0))
            self.assertLess(info["p99_mm"], 0.4 * info["side_mm"])
            self.assertAlmostEqual(info["volume_mm3"] / mesh.volume, 1, delta=0.02)
            sides = np.linalg.norm(base.vertices[base.quads] - base.vertices[np.roll(base.quads, -1, axis=1)], axis=2)
            self.assertLess(sides.std() / sides.mean(), 0.25)

    def test_sides_follow_the_shape(self):
        # Su un cilindro inclinato i lati corrono lungo l'asse e attorno, non in diagonale.
        can, turn = cylinder(10, 60, sections=96).subdivide_to_size(1.5), rotation_matrix(0.7, [1, 2, 3])
        can.apply_transform(turn)
        base, _ = quad.make_base(can, Target(Reference(can)), 3000, even=True)
        corners = (base.vertices @ turn[:3, :3])[base.quads]
        middle, along = corners.mean(axis=1), quad.unit(corners[:, 1] + corners[:, 2] - corners[:, 0] - corners[:, 3])[:, 2]
        wall = (abs(middle[:, 2]) < 27) & (np.hypot(middle[:, 0], middle[:, 1]) > 9)
        angle = np.degrees(np.arccos(np.clip(abs(along[wall]), 0, 1)))
        self.assertGreater((np.minimum(angle, 90 - angle) < 15).mean(), 0.9)

    def test_quads_are_denser_where_the_normals_differ(self):
        # Due sfere e una lastra più sottile dei quad: la sfera grande è già ben descritta da quelli di partenza.
        mesh, steps = dumbbell(), []
        base, info = quad.make_base(mesh, Target(Reference(mesh)), 6000, show=steps.append)
        self.assertEqual(
            [info[key] for key in ("closed", "non_manifold_edges", "pinched_vertices", "components", "through_holes", "self_intersecting_faces")],
            [True, 0, 0, 3, 0, 0],
        )
        self.assertLessEqual(len(base.quads), 6000)
        corners = base.vertices[base.quads]
        sides, middle = np.linalg.norm(corners - np.roll(corners, -1, axis=1), axis=2).mean(axis=1), corners.mean(axis=1)
        big = np.median(sides[(middle[:, 0] < 31) & (middle[:, 1] < 50)])
        self.assertLess(np.median(sides[middle[:, 0] > 40]), 0.7 * big)
        self.assertLess(np.median(sides[middle[:, 1] > 50]), 0.7 * big)
        bent = [step["bent_ratio"] for step in steps if "bent_ratio" in step]
        self.assertGreater(len(bent), 1)
        self.assertLess(bent[-1], bent[0])

    def test_the_start_closest_to_the_model_is_kept(self):
        mesh, steps = icosphere(5, 50), []
        target = Target(Reference(mesh))
        quad.make_start(mesh, target, 2000, 4000, steps.append)
        self.assertEqual(len(steps), 1)  # il primo reticolo ha già i fori e i pezzi del modello
        steps.clear()
        with mock.patch.object(quad, "topology", side_effect=[{"through_holes": 0}, *({"components": 1, "through_holes": holes} for holes in (3, 1, 2))]):
            _, _, info = quad.make_start(mesh, target, 2000, 4000, steps.append)
        self.assertEqual((len(steps), info["wall_quads"]), (3, quad.WALL_QUADS[1]))

    def test_number_of_even_quads_follows_the_shape(self):
        ball, seen = icosphere(5, 50), []
        target = Target(Reference(ball))
        quad.make_base(ball, target, even=True, show=seen.append)
        self.assertEqual(len(seen), 1)  # una sfera è già ben descritta dalla base più leggera
        with mock.patch.object(quad, "MAX_DEVIATION", 0), mock.patch.object(quad, "EVEN_STEPS", (400, 1200)):
            base, info = quad.make_base(ball, target, even=True, show=seen.append)
        self.assertEqual(len(seen), 3)
        self.assertAlmostEqual(info["quads"], 1200, delta=200)
        self.assertEqual(len(base.quads), info["quads"])

    def test_errors_do_not_stop_the_program(self):
        with mock.patch.object(quad, "SCRIPT", "raise RuntimeError('prova')"), self.assertRaisesRegex(quad.QuadError, "prova"):
            quad.instant_meshes(np.eye(3), np.array([[0, 1, 2]]), 10)
        with mock.patch.object(quad, "SCRIPT", "import os; os._exit(3)"), self.assertRaisesRegex(quad.QuadError, "codice 3"):
            quad.instant_meshes(np.eye(3), np.array([[0, 1, 2]]), 10)


class CommandTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def run_job(self, mesh, *options):
        mesh.export(self.folder / "prova.obj")
        output = io.StringIO()
        with contextlib.redirect_stdout(output), mock.patch("meshclean.cli.main.open_review"):
            self.assertEqual(main([str(self.folder / "prova.obj"), "--target", "sculpt", "-o", str(self.folder), *options]), 0)
        return json.loads((self.folder / "prova_report.json").read_text(encoding="utf-8")), output.getvalue()

    @unittest.skipUnless(HAS_PACKAGE, "manca pyinstantmeshes")
    def test_base_is_written_and_shown(self):
        report, _ = self.run_job(torus(3, 1, major_sections=160, minor_sections=60), "--quads", "2000", "--review")
        path = Path(report["quad_base"])
        self.assertEqual(path.name, "prova_quads.obj")
        lines = path.read_text().splitlines()
        faces = np.array([line.split()[1:] for line in lines if line.startswith("f ")], dtype=int)
        self.assertEqual(faces.shape, (report["quads"]["quads"], 4))
        detailed = Path(report["quad_detailed"])
        self.assertEqual(detailed.name, "prova_detailed.obj")
        self.assertEqual(sum(line.startswith("f ") for line in detailed.read_text().splitlines()), 4 * len(faces))
        self.assertEqual(report["detailed"]["quads"], 4 * len(faces))
        self.assertLess(report["detailed"]["mean_mm"], report["quads"]["mean_mm"])
        # Sovrapposta al riferimento, che ha lo stesso orientamento.
        points = np.array([line.split()[1:] for line in lines if line.startswith("v ")], dtype=float)
        np.testing.assert_allclose(np.ptp(points, axis=0), [100, 100, 25], atol=0.5)
        # La pagina conta che i triangoli i e i + Q formino il quad i.
        scene = json.loads((self.folder / "prova_review" / "scene.json").read_text(encoding="utf-8"))
        view = scene["views"][-1]
        self.assertEqual((view["name"], view["triangles"], view["base"]["quads"]), ("quads", 2 * len(faces), len(faces)))
        triangles = np.load(self.folder / "prova_review" / "quads_faces.npy")
        np.testing.assert_array_equal(np.column_stack([triangles[: len(faces)], triangles[len(faces):, 2]]), faces - 1)
        path.unlink()
        with contextlib.redirect_stdout(io.StringIO()):
            job.rebuild(self.folder / "prova_review")
        self.assertTrue(path.exists())

    def test_without_the_package_the_other_files_remain(self):
        with mock.patch.object(quad, "is_available", return_value=False):
            report, output = self.run_job(icosphere(3, 5))
        self.assertFalse({"quad_base", "quad_detailed", "detailed"} & set(report))
        self.assertIn("pyinstantmeshes", report["quads"]["error"])
        self.assertIn("ATTENZIONE: la base a quad non è stata fatta", output)
        self.assertTrue(Path(report["output"]).exists() and Path(report["light_copy"]).exists())

    def test_counts_are_explained(self):
        info = {"quads": 5000, "limited": True, "side_mm": 1, "side_range_mm": [0.5, 2], "regular_vertices_ratio": 0.9, "components": 1, "through_holes": 4}
        info |= {"bent_ratio": 0.01, "mean_mm": 0.01, "p99_mm": 0.1, "max_mm": 1, "self_intersecting_faces": 0}
        for holes, wanted, expected in ((4, 2, "unirle o spezzarle"), (1, 2, "si perdono"), (2, 2, None), (None, 2, "non si possono contare"), (3, None, None)):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                show_base({**info, "through_holes": holes}, {"components": 1, "through_holes": wanted})
            self.assertIn("5000, il massimo ammesso", output.getvalue())
            line = next(line for line in output.getvalue().splitlines() if "fori passanti" in line)
            self.assertIn(expected or str(holes), line)
            self.assertEqual("modello" in line, holes is not None and wanted is not None and holes != wanted)

    def test_options_that_do_not_fit(self):
        for wanted in (["--quads", "5000"], ["--even-quads"]):
            for options in (["--size", "50"], ["--target", "sculpt", "--no-decimate"]):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    main(["prova.obj", *wanted, *options])


if __name__ == "__main__":
    unittest.main()
