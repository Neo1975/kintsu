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
from meshclean.core import diagnose, quad
from meshclean.core.deviation import Reference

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


class RepairTest(unittest.TestCase):
    """Reticoli costruiti a mano: non serve Instant Meshes."""

    def repair(self, vertices, polygons):
        vertices, fans = quad.to_fans(vertices, polygons)
        fans = quad.drop_tangles(fans, len(vertices))
        vertices, fans, _ = quad.split_pinches(vertices, fans)
        vertices, fans, tears = quad.close_tears(vertices, fans)
        vertices, fans, _ = quad.split_pinches(vertices, fans)
        return quad.drop_scraps(quad.to_quads(vertices, fans), 0.5), tears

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

    def test_vertices_return_to_the_right_side_of_a_wall(self):
        # Parete spessa 0,2 con quad di lato 0,5: la faccia opposta è più vicina del vertice accanto.
        vertices, polygons = grid()
        base, _ = self.repair(vertices, polygons)
        base.vertices[:, 2] *= 0.1
        wall = box((12, 12, 0.2))
        wall.apply_translation((6, 6, 0.1))
        top = np.isclose(base.vertices[:, 2], 0.2)
        inside = top & (abs(base.vertices[:, :2] - 6) < 5).all(axis=1)
        base.vertices[inside, 2] += np.random.default_rng(0).uniform(-0.15, 0.1, inside.sum())
        settled = quad.settle(base, Reference(wall))
        np.testing.assert_allclose(settled.vertices[inside, 2], 0.2, atol=1e-6)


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
            base, info = quad.quad_remesh(mesh, Reference(mesh), 4000)
            self.assertEqual([info[key] for key in ("closed", "non_manifold_edges", "pinched_vertices", "components", "through_holes")], [True, 0, 0, 1, holes])
            self.assertAlmostEqual(len(base.quads), 4000, delta=800)
            self.assertGreater(info["regular_vertices_ratio"], 0.95)
            self.assertEqual((info["self_intersecting_faces"], info["lost_ratio"]), (0, 0))
            self.assertLess(info["p99_mm"], 0.4 * info["side_mm"])
            self.assertAlmostEqual(info["volume_mm3"] / mesh.volume, 1, delta=0.02)
            sides = np.linalg.norm(base.vertices[base.quads] - base.vertices[np.roll(base.quads, -1, axis=1)], axis=2)
            self.assertLess(sides.std() / sides.mean(), 0.2)

    def test_sides_follow_the_shape(self):
        # Su un cilindro inclinato i lati corrono lungo l'asse e attorno, non in diagonale.
        can, turn = cylinder(10, 60, sections=96).subdivide_to_size(1.5), rotation_matrix(0.7, [1, 2, 3])
        can.apply_transform(turn)
        base, _ = quad.quad_remesh(can, Reference(can), 3000)
        corners = (base.vertices @ turn[:3, :3])[base.quads]
        middle, along = corners.mean(axis=1), quad.unit(corners[:, 1] + corners[:, 2] - corners[:, 0] - corners[:, 3])[:, 2]
        wall = (abs(middle[:, 2]) < 27) & (np.hypot(middle[:, 0], middle[:, 1]) > 9)
        angle = np.degrees(np.arccos(np.clip(abs(along[wall]), 0, 1)))
        self.assertGreater((np.minimum(angle, 90 - angle) < 15).mean(), 0.9)

    def test_number_of_quads_follows_the_shape(self):
        ball, seen = icosphere(5, 50), []
        quad.make_base(ball, Reference(ball), show=seen.append)
        self.assertEqual(len(seen), 1)  # una sfera è già ben descritta dalla base più leggera
        with mock.patch.object(quad, "MAX_DEVIATION", 0), mock.patch.object(quad, "QUAD_STEPS", (400, 1200)):
            base, info = quad.make_base(ball, Reference(ball), show=seen.append)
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
        self.assertNotIn("quad_base", report)
        self.assertIn("pyinstantmeshes", report["quads"]["error"])
        self.assertIn("ATTENZIONE: la base a quad non è stata fatta", output)
        self.assertTrue(Path(report["output"]).exists() and Path(report["light_copy"]).exists())

    def test_options_that_do_not_fit(self):
        for options in (["--size", "50"], ["--target", "sculpt", "--no-decimate"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["prova.obj", "--quads", "5000", *options])


if __name__ == "__main__":
    unittest.main()
