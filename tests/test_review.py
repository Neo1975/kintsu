"""Confronto dei fori prima e dopo il voxel, scelte salvate e pagina di revisione."""

import json
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path
from unittest import mock

import numpy as np
from trimesh.creation import icosphere
from trimesh.util import concatenate

from meshclean.cli.main import main
from meshclean.cli.job import rebuild
from meshclean.core import diagnose, voxel
from meshclean.core.errors import MeshcleanError
from meshclean.review import data
from meshclean.review.server import ReviewServer
from tests.shapes import ball_with_handles, drilled_plate, from_distance


def inspect(mesh, known=()):
    info = diagnose.topology(mesh)
    info.update(diagnose.through_holes(mesh, info, 1.0, known))
    return info


def unpack(body):
    n, faces = np.frombuffer(body, "<u4", 2)
    vertices, normals = np.frombuffer(body, "<f4", n * 6, 8).reshape(2, n, 3)
    return vertices, normals, np.frombuffer(body, "<u4", faces * 3, 8 + n * 24).reshape(-1, 3)


class CompareTest(unittest.TestCase):
    def compare(self, mesh, size):
        before = inspect(mesh)
        result, _ = voxel.voxel_remesh(mesh, size)
        after = inspect(result)
        diagnose.mark_new_holes(mesh, before, after, size)
        return before["through_holes"], [hole["new"] for hole in after["through_hole_list"]]

    def test_fused_gap_makes_a_new_hole(self):
        self.assertEqual(self.compare(ball_with_handles(0.07), 0.2), (2, [False, True, False]))

    def test_new_hole_without_any_before(self):
        def distance(x, y, z):
            ring = np.sqrt((np.hypot(x, y) - 5) ** 2 + z * z) - 1
            return np.maximum(ring, -np.maximum(abs(y) - 0.05, -x))

        self.assertEqual(self.compare(from_distance(distance, [-6.2] * 3, [6.2] * 3, 0.05), 0.3), (0, [True]))

    def test_long_tunnel_is_the_same_hole(self):
        # Il punto più stretto può cadere ovunque lungo il tunnel: la posizione non basta.
        def distance(x, y, z):
            return np.maximum(np.max([abs(x) - 15, abs(y) - 3, abs(z) - 3], axis=0), 0.6 - np.hypot(y, z))

        self.assertEqual(self.compare(from_distance(distance, [-15, -3, -3], [15, 3, 3], 0.1), 0.25), (1, [False]))

    def test_wall_tells_a_thin_bridge(self):
        bridge = inspect(ball_with_handles())["through_hole_list"][1]
        self.assertAlmostEqual(bridge["wall_mm"], 0.6, delta=0.05)
        # Foro da 4 mm al centro di una lastra larga 12: ai lati restano 4 mm.
        hole = inspect(drilled_plate([(0, 0, 4)]))["through_hole_list"][0]
        self.assertAlmostEqual(hole["wall_mm"], 4, delta=0.1)


class ChoicesTest(unittest.TestCase):
    def test_choices_are_found_again_even_at_another_size(self):
        mesh = drilled_plate([(-8, 2, 0.8), (3, 0, 4)])
        holes = inspect(mesh)["through_hole_list"]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "c.json"
            self.assertEqual(data.load_choices(path, 30), ([], []))
            wanted = [{**hole, "defect": not hole["defect"], "chosen": True} for hole in holes]
            data.save_choices(path, 60, [{**hole, "center_mm": [2 * x for x in hole["center_mm"]], "diameter_mm": 2 * hole["diameter_mm"]} for hole in wanted])
            info = inspect(mesh, data.load_choices(path, 30)[0])
            self.assertEqual(data.mark_choices(info["through_hole_list"]), 2)
            self.assertEqual([hole["defect"] for hole in info["through_hole_list"]], [False, True])
            info.update(non_orientable_shells=0, self_intersecting_faces=0, inner_shells=0)
            diagnose.set_verdict(info)
            self.assertEqual(info["defects"], ["1 fori passanti da chiudere"])
            path.write_text("{")
            with self.assertRaises(MeshcleanError):
                data.load_choices(path, 30)

    def test_choice_survives_when_the_hole_was_measured_elsewhere_in_its_tunnel(self):
        # Due tunnel vicini lunghi 6 mm: le scelte furono salvate a 5 mm dagli anelli di oggi.
        # Al centro di uno galleggia una briciola.
        crumb = icosphere(1, 0.2)
        crumb.apply_translation([-2, 0, 2.5])
        other = crumb.copy()
        other.apply_translation([0, 0, -5])
        mesh = concatenate([drilled_plate([(-2, 0, 1.6), (0.5, 0, 1.6)], size=(24, 8, 6)), crumb, other])
        known = []
        for hole in inspect(mesh)["through_hole_list"]:
            x, _, z = hole["center_mm"]
            known.append({"center_mm": [x, 0, 2.5 if z < 0 else -2.5], "diameter_mm": 1.6, "defect": x < -1})
        known.append({"center_mm": [9, 3, 0], "diameter_mm": 1.6, "defect": True})  # qui non c'è nessun foro
        again = inspect(mesh, known)["through_hole_list"]
        self.assertEqual(data.mark_choices(again), 2)
        self.assertEqual([hole["defect"] for hole in sorted(again, key=lambda hole: hole["center_mm"][0])], [True, False])


class LightTest(unittest.TestCase):
    def test_light_copy_keeps_the_shape(self):
        ball = icosphere(6, 10)
        vertices, normals, faces, _ = data.lighten(np.asarray(ball.vertices), np.asarray(ball.faces), target=10_000)
        self.assertLess(len(faces), 15_000)
        self.assertGreater(len(faces), 3_000)
        np.testing.assert_allclose(np.linalg.norm(vertices, axis=1), 10, atol=0.1)
        np.testing.assert_allclose((normals * vertices).sum(axis=1), 10, atol=0.1)


class PageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.out = Path(cls.temporary.name)
        cls.source = cls.out / "prova.stl"
        cls.mesh = ball_with_handles()
        cls.mesh.export(cls.source)
        with mock.patch("meshclean.cli.main.open_review") as opened:
            assert main([str(cls.source), "--size", "22", "--diagnose", "--review", "-o", str(cls.out)]) == 0
        cls.folder = opened.call_args.args[0]
        cls.server = ReviewServer(cls.folder, rebuild)
        cls.thread = threading.Thread(target=cls.server.serve_forever)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.thread.join()
        cls.server.server_close()
        cls.server.details.clear()  # su Windows i file aperti non si cancellano
        cls.temporary.cleanup()

    def ask(self, method, path, body=None, **headers):
        connection = HTTPConnection("127.0.0.1", self.server.server_port, timeout=30)
        connection.request(method, path, json.dumps(body) if body is not None else None, headers)
        response = connection.getresponse()
        result = response.status, response.read(), response.headers
        connection.close()
        return result

    def test_page_and_files(self):
        for path, kind in (("/", "text/html"), ("/app.js", "text/javascript"), ("/vendor/three.module.js", "text/javascript")):
            status, body, headers = self.ask("GET", path)
            self.assertEqual((status, headers["Content-Type"].split(";")[0]), (200, kind))
            self.assertTrue(body)
        self.assertEqual(self.ask("GET", "/../server.py")[0], 404)
        self.assertEqual(self.ask("GET", "/%2e%2e/server.py")[0], 404)

    def test_other_sites_are_refused(self):
        self.assertEqual(self.ask("GET", "/scene", Host="esempio.it")[0], 403)
        self.assertEqual(self.ask("POST", "/choose", {"hole": 0, "defect": False}, Origin="http://esempio.it")[0], 403)

    def test_patch_is_full_resolution(self):
        hole = json.loads(self.ask("GET", "/scene")[1])["views"][0]["holes"][0]
        x, y, z = hole["center_mm"]
        status, body, headers = self.ask("GET", f"/patch?view=original&x={x}&y={y}&z={z}&r=2")
        self.assertEqual((status, float(headers["X-Radius"])), (200, 2))
        vertices, normals, faces = unpack(body)
        full = np.load(self.folder / "original_vertices.npy")
        inside = (np.linalg.norm(full - [x, y, z], axis=1) <= 2).sum()
        self.assertEqual((np.linalg.norm(vertices - np.float32([x, y, z]), axis=1) <= 2).sum(), inside)
        self.assertLess(faces.max(), len(vertices))
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-5)
        for query in ("view=altro&x=0&y=0&z=0&r=1", "view=original&x=nan&y=0&z=0&r=1", "view=original"):
            self.assertEqual(self.ask("GET", f"/patch?{query}")[0], 400)

    def test_choice_is_saved_and_used_by_the_next_run(self):
        self.assertEqual(json.loads(self.ask("POST", "/choose", {"hole": 0, "defect": False})[1]), {"defect": False, "chosen": True})
        self.assertEqual(self.ask("POST", "/choose", {"hole": 9, "defect": True})[0], 400)
        self.assertEqual(self.ask("POST", "/choose", {"hole": -1, "defect": True})[0], 400)
        self.assertEqual(main([str(self.source), "--size", "22", "--diagnose", "-o", str(self.out)]), 0)
        report = json.loads((self.out / "prova_report.json").read_text(encoding="utf-8"))
        first = report["diagnosis"]["through_hole_list"][0]
        self.assertEqual((first["small"], first["defect"]), (True, False))
        self.assertNotIn("loop", first)
        # Tornando alla scelta automatica non resta niente di salvato.
        self.assertEqual(json.loads(self.ask("POST", "/choose", {"hole": 0, "defect": None})[1]), {"defect": True, "chosen": False})
        self.assertEqual(json.loads((self.out / "prova_choices.json").read_text())["holes"], [])

    def test_size_is_needed_for_a_file(self):
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            main([str(self.source)])

    def test_folder_without_review(self):
        self.assertEqual(main([str(self.out)]), 1)


if __name__ == "__main__":
    unittest.main()
