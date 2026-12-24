"""Riparazione locale: incroci, vertici strozzati e chiusura dei fori scelti."""

import contextlib
import io
import json
import tempfile
import threading
import time
import unittest
from http.client import HTTPConnection
from pathlib import Path
from unittest import mock

import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter
from trimesh.creation import icosphere

from meshclean.cli.job import close_chosen, rebuild
from meshclean.cli.main import main
from meshclean.core import diagnose, repair
from meshclean.review.server import ReviewServer
from tests.shapes import ball_with_handles, drilled_plate, from_distance


def cracked_block(seed):
    """Blocco con una fessura irregolare: decine di tunnel minuscoli e qualche faccia incrociata."""
    random = np.random.default_rng(seed)
    gap, height = (gaussian_filter(random.normal(size=(120, 120)), width, mode="wrap") for width in (2.2, 6))
    gap, height = 0.12 * gap / gap.std() + 0.04, 0.4 * height / height.std()

    def distance(x, y, z):
        at = np.round(x / 0.1).astype(int) % 120, np.round(y / 0.1).astype(int) % 120
        return np.maximum(np.max([abs(x) - 5, abs(y) - 5, abs(z) - 2], axis=0), gap[at] - abs(z - height[at]))

    mesh = from_distance(distance, [-5, -5, -2], [5, 5, 2], 0.1)
    trimesh.smoothing.filter_taubin(mesh, iterations=6)
    mesh.vertices += random.normal(scale=0.004, size=mesh.vertices.shape)
    return mesh


class RepairTest(unittest.TestCase):
    def close(self, mesh, limit=1.0):
        before = diagnose.diagnose(mesh, 0.6, limit)
        result, left, closed = close_chosen(mesh, before, limit)
        after = diagnose.diagnose(result, 0.6, limit)
        self.assertTrue(after["closed"])
        self.assertEqual(after["non_manifold_edges"] + after["pinched_vertices"], 0)
        self.assertEqual(after["self_intersecting_faces"], 0)
        self.assertEqual(after["through_holes"], before["through_holes"] - len(closed))
        self.assertEqual(after["through_holes"], len(left))
        return before, after, result, left

    def test_only_chosen_holes_are_closed_and_filled(self):
        mesh = drilled_plate([(-12, 0, 0.5), (-8, 2, 0.8), (-3, -1, 1.2), (3, 0, 4)])
        before, after, result, left = self.close(mesh)
        np.testing.assert_allclose([hole["diameter_mm"] for hole in left], [1.2, 4], atol=0.05)
        # I tunnel si riempiono: non restano due pozzetti con un velo in mezzo.
        filled = np.pi / 4 * (0.5**2 + 0.8**2) * 3
        self.assertAlmostEqual(after["volume_mm3"] - before["volume_mm3"], filled, delta=0.15 * filled)
        # Lontano dai fori chiusi i vertici sono gli stessi.
        far = mesh.vertices[mesh.vertices[:, 0] > -5]
        kept = result.vertices[result.vertices[:, 0] > -5]
        np.testing.assert_array_equal(far[np.lexsort(far.T)], kept[np.lexsort(kept.T)])
        for hole in left:
            np.testing.assert_allclose(result.vertices[hole["loop_index"]], hole["loop"])

    def test_wide_hole_can_be_closed(self):
        _, after, _, _ = self.close(drilled_plate([(3, 0, 4)]), 5.0)
        self.assertEqual(after["through_holes"], 0)
        self.assertAlmostEqual(after["volume_mm3"], 1080, delta=2)

    def test_curved_and_crowded_tunnels(self):
        _, _, _, left = self.close(ball_with_handles())
        self.assertGreater(left[0]["diameter_mm"], 5)
        self.close(drilled_plate([(0.4 * x, 0.4 * y, 0.17) for x in range(-2, 3) for y in range(-2, 3)]))

    def test_messy_crack(self):
        mesh = cracked_block(1)
        info = diagnose.inspect(mesh, 0.6)
        self.assertGreater(info["self_intersecting_faces"], 100)
        fixed, metrics = repair.untangle(mesh, info["crossed_faces"], info["flat_faces"])
        self.assertEqual(metrics["spots_failed"], 0)
        self.assertLessEqual(metrics["max_shift_mm"], repair.MAX_SHIFT_MM)
        # Con una soglia bassa ne restano alcuni: devono essere quelli dell'elenco iniziale.
        before = diagnose.diagnose(fixed, 0.6, 0.25)
        self.assertTrue(before["through_holes_reliable"])
        with mock.patch("meshclean.cli.job.repair.close_holes", side_effect=repair.close_holes) as passes:
            _, after, _, left = self.close(fixed, 0.25)
        self.assertEqual(passes.call_count, 1)
        self.assertTrue(after["through_holes_reliable"])
        wanted = [hole["diameter_mm"] for hole in before["through_hole_list"] if not hole["small"]]
        self.assertGreater(len(wanted), 0)
        self.assertEqual(sorted(hole["diameter_mm"] for hole in left), sorted(wanted))

    def test_interrupted_loop_is_measured_again(self):
        # Un tunnel stretto sbuca nel punto più stretto di uno largo: chiuderlo ne rovina l'anello.
        def distance(x, y, z):
            solid = np.max([abs(x) - 5, abs(y) - 4, abs(z) - 3], axis=0)
            wide = 0.8 * (1 + 0.35 * z * z - np.hypot(x, y))
            side = np.where(x > 0, 0.35 - np.hypot(y, z), -1)
            far = 0.4 - np.hypot(x + 3.5, y + 2)
            return np.max([solid, wide, side, far], axis=0)

        mesh = from_distance(distance, [-5, -4, -3], [5, 4, 3], 0.1)
        before = diagnose.diagnose(mesh, 0.6, 1.0)
        for hole in before["through_hole_list"]:
            hole["loop"] = np.round(hole["loop"], 4)  # come quando si ripara dalla pagina
        narrow, far, wide = before["through_hole_list"]
        far["defect"] = False  # scelta dell'utente: va rispettata anche dopo la nuova misura
        with mock.patch("meshclean.core.repair.reroute", return_value=None), \
             mock.patch("meshclean.cli.job.diagnose.through_holes", side_effect=diagnose.through_holes) as measured:
            result, left, closed = close_chosen(mesh, before, 1.0)
        self.assertEqual(measured.call_count, 1)
        self.assertEqual(["loop_index" in hole for hole in measured.call_args.args[3]], [True, False])
        self.assertEqual(len(closed), 1)
        self.assertAlmostEqual(closed[0]["diameter_mm"], narrow["diameter_mm"])
        self.assertEqual([hole["defect"] for hole in left], [False, False])
        self.assertAlmostEqual(left[0]["diameter_mm"], far["diameter_mm"])
        self.assertAlmostEqual(left[1]["diameter_mm"], wide["diameter_mm"], delta=0.05)
        self.assertEqual(diagnose.topology(result)["through_holes"], 2)

    def test_pinched_vertices_are_split(self):
        ball = icosphere(3, 5)
        n, tip = len(ball.vertices), np.argmax(ball.vertices[:, 0])
        mirrored = ball.vertices * [-1, 1, 1] + [2 * ball.vertices[tip, 0], 0, 0]
        faces = np.concatenate([ball.faces, ball.faces[:, ::-1] + n])
        faces[faces == tip + n] = tip
        mesh = trimesh.Trimesh(np.concatenate([ball.vertices, mirrored]), faces, process=False)
        self.assertEqual(diagnose.topology(mesh)["pinched_vertices"], 1)
        fixed, metrics = repair.untangle(mesh, np.zeros(0, int), np.zeros(0, int))
        self.assertEqual(metrics["pinches_split"], 1)
        info = diagnose.topology(fixed)
        self.assertEqual((info["pinched_vertices"], info["components"]), (0, 2))

    def test_crossing_parts_are_not_deformed(self):
        box = trimesh.creation.box((10, 10, 10))
        mesh = trimesh.util.concatenate([box, box.copy().apply_translation([5, 3, 2])])
        info = diagnose.inspect(mesh, 0.6)
        fixed, metrics = repair.untangle(mesh, info["crossed_faces"], info["flat_faces"])
        self.assertGreater(metrics["spots_failed"], 0)
        np.testing.assert_allclose(fixed.vertices, mesh.vertices)


class CommandTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.out = Path(temporary.name)
        self.source = self.out / "prova.stl"
        ball_with_handles().export(self.source)

    def run_cli(self, *options):
        text = io.StringIO()
        with contextlib.redirect_stdout(text), mock.patch("meshclean.cli.main.open_review"):
            self.assertEqual(main([str(self.source), "--size", "22", "-o", str(self.out), *options]), 0)
        return json.loads((self.out / "prova_report.json").read_text(encoding="utf-8")), text.getvalue()

    def test_healthy_result_skips_the_voxel(self):
        report, text = self.run_cli()
        self.assertEqual(report["repair"], {"holes_closed": 1, "holes_failed": 0, "inner_shells_removed": 0})
        self.assertNotIn("voxel", report)
        self.assertIn("Il voxel remesh non serve", text)
        self.assertTrue(report["result"]["healthy"])
        written = trimesh.load_mesh(self.out / "prova_repaired.stl")
        self.assertTrue(written.is_watertight)
        self.assertEqual(diagnose.topology(written)["through_holes"], 1)

    def test_shell_inside_the_solid_is_removed(self):
        crumb = icosphere(2, 0.1)
        trimesh.util.concatenate([ball_with_handles(), crumb]).export(self.source)
        report, _ = self.run_cli()
        self.assertEqual(report["repair"]["inner_shells_removed"], 1)
        self.assertNotIn("voxel", report)
        self.assertEqual((report["result"]["components"], report["result"]["through_holes"]), (1, 1))

    def test_voxel_can_be_forced(self):
        report, _ = self.run_cli("--voxel", "0.3")
        self.assertEqual(report["voxel"]["voxel_mm"], 0.3)
        self.assertTrue((self.out / "prova_voxel.stl").is_file())

    def test_page_applies_new_choices(self):
        self.run_cli("--review")
        server = ReviewServer(self.out / "prova_review", rebuild)
        thread = threading.Thread(target=server.serve_forever)
        thread.start()

        def ask(method, path, body=None):
            connection = HTTPConnection("127.0.0.1", server.server_port, timeout=60)
            connection.request(method, path, json.dumps(body) if body else None)
            answer = connection.getresponse()
            self.assertEqual(answer.status, 200)
            return json.loads(answer.read())

        try:
            scene = ask("GET", "/scene")
            self.assertEqual((scene["applied"], len(scene["views"][-1]["holes"])), ([True, False], 1))
            # Si scambiano le scelte: resta il tunnel e si chiude il foro largo.
            ask("POST", "/choose", {"hole": 0, "defect": False})
            ask("POST", "/choose", {"hole": 1, "defect": True})
            with contextlib.redirect_stdout(io.StringIO()):
                ask("POST", "/apply")
                deadline = time.monotonic() + 60
                while ask("GET", "/status")["state"] == "working" and time.monotonic() < deadline:
                    time.sleep(0.2)
            self.assertEqual(ask("GET", "/status"), {"state": "idle", "error": None})
            scene = ask("GET", "/scene")
            self.assertEqual(scene["applied"], [False, True])
            left = scene["views"][-1]["holes"]
            self.assertEqual(len(left), 1)
            self.assertAlmostEqual(left[0]["diameter_mm"], 0.7, delta=0.1)
        finally:
            server.shutdown()
            thread.join()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
