"""Chiusura dei buchi nelle mesh aperte."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh
from trimesh.creation import annulus, box, icosphere

from meshclean.cli.main import main
from meshclean.core import diagnose, fill
from meshclean.core.io import normalize
from tests.shapes import drilled_plate


def keep(mesh, chosen):
    """La mesh con le sole facce il cui centro soddisfa la condizione."""
    result = trimesh.Trimesh(mesh.vertices, mesh.faces[chosen(mesh.triangles_center)], process=False)
    result.remove_unreferenced_vertices()
    return result


def refined(mesh, times):
    for _ in range(times):
        mesh = mesh.subdivide()
    return mesh


class FillTest(unittest.TestCase):
    def fill(self, mesh, crossed=0):
        before = np.asarray(mesh.vertices, dtype=np.float32)
        result, metrics = fill.fill_holes(mesh)
        info = diagnose.diagnose(result, 0.6, 1.0)
        self.assertTrue(info["closed"])
        self.assertEqual(info["non_manifold_edges"], 0)
        self.assertLessEqual(info["self_intersecting_faces"], crossed)
        self.assertGreater(info["volume_mm3"], 0)
        if not metrics["scraps_removed"]:  # la superficie presente non si muove
            np.testing.assert_array_equal(result.vertices[: len(before)], before)
        return info, metrics

    def test_flat_base_is_closed_flat(self):
        for times in (0, 3, 7):  # 4, 32 e 512 lati: con tanti si ritagliano prima i triangoli facili
            info, metrics = self.fill(keep(refined(box((10, 10, 10)), times), lambda c: c[:, 2] < 4.999))
            self.assertAlmostEqual(info["volume_mm3"], 1000, places=2)
            self.assertAlmostEqual(metrics["filled"][0]["area_mm2"], 100, places=3)
            np.testing.assert_allclose(metrics["filled"][0]["axis"], [0, 0, 1], atol=1e-6)

    def test_jagged_rim(self):
        ball = icosphere(6, 10)
        info, _ = self.fill(keep(ball, lambda c: c[:, 2] + 0.4 * np.sin(5 * np.arctan2(c[:, 1], c[:, 0])) < 0))
        self.assertAlmostEqual(info["volume_mm3"], 2 / 3 * np.pi * 1000, delta=30)

    def test_many_small_holes_that_touch(self):
        ball = icosphere(5, 10)
        torn = trimesh.Trimesh(ball.vertices, ball.faces[np.random.default_rng(0).random(len(ball.faces)) > 0.1], process=False)
        # Dove due tappi si toccano possono sfiorarsi: li sistema poi il passaggio sugli incroci.
        info, metrics = self.fill(torn, crossed=10)
        self.assertGreater(len(metrics["filled"]), 500)
        self.assertAlmostEqual(info["volume_mm3"], ball.volume, delta=0.005 * ball.volume)

    def test_tunnels_that_reach_the_open_base_stay_open(self):
        tube = annulus(4, 6, 20, sections=64).subdivide()
        info, metrics = self.fill(keep(tube, lambda c: np.abs(c[:, 2]) < 9.99))
        self.assertEqual(info["through_holes"], 1)
        self.assertAlmostEqual(info["volume_mm3"], tube.volume, delta=1e-3 * tube.volume)
        self.assertEqual([item["tunnels"] for item in metrics["filled"]], [1, 1])

    def test_tunnels_and_a_rim_with_many_sides(self):
        plate, _ = normalize(drilled_plate([(-8, 2, 0.8), (3, 0, 4)]), 30, "z")
        whole = diagnose.topology(plate)
        info, metrics = self.fill(keep(plate, lambda c: c[:, 2] > 0.1))
        self.assertEqual(info["through_holes"], 2)
        self.assertAlmostEqual(info["volume_mm3"], whole["volume_mm3"], delta=0.05 * whole["volume_mm3"])
        self.assertEqual(metrics["filled"][0]["tunnels"], 2)

    def test_hollow_shell_keeps_its_cavity(self):
        inner = icosphere(4, 8)
        shell = trimesh.util.concatenate([icosphere(4, 10), trimesh.Trimesh(inner.vertices, inner.faces[:, ::-1], process=False)])
        info, metrics = self.fill(keep(shell, lambda c: c[:, 2] > -5))
        self.assertEqual((info["components"], info["cavities"]), (1, 0))
        self.assertAlmostEqual(info["volume_mm3"], 1587.6, delta=20)

    def test_loose_triangles_are_removed_and_sheets_are_reported(self):
        chip = trimesh.Trimesh([[12, 0, 0], [12.1, 0, 0], [12, 0.1, 0]], [[0, 1, 2]], process=False)
        info, metrics = self.fill(trimesh.util.concatenate([icosphere(3, 10), chip]))
        self.assertEqual((info["components"], metrics["scraps_removed"], metrics["filled"]), (1, 1, []))
        sheet = keep(refined(box((20, 20, 1)), 2), lambda c: c[:, 2] > 0.49)
        _, metrics = fill.fill_holes(sheet)
        self.assertEqual(len(metrics["sheets"]), 1)
        self.assertAlmostEqual(metrics["sheets"][0]["size_mm"], 20)

    def test_low_poly_rim_without_free_diagonals(self):
        # Le due diagonali del buco esistono già: serve un punto nuovo in mezzo.
        points = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0.5, 0.5, -1], [0.5, 0.5, -2]]
        faces = [[0, 1, 4], [2, 3, 4], [1, 2, 4], [3, 0, 4], [0, 2, 5], [2, 0, 5], [1, 3, 5], [3, 1, 5]]
        result, _ = fill.fill_holes(trimesh.Trimesh(points, faces, process=False))
        self.assertEqual(diagnose.topology(result)["boundary_edges"], 0)
        self.assertEqual(len(result.vertices), 7)


class FillJobTest(unittest.TestCase):
    def test_open_model_becomes_a_solid_without_voxels(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "busto.stl"
            keep(icosphere(5, 10), lambda c: c[:, 2] > -7).export(source)
            with contextlib.redirect_stdout(io.StringIO()) as text:
                self.assertEqual(main([str(source), "--size", "60", "-o", folder]), 0)
            report = json.loads((Path(folder) / "busto_report.json").read_text(encoding="utf-8"))
        self.assertIn("buchi chiusi           1", text.getvalue())
        self.assertIn("aperta: 1 buchi", report["diagnosis"]["defects"])
        self.assertNotIn("voxel", report)
        self.assertTrue(report["result"]["closed"] and report["result"]["healthy"])
        self.assertTrue(any("buchi ampi" in warning for warning in report["warnings"]))


if __name__ == "__main__":
    unittest.main()
