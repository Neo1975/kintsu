"""Prove della decimazione e della misura dello scostamento."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import trimesh
from trimesh.creation import box, icosphere

from meshclean.cli.main import main
from meshclean.core import diagnose, repair
from meshclean.core.decimate import MAX_RATIO, METHODS, Source, broken_groups, collapse, decimate, same_triangle
from meshclean.core.deviation import Reference

from .shapes import ball_with_handles, drilled_plate
from .test_repair import cracked_block


class DeviationTest(unittest.TestCase):
    def test_known_distance(self):
        found = Reference(icosphere(6, 10)).compare(icosphere(6, 10.1))
        self.assertAlmostEqual(found["p99_mm"], 0.1, delta=0.003)
        self.assertAlmostEqual(found["max_mm"], 0.1, delta=0.003)

    def test_both_directions(self):
        ball, extra = icosphere(5, 10), icosphere(3, 1)
        extra.apply_translation([15, 0, 0])
        both = trimesh.util.concatenate([ball, extra])
        added, lost = Reference(ball).compare(both), Reference(both).compare(ball)
        for found in (added, lost):
            self.assertAlmostEqual(found["max_mm"], 6, delta=0.05)
            self.assertGreater(found["max_at_mm"][0], 15)
        self.assertLess(added["original_to_result_p99_mm"], 1e-6)
        self.assertLess(lost["result_to_original_p99_mm"], 1e-6)

    def test_covered_walls_are_left_out(self):
        both = trimesh.util.concatenate([icosphere(5, 10), icosphere(4, 5)])
        self.assertGreater(Reference(both).compare(icosphere(5, 10))["max_mm"], 4)
        self.assertLess(Reference(both, only_outside=True).compare(icosphere(5, 10))["max_mm"], 1e-3)


class DecimateTest(unittest.TestCase):
    def reduce(self, mesh, tolerance, faces=None, method="precise"):
        wanted = diagnose.topology(mesh)
        reference = Reference(mesh)
        light, info, deviation, trials = decimate(mesh, wanted, reference, tolerance, faces, method=method)
        self.assertIsNotNone(light)
        fresh = diagnose.topology(trimesh.Trimesh(light.vertices, light.faces, process=False))
        self.assertTrue(fresh["closed"])
        self.assertEqual(fresh["non_manifold_edges"], 0)
        self.assertEqual((fresh["components"], fresh["through_holes"]), (wanted["components"], wanted["through_holes"]))
        self.assertEqual(info["self_intersecting_faces"], 0)
        if not faces:
            self.assertLessEqual(reference.compare(light)["p99_mm"], tolerance)
            self.assertLessEqual(deviation["max_mm"], MAX_RATIO * tolerance)
        return light, trials

    def test_tolerance_decides_the_faces(self):
        ball = icosphere(6, 10)
        for method in METHODS:
            with self.subTest(method):
                coarse, _ = self.reduce(ball, 0.1, method=method)
                fine, trials = self.reduce(ball, 0.02, method=method)
                self.assertLess(len(coarse.faces) * 3, len(fine.faces))
                # Si scende davvero: lo scostamento usa buona parte della tolleranza. "precise" si ferma al 60%.
                self.assertGreater(max(trial["p99_mm"] for trial in trials if not trial["rejected"]), 0.5 * 0.02)

    def test_flat_faces_cost_nothing(self):
        cube = box((10, 10, 10))
        for _ in range(5):
            cube = cube.subdivide()
        for method in METHODS:
            light, _ = self.reduce(cube, 0.01, method=method)
            self.assertLess(len(light.faces), 250)
            self.assertAlmostEqual(light.volume, 1000, delta=0.01)

    def test_through_holes_survive(self):
        for method in METHODS:
            self.reduce(ball_with_handles(), 0.05, method=method)
            self.reduce(drilled_plate([(-8, 2, 0.8), (3, 0, 4)]), 0.02, method=method)

    def test_tiny_crumbs_survive(self):
        mesh = cracked_block(1)
        found = diagnose.inspect(mesh, 0.6)
        mesh, _ = repair.untangle(mesh, found["crossed_faces"], found["flat_faces"])
        for method in METHODS:
            light, trials = self.reduce(mesh, 0.05, method=method)
            self.assertLess(len(light.faces) * 6, len(mesh.faces))
        # Con "fast" i difetti si risolvono sul posto: non impediscono di ridurre il resto.
        self.assertGreater(trials[0]["protected_spots"], 0)

    def test_fixed_number_of_faces(self):
        ball = icosphere(5, 10)
        for method in METHODS:
            light, _ = self.reduce(ball, 0.05, 1000, method)
            self.assertEqual(len(light.faces), 1000)

    def test_precise_leaves_locked_places_alone(self):
        ball = icosphere(5, 10)
        balls = np.array([[0, 0, 10, 3.0]])
        kept = Source(ball, balls).protected(balls)
        light = collapse(ball, 4000, balls)
        self.assertTrue(light.is_watertight)
        # Fuori le facce si riducono in proporzione, dentro i vertici sono ancora tutti al loro posto.
        self.assertAlmostEqual(len(light.faces), kept.sum() + (~kept).sum() * 4000 / len(ball.faces), delta=2)
        inside = ball.vertices[np.linalg.norm(ball.vertices - balls[0, :3], axis=1) < 3]
        self.assertGreater(len(inside), 100)
        distance = np.linalg.norm(inside[:, None] - light.vertices[None], axis=2).min(axis=1)
        self.assertLess(distance.max(), 1e-5)

    def test_fast_takes_over_when_precise_fails(self):
        with mock.patch("meshclean.core.decimate.collapse", return_value=None):
            _, trials = self.reduce(icosphere(5, 10), 0.05)
        self.assertEqual({trial["method"] for trial in trials}, {"fast"})

    def test_fast_goes_on_when_precise_is_stuck(self):
        ball = icosphere(5, 10)
        with mock.patch("meshclean.core.decimate.MAX_STAGES", 1):
            light, trials = self.reduce(ball, 0.05)
        self.assertEqual([trial["method"] for trial in trials[:2]], ["precise", "fast"])
        self.assertLess(len(light.faces), trials[0]["triangles"])

    def test_precise_is_closer_with_the_same_faces(self):
        ring = trimesh.creation.torus(10, 3, major_sections=300, minor_sections=120)
        reference = Reference(ring)
        errors = [reference.compare(self.reduce(ring, 0.05, 1500, method)[0])["mean_mm"] for method in METHODS]
        self.assertLess(errors[0], 0.9 * errors[1])

    def test_flaps_are_found(self):
        faces = np.array([[0, 1, 2], [3, 4, 5], [2, 1, 0], [5, 6, 7]])
        self.assertEqual(same_triangle(faces).tolist(), [True, False, True, False])


class ProtectedZoneTest(unittest.TestCase):
    def test_zone_is_untouched_and_sewn(self):
        ball = icosphere(6, 10)
        light, _ = Source(ball, np.zeros((0, 4))).simplify(8000, np.array([[0, 0, 10, 3.0]]))
        info = diagnose.topology(light)
        self.assertEqual((info["closed"], info["non_manifold_edges"], info["triangles"]), (True, 0, 8000))
        near = [np.linalg.norm(mesh.vertices - [0, 0, 10], axis=1) <= 3 for mesh in (ball, light)]
        kept = np.asarray(ball.vertices[near[0]], dtype=np.float32)
        self.assertEqual({tuple(row) for row in kept}, {tuple(row) for row in np.asarray(light.vertices[near[1]], dtype=np.float32)})

    def test_topology_changes_are_located(self):
        crumb = icosphere(2, 0.2)
        crumb.apply_translation([20, 0, 0])
        mesh = trimesh.util.concatenate([ball_with_handles(), crumb])
        points = np.asarray(mesh.vertices)
        distance = np.linalg.norm(points[mesh.edges_unique].mean(axis=1) - [20, 0, 0], axis=1)
        merges = mesh.edges_unique[distance < 0.3]
        found = broken_groups(points, np.asarray(mesh.faces), merges)
        self.assertEqual(len(found), 1)
        np.testing.assert_allclose(found[0], [20, 0, 0, 0.2], atol=0.01)

    def test_disc_is_fine_and_ring_is_not(self):
        tube = trimesh.creation.torus(5, 1, major_sections=60, minor_sections=30)
        points = np.asarray(tube.vertices)
        ends = points[tube.edges_unique]
        for keep, count in ((ends[:, :, 0] > 5.7, 0), ((abs(ends[:, :, 1]) < 0.8) & (ends[:, :, 0] > 0), 1)):
            merges = tube.edges_unique[keep.all(axis=1)]
            self.assertGreater(len(merges), 20)
            self.assertEqual(len(broken_groups(points, np.asarray(tube.faces), merges)), count)


class DecimateCommandTest(unittest.TestCase):
    def run_cli(self, *options):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "prova.stl"
            ball_with_handles().export(source)
            text = io.StringIO()
            with contextlib.redirect_stdout(text):
                self.assertEqual(main([str(source), "--size", "22", "-o", folder, *options]), 0)
            report = json.loads((Path(folder) / "prova_report.json").read_text(encoding="utf-8"))
            written = trimesh.load_mesh(report["output"])
        self.assertTrue(written.is_watertight)
        self.assertEqual(len(written.faces), report["result"]["triangles"])
        return report, text.getvalue()

    def test_quality_changes_the_result(self):
        draft, _ = self.run_cli("--quality", "draft")
        standard, _ = self.run_cli()
        self.assertEqual((draft["decimation"]["tolerance_mm"], standard["decimation"]["tolerance_mm"]), (0.1, 0.05))
        self.assertLess(draft["result"]["triangles"], standard["result"]["triangles"])
        self.assertTrue(standard["result"]["healthy"])

    def test_reduction_can_be_chosen(self):
        reports = [self.run_cli("--reduction", method)[0] for method in METHODS]
        self.assertEqual([report["parameters"]["reduction"] for report in reports], list(METHODS))
        errors = [report["decimation"]["deviation"]["mean_mm"] for report in reports]
        self.assertLess(errors[0], errors[1])

    def test_no_decimate(self):
        report, _ = self.run_cli("--no-decimate")
        self.assertNotIn("decimation", report)
        self.assertGreater(report["result"]["triangles"], 50_000)

    def test_fixed_faces_warn_beyond_tolerance(self):
        report, _ = self.run_cli("--faces", "1000")
        self.assertEqual(report["result"]["triangles"], 1000)
        self.assertTrue(any("oltre la tolleranza" in text for text in report["warnings"]))

    def test_too_few_faces_are_refused(self):
        # Meno di quante ne servono per i manici: non ci riesce nessuno dei due metodi.
        report, _ = self.run_cli("--faces", "12")
        self.assertGreater(report["result"]["triangles"], 50_000)
        self.assertTrue(any("troppo poche" in text for text in report["warnings"]))

    def test_voxel_reports_the_total(self):
        report, _ = self.run_cli("--voxel", "0.3")
        self.assertLess(report["decimation"]["deviation_from_original"]["p99_mm"], 0.3)


if __name__ == "__main__":
    unittest.main()
