"""Zone sottili: pareti e fili sì, spigoli e punte no."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import trimesh
from trimesh.creation import box, cone, cylinder, icosphere
from trimesh.util import concatenate

from meshclean.cli.main import main
from meshclean.core import diagnose, thickness


def placed(mesh, *center):
    mesh.apply_translation(center)
    return mesh


def measure(mesh, limit=0.6):
    return diagnose.inspect(mesh, limit)["thickness"]


def refined(mesh, longest):
    vertices, faces = trimesh.remesh.subdivide_to_size(mesh.vertices, mesh.faces, longest)
    mesh = trimesh.Trimesh(vertices, faces)
    mesh.merge_vertices()
    return mesh


class ThicknessTest(unittest.TestCase):
    def test_walls_and_pins_are_listed_from_the_widest(self):
        parts = [box((20, 20, 20)), placed(box((10, 8, 0.4)), 30, 0, 0), placed(cylinder(0.25, 6, sections=48), 0, 30, 0)]
        found = measure(concatenate(parts))
        wall, pin = found["thin_zones"]
        self.assertAlmostEqual(wall["thickness_mm"], 0.4, places=3)
        self.assertAlmostEqual(wall["area_mm2"], 80, delta=5)
        self.assertGreater(wall["center_mm"][0], 25)
        self.assertAlmostEqual(abs(wall["axis"][2]), 1, places=5)
        self.assertAlmostEqual(pin["thickness_mm"], 0.5, delta=0.01)
        self.assertAlmostEqual(pin["area_mm2"], np.pi * 0.5 * 6 / 2, delta=1.5)
        self.assertGreater(pin["center_mm"][1], 25)

    def test_edges_and_tips_are_not_walls(self):
        wedge = trimesh.convex.convex_hull(np.array([[x, y, z] for x in (0, 20) for y, z in ((0, 0), (10, 0), (0, 7))], dtype=float))
        for mesh in (wedge, cone(4, 12, sections=64), box((10, 10, 10))):
            found = measure(mesh)
            self.assertEqual(found["thin_zones"], [])
            self.assertEqual(found["thin_area_ratio"], 0)

    def test_overlapping_parts_are_not_thin(self):
        # La faccia della sfera a 0,2 mm dentro il cubo non è la fine del materiale.
        ball = placed(icosphere(4, 5), 0, 0, 14.8)
        self.assertEqual(measure(concatenate([box((20, 20, 20)), ball]))["thin_zones"], [])

    def test_map(self):
        slab = refined(box((10, 10, 0.3)), 1)
        missing = thickness.at_vertices(slab, 0.6)
        inner = (np.abs(slab.vertices[:, :2]) < 4.5).all(axis=1)
        np.testing.assert_allclose(missing[inner], 0.5, atol=1e-3)
        self.assertEqual(thickness.at_vertices(refined(box((10, 10, 10)), 2), 0.6).max(), 0)


class ThicknessJobTest(unittest.TestCase):
    def run_job(self, mesh, *options):
        """Rapporto e viste della pagina."""
        with tempfile.TemporaryDirectory() as folder, mock.patch("meshclean.cli.main.open_review"):
            source = Path(folder) / "prova.stl"
            mesh.export(source)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main([str(source), "--size", "20", "--review", "-o", folder, *options]), 0)
            report = json.loads((Path(folder) / "prova_report.json").read_text(encoding="utf-8"))
            scene = json.loads((Path(folder) / "prova_review" / "scene.json").read_text(encoding="utf-8"))
            sizes = {view["name"]: (Path(folder) / "prova_review" / f"{view['name']}_light.bin").stat().st_size for view in scene["views"]}
        return report, scene["views"], sizes

    def test_view_is_there_only_with_thin_walls(self):
        slab = refined(box((20, 20, 0.5)), 1)
        report, views, sizes = self.run_job(slab, "--diagnose")
        self.assertEqual([view["name"] for view in views], ["original", "thin"])
        self.assertAlmostEqual(views[1]["thin"][0]["wall_mm"], 0.5, places=3)
        self.assertEqual(sizes["thin"] - sizes["original"], 4 * len(slab.vertices))  # un valore per vertice
        self.assertTrue(any("più sottile di 0.6 mm" in warning for warning in report["warnings"]))
        report, views, _ = self.run_job(slab)
        self.assertEqual([view["name"] for view in views], ["original", "thin", "result"])
        self.assertEqual(len(report["result"]["thickness"]["thin_zones"]), 1)
        report, views, _ = self.run_job(slab, "--min-thickness", "0.4")
        self.assertEqual([view["name"] for view in views], ["original", "result"])
        self.assertEqual(report["parameters"]["min_thickness_mm"], 0.4)

    def test_voxel_result_is_measured_too(self):
        report, _, _ = self.run_job(refined(box((20, 20, 2)), 1), "--voxel", "0.4", "--flatten", "planes")
        self.assertAlmostEqual(report["result"]["thickness"]["median_mm"], 2, delta=0.02)


if __name__ == "__main__":
    unittest.main()
