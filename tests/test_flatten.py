"""Prove della spianatura su forme con ondulazioni note."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import trimesh
from trimesh.creation import icosphere

from meshclean.cli.job import rebuild
from meshclean.cli.main import main
from meshclean.core import diagnose
from meshclean.core.flatten import flatten

from .shapes import from_distance


def box_distance(x, y, z, half):
    outside = np.stack([abs(x) - half[0], abs(y) - half[1], abs(z) - half[2]])
    return np.linalg.norm(np.maximum(outside, 0), axis=0) + np.minimum(outside.max(axis=0), 0)


def waves(x, y, height, length):
    return height * np.sin(2 * np.pi * x / length) * np.cos(2 * np.pi * y / (1.3 * length) + 0.7)


def plate(height=0.1, length=8, half=(18, 12, 4), extra=lambda x, y, z: np.full_like(x, np.inf), holes=(), voxel=0.3):
    """Lastra con la faccia superiore ondulata. extra è un solido da aggiungere, holes elenca fori verticali (x, diametro)."""
    def distance(x, y, z):
        solid = box_distance(x, y, z - np.where(z > 0, waves(x, y, height, length), 0), half)
        for center, diameter in holes:
            solid = np.maximum(solid, diameter / 2 - np.hypot(x - center, y))
        return np.minimum(solid, extra(x, y, z))

    return from_distance(distance, [-half[0], -half[1], -half[2] - 1], [half[0], half[1], half[2] + 2], voxel)


def cylinder(x, y, z, radius=15, half=10):
    return np.maximum(np.hypot(x, y) - radius, abs(z) - half)


class FlattenTest(unittest.TestCase):
    def flatten(self, mesh, limit=0.2, curves=False):
        found = flatten(mesh, limit, curves)
        np.testing.assert_array_equal(found.mesh.faces, mesh.faces)
        moved = np.linalg.norm(found.mesh.vertices - mesh.vertices, axis=1)
        self.assertLessEqual(moved.max(), limit + 1e-5)
        self.assertEqual(diagnose.inspect(found.mesh, 0.6)["self_intersecting_faces"], 0)
        return found, moved

    def test_waves_go_and_edges_stay(self):
        mesh = plate()
        found, _ = self.flatten(mesh)
        top = (mesh.vertices[:, 2] > 3) & (abs(mesh.vertices[:, 0]) < 17) & (abs(mesh.vertices[:, 1]) < 11)
        self.assertGreater(mesh.vertices[top, 2].std(), 0.045)
        self.assertLess(found.mesh.vertices[top, 2].std(), 0.002)
        self.assertEqual(found.metrics["planes"], 6)
        self.assertLess(found.metrics["planes_rms_after_mm"], 0.002)
        self.assertLess(found.metrics["on_plane_before_ratio"], 0.8)  # i fianchi sono già piani
        self.assertGreater(found.metrics["on_plane_after_ratio"], 0.99)
        # Bordi, spigoli e fianchi restano almeno altrettanto vicini alla lastra ideale.
        before, after = (abs(box_distance(*vertices[~top].T, (18, 12, 4))) for vertices in (mesh.vertices, found.mesh.vertices))
        self.assertLess(after.mean(), before.mean())
        self.assertLess(after.max(), before.max() + 0.02)

    def test_shift_points_outwards(self):
        mesh = plate()
        found, _ = self.flatten(mesh)
        top = (mesh.vertices[:, 2] > 3) & (abs(mesh.vertices[:, 0]) < 17) & (abs(mesh.vertices[:, 1]) < 11)
        np.testing.assert_allclose(found.shift[top], (found.mesh.vertices - mesh.vertices)[top, 2], atol=0.01)

    def test_relief_over_the_limit_stays_whole(self):
        # Un gradino alto 0,5 mm su una faccia ondulata: resta alto uguale.
        step = lambda x, y, z: box_distance(x - 9, y, z - 4, (4, 4, 0.5))
        mesh = plate(0.05, extra=step)
        found, _ = self.flatten(mesh)
        x, y, z = mesh.vertices.T
        relief = (z > 4.4) & (abs(x - 9) < 3) & (abs(y) < 3)
        around = (z > 3) & (abs(x) < 17) & (abs(y) < 11) & ((abs(x - 9) > 5) | (abs(y) > 5))
        height = found.mesh.vertices[relief, 2].mean() - found.mesh.vertices[around, 2].mean()
        self.assertAlmostEqual(height, 0.5, delta=0.02)
        self.assertLess(found.mesh.vertices[around, 2].std(), 0.005)

    def test_soft_relief_does_not_count_as_waves(self):
        # Un rilievo sfumato alto 0,3 mm fa parte della zona piana, ma resta: il piano attorno è comunque esatto.
        mesh = plate(0.05)
        x, y, z = mesh.vertices.T
        mesh.vertices[z > 3, 2] += (0.3 * np.exp(-((x - 5) ** 2 + y**2) / 4**2))[z > 3]
        found, _ = self.flatten(mesh)
        self.assertLess(found.metrics["planes_rms_after_mm"], 0.002)
        self.assertGreater(found.metrics["on_plane_after_ratio"], 0.96)
        self.assertLess(found.metrics["on_plane_after_ratio"], 0.99)

    def test_fold_is_kept(self):
        # Tetto con le falde inclinate di 6 gradi: due piani diversi, con lo spigolo al suo posto.
        slope = np.tan(np.radians(6))

        def ideal(x, y, z):
            return np.maximum(box_distance(x, y, z, (18, 12, 6)), (z - 4 + slope * abs(x)) * np.cos(np.radians(6)))

        mesh = from_distance(lambda x, y, z: ideal(x, y, z - np.where(z > 0, waves(x, y, 0.05, 7), 0)), [-18, -12, -6], [18, 12, 5], 0.3)
        found, _ = self.flatten(mesh)
        x, y, z = mesh.vertices.T
        ridge = (z > 3) & (abs(x) < 2) & (abs(y) < 11)
        before, after = (ideal(*vertices[ridge].T).std() for vertices in (mesh.vertices, found.mesh.vertices))
        self.assertGreater(before, 0.02)
        self.assertLess(after, 0.006)

    def test_almost_level_becomes_level(self):
        for angle, level in ((0.2, True), (2, False)):
            turn = trimesh.transformations.rotation_matrix(np.radians(angle), [0, 1, 0])
            mesh = plate(0.03)
            mesh.apply_transform(turn)
            found, _ = self.flatten(mesh)
            x, y, z = mesh.triangles_center.T
            top = (z > 2) & (abs(x) < 17) & (abs(y) < 11)
            normal = np.average(found.mesh.face_normals[top], axis=0, weights=found.mesh.area_faces[top])
            tilt = np.degrees(np.arccos(min(1, normal[2] / np.linalg.norm(normal))))
            self.assertAlmostEqual(tilt, 0 if level else angle, delta=0.02)
            self.assertEqual(found.metrics["planes_levelled"] > 0, level)

    def test_bent_plane_is_reported_and_left(self):
        # Una faccia incurvata di 0,6 mm in tutto non si può spianare con 0,2 mm.
        half = (40, 12, 4)
        mesh = from_distance(lambda x, y, z: box_distance(x, y, z + np.where(z > 0, 0.6 * (x / 40) ** 2, 0), half), [-40, -12, -4], [40, 12, 4], 0.4)
        found, moved = self.flatten(mesh)
        top = (mesh.vertices[:, 2] > 2.5) & (abs(mesh.vertices[:, 0]) < 38) & (abs(mesh.vertices[:, 1]) < 10)
        self.assertLess(moved[top].max(), 0.02)
        for plane in found.metrics["bent_planes"]:
            self.assertGreater(plane["needed_mm"], 0.2)

    def test_curved_surfaces_are_not_planes(self):
        for radius in (10, 60):
            found, moved = self.flatten(icosphere(6, radius))
            self.assertEqual(found.metrics["planes"], 0)
            self.assertLess(moved.max(), 1e-5)
        # Con triangoli grandi un cilindro piccolo ha poche tessere per lato: restano piane solo le basi.
        for radius, edge in ((2, 0.4), (4, 0.6), (8, 0.6), (15, 0.8)):
            mesh = from_distance(lambda x, y, z: cylinder(x, y, z, radius), [-radius, -radius, -10], [radius, radius, 10], edge)
            found, moved = self.flatten(mesh)
            self.assertLessEqual(found.metrics["planes"], 2)
            self.assertLess(moved[abs(mesh.vertices[:, 2]) < 8].max(), 0.005)
            _, moved = self.flatten(mesh, curves=True)
            self.assertLess(moved[abs(mesh.vertices[:, 2]) < 8].max(), 0.02)

    def test_waves_on_a_curved_surface(self):
        def wavy(x, y, z):
            return cylinder(x, y, z) - np.where(abs(z) < 9.8, 0.06 * np.sin(2 * np.pi * z / 7) * np.cos(13 * np.arctan2(y, x)), 0)

        mesh = from_distance(wavy, [-15.2, -15.2, -10], [15.2, 15.2, 10], 0.3)
        found, _ = self.flatten(mesh, curves=True)
        middle = abs(mesh.vertices[:, 2]) < 5
        before, after = ((np.hypot(*vertices[middle, :2].T) - 15).std() for vertices in (mesh.vertices, found.mesh.vertices))
        self.assertGreater(before, 0.025)
        self.assertLess(after, before / 6)
        # Senza le superfici curve il fianco resta fermo.
        same, _ = self.flatten(mesh)
        np.testing.assert_allclose(same.mesh.vertices[middle], mesh.vertices[middle], atol=0.002)

    def test_details_on_a_curved_surface_stay(self):
        def buttons(x, y, z):
            around = (np.arctan2(y, x) * 15 + 2.95) % 5.89 - 2.95
            return np.minimum(cylinder(x, y, z), np.maximum(cylinder(x, y, z, 15.3, 9), np.hypot(around, (z + 3) % 6 - 3) - 1))

        _, moved = self.flatten(from_distance(buttons, [-15.4, -15.4, -10], [15.4, 15.4, 10], 0.25), curves=True)
        self.assertLess(moved.max(), 0.02)

    def test_close_walls_do_not_cross(self):
        # La faccia di sotto di un blocco è un'onda alta 0,15 mm, e un altro pezzo si infila nella sua conca:
        # se diventasse piana lo attraverserebbe.
        def block(x, y, z):
            return box_distance(x, y, z - 5 - np.where(z < 5, 0.15 * np.cos(2 * np.pi * x / 24), 0), (36, 12, 4.8))

        upper = from_distance(block, [-36, -12, 0], [36, 12, 10], 0.4)
        lower = from_distance(lambda x, y, z: box_distance(x, y, z + 3.75, (3.5, 6, 4)), [-4, -6, -8], [4, 6, 1], 0.3)
        found, moved = self.flatten(trimesh.util.concatenate([upper, lower]))
        self.assertGreater(found.metrics["untangled_faces"], 0)
        # Lontano da lì il blocco si spiana lo stesso.
        self.assertGreater(moved.max(), 0.1)

    def test_through_holes_keep_their_size(self):
        mesh = plate(holes=[(-8, 2), (6, 4)])
        found, _ = self.flatten(mesh)
        before, after = (diagnose.diagnose(item, 0.6, 1.0)["through_hole_list"] for item in (mesh, found.mesh))
        self.assertEqual(len(after), 2)
        for old, new in zip(before, after):
            self.assertAlmostEqual(old["diameter_mm"], new["diameter_mm"], delta=0.03)


class FlattenCommandTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.out = Path(temporary.name)
        self.source = self.out / "prova.stl"
        plate(holes=[(-8, 0.9), (6, 4)]).export(self.source)

    def run_cli(self, *options):
        with contextlib.redirect_stdout(io.StringIO()) as text, mock.patch("meshclean.cli.main.open_review"):
            self.assertEqual(main([str(self.source), "--size", "36", "-o", str(self.out), *options]), 0)
        return json.loads((self.out / "prova_report.json").read_text(encoding="utf-8")), text.getvalue()

    def test_files_report_and_page(self):
        report, text = self.run_cli("--flatten", "planes", "--review")
        self.assertIn("Spianatura delle zone piane, entro 0.2 mm", text)
        self.assertLess(report["flattening"]["planes_rms_after_mm"], 0.002)
        self.assertLess(report["flattening"]["holes_max_change_mm"], 0.03)
        self.assertTrue(report["result"]["healthy"])
        # La decimazione parte dalla mesh spianata: le facce piane costano pochissimo.
        self.assertLess(report["decimation"]["triangles_after"], 1500)
        colored = trimesh.load_mesh(self.out / "prova_flatten.ply", process=False)
        self.assertEqual(len(colored.visual.vertex_colors), len(colored.vertices))
        self.assertGreater(len(np.unique(colored.visual.vertex_colors, axis=0)), 50)

        folder = self.out / "prova_review"

        def views():
            return json.loads((folder / "scene.json").read_text(encoding="utf-8"))["views"]

        self.assertEqual([view["name"] for view in views()], ["original", "flatten", "result"])
        vertices, faces = np.frombuffer((folder / "flatten_light.bin").read_bytes()[:8], dtype="<u4")
        self.assertEqual((folder / "flatten_light.bin").stat().st_size, 8 + 28 * vertices + 12 * faces)
        with contextlib.redirect_stdout(io.StringIO()):
            rebuild(folder)
        self.assertEqual([view["name"] for view in views()], ["original", "flatten", "result"])

    def test_after_the_voxel(self):
        report, text = self.run_cli("--flatten", "all", "--voxel", "0.3", "--flatten-limit", "0.15")
        self.assertIn("voxel e spianatura compresi", text)
        self.assertEqual(report["parameters"]["flatten_limit_mm"], 0.15)
        self.assertLessEqual(report["flattening"]["max_mm"], 0.15001)
        self.assertLess(report["flattening"]["planes_rms_after_mm"], 0.002)
        self.assertIn("thickness", report["result"])

    def test_off_unless_asked(self):
        report, _ = self.run_cli()
        self.assertNotIn("flattening", report)
        self.assertFalse((self.out / "prova_flatten.ply").exists())
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main([str(self.source), "--size", "36", "--flatten-limit", "0.3"])


if __name__ == "__main__":
    unittest.main()
