"""Prova dell'installazione e del percorso GLB -> voxel -> STL su forme sintetiche."""

import contextlib
import io as stdio
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh

from meshclean.cli.main import main
from meshclean.core import diagnose, io, voxel
from tests.shapes import moebius_strip


def split_vertices(mesh):
    """Un vertice per ogni angolo di faccia, come fanno le cuciture UV."""
    return trimesh.Trimesh(mesh.triangles.reshape(-1, 3), np.arange(len(mesh.faces) * 3).reshape(-1, 3), process=False)


class PrototypeTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def run_cli(self, geometry, *options):
        source = self.folder / "modello.glb"
        geometry.export(source)
        original = source.read_bytes()
        out, err = stdio.StringIO(), stdio.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main([str(source), "-o", str(self.folder / "out"), *options])
        self.assertEqual(source.read_bytes(), original)
        return code, out.getvalue(), err.getvalue()

    def convert(self, geometry, *options):
        code, text, error = self.run_cli(geometry, *options)
        self.assertEqual(code, 0, error)
        # Un STL non condivide i vertici: vanno saldati prima di controllare.
        stl = trimesh.load_mesh(self.folder / "out" / "modello_voxel.stl", process=False)
        vertices, faces = io.weld(np.asarray(stl.vertices, dtype=float), stl.faces)
        return trimesh.Trimesh(vertices, faces, process=False), text

    def assert_solid(self, info, components=1):
        self.assertTrue(info["closed"])
        self.assertEqual(info["non_manifold_edges"], 0)
        self.assertEqual(info["components"], components)

    def test_box_scale_axis_and_seams(self):
        # Alto 2 lungo Y nel glTF: in uscita l'altezza deve stare su Z.
        mesh, text = self.convert(split_vertices(trimesh.creation.box((1, 2, 0.5))), "--size", "40", "--voxel", "0.5")
        info = diagnose.topology(mesh)
        self.assert_solid(info)
        np.testing.assert_allclose(info["size_mm"], [20, 10, 40], atol=0.05)
        self.assertAlmostEqual(mesh.bounds[0][2], 0, delta=0.05)
        self.assertAlmostEqual(info["volume_mm3"], 8000, delta=80)  # positivo: normali verso l'esterno
        self.assertNotIn("ATTENZIONE", text)

    def test_axis_direction(self):
        # Cono con la punta verso +Y: in uscita la punta deve stare in alto.
        cone = trimesh.creation.cone(1, 2)
        cone.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
        mesh, _ = self.convert(cone, "--size", "20", "--voxel", "0.4")
        self.assertLess(mesh.vertices[:, 2].mean(), 10)
        self.assertLess(mesh.center_mass[2], 7)

    def test_sphere(self):
        mesh, _ = self.convert(trimesh.creation.icosphere(5, 1), "--size", "20", "--voxel", "0.25")
        self.assert_solid(diagnose.topology(mesh))
        radii = np.linalg.norm(mesh.vertices - [0, 0, 10], axis=1)
        np.testing.assert_allclose(radii, 10, atol=0.05)

    def test_scene_transforms_and_fusion(self):
        # Due cubi compenetrati in nodi diversi: ne esce un solo solido.
        scene = trimesh.Scene()
        box = trimesh.creation.box((1, 1, 1))
        scene.add_geometry(box)
        scene.add_geometry(box, transform=trimesh.transformations.translation_matrix([0.5, 0, 0]))
        mesh, text = self.convert(scene, "--size", "30", "--voxel", "0.5")
        info = diagnose.topology(mesh)
        self.assert_solid(info)
        self.assertAlmostEqual(info["volume_mm3"], 30 * 20 * 20, delta=120)
        self.assertIn("da 2 a 1", text)

    def test_specks_are_removed_but_small_parts_stay(self):
        body = trimesh.creation.box((20, 20, 20))
        cavity = trimesh.creation.box((0.5, 0.5, 0.5))
        cavity.invert()
        speck = trimesh.creation.box((0.5, 0.5, 0.5)).apply_translation([15, 0, 0])
        part = trimesh.creation.box((2, 2, 2)).apply_translation([20, 0, 0])
        mesh, removed = voxel.remove_specks(trimesh.util.concatenate([speck, body, cavity, part]), 0.5)
        info = diagnose.topology(mesh)
        self.assertEqual(removed, 2)
        self.assert_solid(info, components=2)
        self.assertAlmostEqual(info["volume_mm3"], 8008, places=3)

    def test_open_mesh_is_closed_before_the_voxels(self):
        sphere = trimesh.creation.icosphere(3, 1)
        sphere.update_faces(sphere.triangles_center[:, 1] < 0.8)
        mesh, _ = self.convert(sphere, "--size", "20", "--voxel", "0.5")
        info = diagnose.topology(mesh)
        self.assert_solid(info)
        # Sfera di raggio 10 senza la calotta alta 2.
        self.assertAlmostEqual(info["volume_mm3"], np.pi * (4000 / 3 - 4 * (30 - 2) / 3), delta=80)

    def test_surface_that_cannot_be_closed_fails_loudly(self):
        code, text, error = self.run_cli(moebius_strip(), "--size", "20", "--voxel", "0.5")
        self.assertEqual(code, 1)
        self.assertIn("la superficie resta aperta", text)
        self.assertIn("sparire la superficie", error)
        self.assertEqual([p.name for p in (self.folder / "out").iterdir()], ["modello_report.json"])

    def test_bad_input_is_reported(self):
        broken = self.folder / "rotto.glb"
        broken.write_bytes(b"non sono un glb")
        for path in (broken, self.folder / "manca.glb", self.folder / "modello.fbx"):
            err = stdio.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(main([str(path), "--size", "10"]), 1)
            self.assertIn("ERRORE", err.getvalue())


if __name__ == "__main__":
    unittest.main()
