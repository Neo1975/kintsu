"""Diagnosi su mesh sintetiche dal risultato noto."""

import contextlib
import io as stdio
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh
from trimesh.creation import box, icosphere, torus
from trimesh.util import concatenate

from meshclean.cli.main import main
from meshclean.core import diagnose, io
from meshclean.core.orient import make_consistent
from meshclean.core.topology import build_edges
from tests.shapes import moebius_strip
from tests.test_m0 import split_vertices


def moved(mesh, *offset):
    return mesh.copy().apply_translation(offset)


def reversed_faces(mesh, selected=slice(None)):
    faces = np.array(mesh.faces)
    faces[selected] = faces[selected][:, ::-1]
    return trimesh.Trimesh(mesh.vertices, faces, process=False)


def examine(mesh, size=None, limit=0.6):
    """Normalizza alla dimensione che la mesh ha già, così le misure restano quelle note."""
    size = size or float(np.ptp(mesh.vertices, axis=0).max())
    result, cleaning = io.normalize(trimesh.Trimesh(mesh.vertices, mesh.faces, process=False), size, up="z")
    return diagnose.diagnose(result, limit, 1.0), cleaning, result


class DiagnosisTest(unittest.TestCase):
    def assert_info(self, info, **expected):
        base = dict(components=1, holes=0, boundary_edges=0, non_manifold_edges=0, pinched_vertices=0, cavities=0, inner_shells=0,
                    self_intersecting_faces=0, non_orientable_shells=0, degenerate_faces=0)
        for key, value in {**base, **expected}.items():
            self.assertEqual(info[key], value, key)

    def test_cube(self):
        info, cleaning, _ = examine(box((20, 20, 20)))
        self.assert_info(info, triangles=12, vertices=8, through_holes=0, healthy=True)
        self.assertAlmostEqual(info["area_mm2"], 2400, places=6)
        self.assertAlmostEqual(info["volume_mm3"], 8000, places=6)
        self.assertAlmostEqual(info["median_edge_mm"], 20, places=6)
        self.assertAlmostEqual(info["thickness"]["min_mm"], 20, places=3)
        self.assertEqual(cleaning["flipped_faces"], 0)

    def test_sphere_and_torus(self):
        info, _, _ = examine(icosphere(5, 10))
        self.assert_info(info, through_holes=0, healthy=True)
        self.assertAlmostEqual(info["thickness"]["median_mm"], 20, delta=0.1)
        info, _, _ = examine(torus(10, 3))
        self.assert_info(info, through_holes=1, healthy=True)

    def test_thin_slab(self):
        info, _, _ = examine(box((40, 30, 0.5)))
        self.assert_info(info, healthy=True)
        thickness = info["thickness"]
        self.assertAlmostEqual(thickness["min_mm"], 0.5, places=3)
        self.assertAlmostEqual(thickness["thin_area_ratio"], 2400 / 2470, delta=0.005)
        self.assertEqual(examine(box((40, 30, 0.5)), limit=0.4)[0]["thickness"]["thin_area_ratio"], 0)

    def test_sphere_with_holes(self):
        sphere = icosphere(4, 10)
        z = sphere.triangles_center[:, 2]
        sphere.update_faces((z < 8) & (z > -9.5))
        info, _, _ = examine(sphere)
        self.assertEqual((info["holes"], info["closed"], info["healthy"]), (2, False, False))
        self.assertIsNone(info["through_holes"])
        largest, smaller = info["largest_holes"]
        self.assertGreater(largest["center_mm"][2], smaller["center_mm"][2])

    def test_hole_perimeter(self):
        tube = trimesh.creation.cylinder(5, 20, sections=64)
        tube.update_faces(tube.triangles_center[:, 2] < 9.9)
        info, _, _ = examine(tube)
        self.assertEqual(info["holes"], 1)
        self.assertAlmostEqual(info["largest_holes"][0]["perimeter_mm"], 2 * np.pi * 5, delta=0.05)
        np.testing.assert_allclose(info["largest_holes"][0]["center_mm"], [0, 0, 20], atol=1e-6)

    def test_uv_seams(self):
        info, cleaning, _ = examine(split_vertices(icosphere(3, 10)))
        self.assert_info(info, triangles=1280, vertices=642, healthy=True)
        self.assertEqual((cleaning["vertices_before_weld"], cleaning["vertices_after_weld"]), (3840, 642))

    def test_interpenetrating_cubes(self):
        # Spigoli non allineati, per avere incroci netti e un conteggio noto.
        info, _, _ = examine(concatenate([box((20, 20, 20)), moved(box((4, 4, 4)), 10, 1.3, 2.1)]))
        self.assert_info(info, components=2, self_intersecting_faces=info["self_intersecting_faces"], healthy=False)
        self.assertGreaterEqual(info["self_intersecting_faces"], 9)  # 8 laterali del cubo piccolo, almeno 1 del grande
        self.assertLessEqual(info["self_intersecting_faces"], 14)
        self.assertAlmostEqual(info["self_intersection_example_mm"][0], 0, delta=20)

    def test_self_intersection_within_one_component(self):
        # Un vertice spinto oltre la faccia opposta: nessun guscio separato, solo facce incrociate.
        sphere = icosphere(3, 10)
        top = sphere.vertices[:, 2].argmax()
        sphere.vertices[top] = [0.3, 0.2, -15]
        info, _, _ = examine(sphere)
        self.assertEqual((info["components"], info["holes"]), (1, 0))
        self.assertGreater(info["self_intersecting_faces"], 0)

    def test_double_shell(self):
        outer, inner = icosphere(4, 10), icosphere(4, 9)
        # Parete interna rivolta verso il vuoto: è un modello cavo, con pareti da 1 mm.
        info, cleaning, _ = examine(concatenate([outer, reversed_faces(inner)]))
        self.assert_info(info, components=2, cavities=1, healthy=True)
        self.assertEqual(cleaning["flipped_faces"], 0)
        self.assertAlmostEqual(info["thickness"]["p1_mm"], 1, delta=0.05)
        # Parete interna rivolta come l'esterna: un solido dentro un altro.
        info, _, _ = examine(concatenate([outer, inner]))
        self.assert_info(info, components=2, inner_shells=1, healthy=False)
        # Modello cavo tutto rovesciato: si raddrizza intero e la cavità resta tale.
        info, cleaning, mesh = examine(reversed_faces(concatenate([outer, reversed_faces(inner)])))
        self.assert_info(info, components=2, cavities=1)
        self.assertEqual(cleaning["flipped_faces"], len(mesh.faces))

    def test_orientation_is_repaired(self):
        cases = {
            "facce sparse": (reversed_faces(icosphere(3, 10), slice(0, 300)), 300),
            "tutto rovesciato": (reversed_faces(box((20, 20, 20))), 12),
            "un pezzo separato": (concatenate([box((20, 20, 20)), reversed_faces(moved(box((5, 5, 5)), 30, 0, 0))]), 12),
            "un pezzo compenetrato": (concatenate([box((20, 20, 20)), reversed_faces(moved(box((4, 4, 4)), 10, 1, 2))]), 12),
        }
        for name, (mesh, flipped) in cases.items():
            with self.subTest(name):
                info, cleaning, result = examine(mesh)
                self.assertEqual(cleaning["flipped_faces"], flipped)
                self.assertEqual(info["cavities"], 0)
                self.assertGreater(min(part.volume for part in result.split()), 0)

    def test_flipped_open_sphere(self):
        sphere = icosphere(3, 10)
        sphere.update_faces(sphere.triangles_center[:, 2] < 9)
        _, cleaning, mesh = examine(reversed_faces(sphere))
        self.assertEqual(cleaning["flipped_faces"], len(mesh.faces))

    def test_moebius_strip(self):
        info, _, _ = examine(moebius_strip())
        self.assertEqual((info["non_orientable_shells"], info["holes"], info["healthy"]), (1, 1, False))

    def test_duplicate_and_collapsed_faces(self):
        cube = box((20, 20, 20))
        faces = np.concatenate([cube.faces, cube.faces[:3], cube.faces[3:5, ::-1], [[0, 0, 1]]])
        info, cleaning, _ = examine(trimesh.Trimesh(cube.vertices, faces, process=False))
        self.assert_info(info, triangles=12, healthy=True)
        self.assertEqual((cleaning["duplicate_faces_removed"], cleaning["collapsed_faces_removed"]), (5, 1))

    def test_non_manifold_edge(self):
        # Due cubi uniti lungo uno spigolo: quattro facce su quello spigolo.
        info, _, _ = examine(concatenate([box((10, 10, 10)), moved(box((10, 10, 10)), 10, 10, 0)]))
        self.assert_info(info, non_manifold_edges=1, pinched_vertices=0, healthy=False)
        self.assertAlmostEqual(info["volume_mm3"], 2000, places=5)

    def test_pinched_vertices(self):
        # Due cubi che si toccano in un vertice: una componente, due superfici.
        info, _, _ = examine(concatenate([box((10, 10, 10)), moved(box((10, 10, 10)), 10, 10, 10)]))
        self.assert_info(info, vertices=15, pinched_vertices=1, through_holes=0)
        # Due punti lontani di un toro fatti coincidere: il foro resta uno solo.
        ring = torus(10, 3)
        vertices, faces = np.array(ring.vertices), np.array(ring.faces)
        a, b = vertices[:, 0].argmax(), vertices[:, 0].argmin()
        vertices[b] = vertices[a]
        info = diagnose.topology(trimesh.Trimesh(vertices, np.where(faces == b, a, faces), process=False))
        self.assertEqual((info["pinched_vertices"], info["through_holes"]), (1, 1))

    def test_degenerate_face_is_reported_not_removed(self):
        # Un vertice a metà spigolo, usato da un triangolo ad area nulla: toglierlo aprirebbe un buco.
        cube = box((20, 20, 20))
        a, b, c = cube.faces[0]
        vertices = np.vstack([cube.vertices, (cube.vertices[a] + cube.vertices[b]) / 2])
        split = np.concatenate([cube.faces[1:], [[a, 8, c], [8, b, c], [8, a, b]]])
        info, _, _ = examine(trimesh.Trimesh(vertices, split, process=False))
        self.assertEqual((info["degenerate_faces"], info["holes"]), (1, 0))

    def test_consistency_does_not_depend_on_face_order(self):
        mesh = torus(10, 3)
        random = np.random.default_rng(1)
        faces = random.permutation(np.array(mesh.faces))
        flipped = random.random(len(faces)) < 0.4
        faces[flipped] = faces[flipped][:, ::-1]
        fixed, _, _ = make_consistent(faces, build_edges(faces, len(mesh.vertices)))
        self.assertTrue(trimesh.Trimesh(mesh.vertices, fixed, process=False).is_winding_consistent)


class ReportTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def report(self, source, *options, code=0):
        out, err = stdio.StringIO(), stdio.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            self.assertEqual(main([str(source), "-o", str(self.folder / "out"), *options]), code, err.getvalue())
        return json.loads((self.folder / "out" / f"{source.stem}_report.json").read_text(encoding="utf-8")), out.getvalue()

    def test_formats_give_the_same_diagnosis(self):
        # Alto 40 lungo l'asse verticale di ogni formato.
        for extension, extents in {"glb": (1, 4, 2), "obj": (1, 4, 2), "stl": (1, 2, 4), "ply": (1, 2, 4)}.items():
            with self.subTest(extension):
                source = self.folder / f"modello_{extension}.{extension}"
                box(extents).export(source)
                report, _ = self.report(source, "--size", "40", "--diagnose")
                info = report["diagnosis"]
                np.testing.assert_allclose(info["size_mm"], [10, 20, 40], atol=1e-3)
                self.assertAlmostEqual(info["volume_mm3"], 8000, delta=0.1)
                self.assertTrue(info["healthy"])

    def test_obj_with_quads_groups_and_materials(self):
        source = self.folder / "quad.obj"
        source.write_text(
            "mtllib manca.mtl\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 1\nv 1 0 1\nv 1 1 1\nv 0 1 1\n"
            "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\ng uno\nusemtl a\nf 1/1 4/2 3/3 2/4\nf 5/1 6/2 7/3 8/4\nf 1/1 2/2 6/3 5/4\n"
            "g due\nusemtl b\nf 2/1 3/2 7/3 6/4\nf 3/1 4/2 8/3 7/4\nf 4/1 1/2 5/3 8/4\n"
        )
        report, _ = self.report(source, "--size", "10", "--diagnose")
        info = report["diagnosis"]
        self.assertEqual((info["triangles"], info["components"], info["healthy"]), (12, 1, True))

    def test_up_axis_can_be_forced(self):
        source = self.folder / "modello.stl"
        box((1, 4, 2)).export(source)
        report, _ = self.report(source, "--size", "40", "--diagnose", "--up", "y")
        np.testing.assert_allclose(report["diagnosis"]["size_mm"], [10, 20, 40], atol=1e-3)

    def test_diagnose_only_writes_only_the_report(self):
        source = self.folder / "modello.glb"
        box((1, 1, 0.01)).export(source)
        report, text = self.report(source, "--size", "50", "--diagnose", "--process", "filament")
        self.assertEqual(len(list((self.folder / "out").iterdir())), 1)
        self.assertEqual(report["diagnosis"]["thickness"]["limit_mm"], 1.0)
        self.assertTrue(any("più sottile di 1 mm" in warning for warning in report["warnings"]))
        self.assertIn("chiusa e sana", text)

    def test_detached_pieces_are_reported(self):
        source, small = self.folder / "due.stl", box((2, 2, 2))
        small.apply_translation((10, 0, 0))
        concatenate([box((10, 10, 10)), small]).export(source)
        for more in ((), ("--voxel", "0.5")):
            report, _ = self.report(source, "--size", "16", *more)
            warning = next(text for text in report["warnings"] if "pezzi staccati" in text)
            self.assertIn("2 pezzi staccati", warning)
            self.assertIn("uno lungo 2 mm", warning)
        report, _ = self.report(source, "--size", "16", "--target", "sculpt", "--no-decimate")
        self.assertFalse(any("pezzi staccati" in text for text in report["warnings"]))

    def test_full_run_and_failure_are_reported(self):
        source = self.folder / "pieno.glb"
        torus(1, 0.3).export(source)
        report, _ = self.report(source, "--size", "30", "--voxel", "0.5")
        self.assertEqual(report["result"]["through_holes"], 1)
        self.assertTrue(Path(report["output"]).is_file())
        source = self.folder / "aperto.glb"
        moebius_strip().export(source)
        report, _ = self.report(source, "--size", "20", "--voxel", "0.5", code=1)
        self.assertEqual(report["diagnosis"]["holes"], 1)
        self.assertIn("sparire", report["error"])
        self.assertNotIn("output", report)


if __name__ == "__main__":
    unittest.main()
