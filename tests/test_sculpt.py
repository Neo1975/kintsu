"""Uscita per la scultura: riferimento denso e copia leggera, sovrapposti e chiusi."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from trimesh.creation import icosphere, torus

from meshclean.cli import job
from meshclean.cli.main import main
from meshclean.core import diagnose
from meshclean.core.deviation import Reference
from meshclean.core.io import load, normalize


class SculptTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def run_job(self, mesh, *options):
        """Rapporto dell'esecuzione."""
        source = self.folder / "prova.obj"
        mesh.export(source)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main([str(source), "--target", "sculpt", "-o", str(self.folder), *options]), 0)
        return json.loads((self.folder / "prova_report.json").read_text(encoding="utf-8"))

    def test_two_files_without_size(self):
        ring = torus(3, 1, major_sections=160, minor_sections=60)  # asse Z: nell'OBJ è disteso di lato
        report = self.run_job(ring, "--faces", "3000")
        self.assertEqual(Path(report["output"]).name, "prova_reference.obj")
        reference, light = load(report["output"]), load(report["light_copy"])
        self.assertEqual((len(reference.faces), len(light.faces)), (len(ring.faces), 3000))
        self.assertAlmostEqual(np.ptp(reference.vertices, axis=0).max(), 100, places=3)
        # Stesso orientamento del file di partenza, con Y verso l'alto.
        np.testing.assert_allclose(np.ptp(reference.vertices, axis=0) / 100, np.ptp(ring.vertices, axis=0) / 8, atol=1e-3)
        for mesh in (reference, light):
            found = diagnose.topology(mesh)
            self.assertEqual((found["boundary_edges"], found["non_manifold_edges"], found["pinched_vertices"], found["through_holes"]), (0, 0, 0, 1))
        self.assertLess(Reference(reference).compare(light)["p99_mm"], 0.5)
        self.assertGreater(light.volume, 0)
        self.assertEqual(report["parameters"]["size_mm"], job.SCULPT_SIZE_MM)
        self.assertAlmostEqual(report["parameters"]["tolerance_mm"], 0.001 * np.linalg.norm(np.ptp(reference.vertices, axis=0)), places=5)

    def test_written_files_read_back_the_same(self):
        ball = icosphere(3, 5)
        ball.apply_scale((1, 2, 3))
        report = self.run_job(ball, "--size", "60", "--no-decimate")
        self.assertNotIn("light_copy", report)
        self.assertEqual(report["parameters"]["tolerance_mm"], 0.05)
        expected, _ = normalize(load(self.folder / "prova.obj"), 60, "y")
        again, _ = normalize(load(report["output"]), 60, "y")
        np.testing.assert_allclose(np.sort(again.vertices, axis=0), np.sort(expected.vertices, axis=0), atol=1e-4)

    def test_light_model_has_no_smaller_copy(self):
        report = self.run_job(icosphere(3, 5))
        self.assertEqual(report["decimation"]["trials"], [])
        self.assertEqual(len(load(report["light_copy"]).faces), len(load(report["output"]).faces))

    def test_page_writes_both_files_again(self):
        with mock.patch("meshclean.cli.main.open_review"):
            report = self.run_job(torus(3, 1, major_sections=60, minor_sections=30), "--faces", "1000", "--review")
        written = [Path(report[key]) for key in ("output", "light_copy")]
        for path in written:
            path.unlink()
        with contextlib.redirect_stdout(io.StringIO()):
            job.rebuild(self.folder / "prova_review")
        self.assertEqual([len(load(path).faces) for path in written], [3600, 1000])
        again = json.loads((self.folder / "prova_report.json").read_text(encoding="utf-8"))
        self.assertEqual(again["parameters"], report["parameters"])

    def test_options_that_do_not_fit(self):
        for options in (["--target", "sculpt", "--format", "3mf"], ["--target", "print"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["prova.obj", *options])


if __name__ == "__main__":
    unittest.main()
