"""Appoggio sul piano di stampa: parte della base che entra nel primo strato, e avviso."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh

from meshclean.cli.main import main
from meshclean.core.footing import footing, share_below
from tests.shapes import relief_plate


def wave(x, y):
    """Onda tra 0 e 0,2 mm: metà sta sotto 0,1 mm."""
    return 0.1 + 0.1 * np.cos(2 * np.pi * x / 10)


def measure(mesh):
    return footing(np.asarray(mesh.vertices), np.asarray(mesh.faces))


class FootingTest(unittest.TestCase):
    def test_share_of_a_triangle(self):
        heights = np.array([[0, 1, 1], [1, 0, 0], [0, 1, 2], [0, 0, 0], [3, 3, 3], [0, 2, 1]], dtype=float)
        np.testing.assert_allclose(share_below(heights, 0.5), [0.25, 0.75, 0.125, 1, 0, 0.125])
        np.testing.assert_allclose(share_below(heights, 1.0), [1, 1, 0.5, 1, 0, 0.5])

    def test_flat_wavy_and_round_bases(self):
        flat, wavy = measure(relief_plate()), measure(relief_plate(bottom=wave))
        self.assertAlmostEqual(flat["area_mm2"], 1200, delta=0.1)
        self.assertAlmostEqual(flat["first_layer_ratio"], 1)
        self.assertAlmostEqual(wavy["area_mm2"], 1200, delta=5)
        self.assertAlmostEqual(wavy["first_layer_ratio"], 0.5, delta=0.02)
        self.assertNotIn("sink_mm", flat)
        # L'onda è alta 0,2 mm: abbassandola di 0,1 mm entra tutta.
        self.assertEqual(wavy["sink_mm"], 0.1)
        self.assertAlmostEqual(wavy["sunk_ratio"], 1, delta=0.01)
        # In una sfera la superficie cresce in proporzione all'altezza.
        ball = measure(trimesh.creation.icosphere(subdivisions=6, radius=20))
        self.assertAlmostEqual(ball["first_layer_ratio"], 0.2, delta=0.02)
        self.assertIsNone(ball["sink_mm"])

    def test_the_height_does_not_matter(self):
        mesh = relief_plate(bottom=wave)
        mesh.apply_translation([5, 5, -70])
        self.assertAlmostEqual(measure(mesh)["first_layer_ratio"], 0.5, delta=0.02)


class FootingCommandTest(unittest.TestCase):
    def run_cli(self, *options):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "lastra.stl"
            relief_plate(bottom=wave).export(source)
            text = io.StringIO()
            with contextlib.redirect_stdout(text):
                self.assertEqual(main([str(source), "--size", "40", "-o", folder, *options]), 0)
            report = json.loads((Path(folder) / "lastra_report.json").read_text(encoding="utf-8"))
        return report, [warning for warning in report["warnings"] if "non poggia bene" in warning], text.getvalue()

    def test_wavy_base_warns_for_filament_only(self):
        report, warnings, text = self.run_cli("--process", "filament")
        self.assertEqual(report["decimation"]["tolerance_mm"], 0.05)
        self.assertAlmostEqual(report["result"]["base"]["first_layer_ratio"], 0.5, delta=0.1)
        self.assertEqual(len(warnings), 1)
        self.assertIn("--flatten planes", warnings[0])
        self.assertIn("abbassare il modello di 0.1 mm", warnings[0])
        self.assertIn("base d'appoggio", text)
        report, warnings, _ = self.run_cli()
        self.assertAlmostEqual(report["result"]["base"]["first_layer_ratio"], 0.5, delta=0.1)
        self.assertEqual(warnings, [])

    def test_flattening_fixes_the_base(self):
        report, warnings, _ = self.run_cli("--process", "filament", "--flatten", "planes")
        self.assertGreater(report["result"]["base"]["first_layer_ratio"], 0.95)
        self.assertEqual(warnings, [])


if __name__ == "__main__":
    unittest.main()
