"""Il 3MF contiene gli stessi vertici e le stesse facce della mesh controllata."""

import contextlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock
from xml.etree import ElementTree

import numpy as np
from trimesh.creation import box, icosphere

from meshclean.cli.main import main
from meshclean.core import threemf
from meshclean.core.io import save_mesh

CORE = "{http://schemas.microsoft.com/3dmanufacturing/core/2015/02}"


def read_3mf(path):
    """Unità, vertici, facce e spostamento sul piatto."""
    with zipfile.ZipFile(path) as package:
        rules = ElementTree.fromstring(package.read("_rels/.rels"))
        ElementTree.fromstring(package.read("[Content_Types].xml"))
        model = ElementTree.fromstring(package.read(rules[0].get("Target").lstrip("/")))
    vertices = np.array([[item.get(axis) for axis in "xyz"] for item in model.iter(CORE + "vertex")], dtype=np.float32)
    faces = np.array([[item.get(key) for key in ("v1", "v2", "v3")] for item in model.iter(CORE + "triangle")], dtype=np.int64)
    placed = np.array(model.find(f"{CORE}build/{CORE}item").get("transform").split(), dtype=float)
    return model.get("unit"), vertices, faces, placed


class ThreemfTest(unittest.TestCase):
    def test_same_mesh(self):
        ball = icosphere(3, 7.123456)
        ball.apply_translation((1 / 3, -40, 1e-7))
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(threemf, "XML_ROWS", 100):
            path = Path(folder) / "nuova" / "palla.3mf"
            save_mesh(ball, path)
            unit, vertices, faces, placed = read_3mf(path)
        self.assertEqual(unit, "millimeter")
        np.testing.assert_array_equal(vertices, ball.vertices.astype(np.float32))
        np.testing.assert_array_equal(faces, ball.faces)
        np.testing.assert_array_equal(placed[:9], np.eye(3).ravel())
        np.testing.assert_allclose(vertices.min(axis=0) + placed[9:], 0, atol=1e-5)

    def test_command_line(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "cubo.stl"
            box((10, 20, 30)).export(source)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main([str(source), "--size", "60", "--format", "3mf", "-o", folder]), 0)
            report = json.loads((Path(folder) / "cubo_report.json").read_text(encoding="utf-8"))
            self.assertEqual(Path(report["output"]).name, "cubo_repaired.3mf")
            _, vertices, faces, _ = read_3mf(report["output"])
            self.assertFalse((Path(folder) / "cubo_repaired.stl").exists())
        np.testing.assert_allclose(np.ptp(vertices, axis=0), [20, 40, 60], atol=1e-4)
        self.assertEqual(len(faces), report["result"]["triangles"])


if __name__ == "__main__":
    unittest.main()
