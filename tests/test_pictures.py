"""Viste e sezioni del modello, e immagini delle zone e dei fori da controllare."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from meshclean.cli.job import rebuild
from meshclean.cli.main import main
from meshclean.core.render import SHARP, Look, View, section
from meshclean.core.seam import Solid
from meshclean.review import data, pictures
from tests.shapes import drilled_plate, touching_blocks

SIZE = (240, 160)


class RenderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Lastra di 20 x 12 x 3 mm con un foro di 4 mm.
        cls.plate = Solid(drilled_plate([(0, 0, 4.0)], size=(20, 12, 3)))

    def area(self, view):
        return section(self.plate, view).sum() * (view.pixel_mm / SHARP) ** 2

    def test_section_fills_only_the_material(self):
        self.assertAlmostEqual(self.area(View([0, 0, 0.01], [0, 0, 1], 24, SIZE)), 20 * 12 - np.pi * 4, delta=2)
        self.assertAlmostEqual(self.area(View([0, 0.01, 0], [0, -1, 0], 24, SIZE)), (20 - 4) * 3, delta=1)
        self.assertEqual(self.area(View([0, 0, 9], [0, 0, 1], 24, SIZE)), 0)
        # Un ritaglio che comincia dentro il materiale conta anche ciò che sta fuori dal bordo.
        self.assertTrue(section(self.plate, View([7, 4, 0.01], [0, 0, 1], 2, SIZE)).all())

    def test_paint_goes_where_the_points_are(self):
        view = View([0, 0, 0], [0, 0, 1], 24, SIZE)
        red = np.array([1.0, 0, 0])
        image = np.asarray(Look(self.plate, view).shade(lambda points: (np.tile(red, (len(points), 1)), (points[:, 0] > 5) * 1.0))).astype(int)
        painted = image[:, :, 0] - image[:, :, 1] > 80
        inside, outside, through = (np.round(view.project(np.array([point], dtype=float))[0]).astype(int) for point in ((7, 0, 1), (-7, 0, 1), (0, 0, 1)))
        self.assertTrue(painted[inside[1], inside[0]])
        self.assertFalse(painted[outside[1], outside[0]])
        # Attraverso il foro si vede lo sfondo.
        self.assertEqual(tuple(image[through[1], through[0]]), tuple(image[0, 0]))

    def test_the_way_through_a_hole_is_its_axis(self):
        turn = np.linspace(0, 2 * np.pi, 20, endpoint=False)
        loop = np.column_stack([1.9 * np.cos(turn), 1.9 * np.sin(turn), np.zeros(20)])
        sides, share = pictures.best_sides(self.plate, loop, likes=np.array([0, 0, 1.0]))
        self.assertGreater(abs(sides[0][2]), 0.95)
        self.assertEqual(share, 1)


class PicturesTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.out = Path(temporary.name)
        self.source = self.out / "blocchi.stl"
        touching_blocks().export(self.source)

    def run_main(self, *arguments):
        with mock.patch("meshclean.cli.main.open_review") as opened:
            self.assertEqual(main([str(argument) for argument in arguments]), 0)
        return json.loads((self.out / "blocchi_pictures" / "pictures.json").read_text(encoding="utf-8")), opened.called

    def test_pictures_follow_the_choices(self):
        found, opened = self.run_main(self.source, "--size", "10", "-o", self.out, "--no-decimate", "--pictures")
        self.assertFalse(opened)
        self.assertEqual(len(found["zones"]) + found["zones_not_pictured"], 1)
        # Dei fori spariti con la zona si mostrano solo quelli larghi, che potevano essere voluti.
        self.assertGreater(len(found["holes"]), 0)
        for hole in found["holes"]:
            self.assertEqual(hole["now"], "gone")
            self.assertGreater(hole["diameter_mm"], 1)
        self.assertGreater(found["holes_gone_with_zones"], 0)

        folder = self.out / "blocchi_review"
        scene = data.load_scene(folder)
        scene["views"][0]["zones"][0]["choice"] = "keep"
        data.save_scene(folder, scene)
        data.save_choices(self.out / scene["choices"], scene["size_mm"], scene["views"][0]["holes"], scene["views"][0]["zones"])
        found, opened = self.run_main(folder, "--pictures")
        self.assertFalse(opened)
        self.assertFalse(found["up_to_date"])
        self.assertTrue(found["zones"][0]["done"])
        rebuild(folder)
        found, _ = self.run_main(folder, "--pictures")
        self.assertTrue(found["up_to_date"])
        # Una zona con una scelta si mostra anche se era sicura, e i suoi forellini tornano nell'elenco.
        zone = found["zones"][0]
        self.assertEqual((zone["choice"], zone["done"]), ("keep", False))
        self.assertGreater(len(found["holes"]), 0)
        for hole in found["holes"]:
            self.assertEqual(hole["choice"], "close" if hole["diameter_mm"] <= 1 else "keep")
            self.assertEqual(hole["now"], "closed" if hole["diameter_mm"] <= 1 else "open")
        for name in {zone["picture"], *(hole["picture"] for hole in found["holes"])}:
            with Image.open(self.out / "blocchi_pictures" / name) as image:
                self.assertLess(max(image.size), 1600)

    def test_diagnosis_shows_only_the_original(self):
        found, _ = self.run_main(self.source, "--size", "10", "-o", self.out, "--diagnose", "--pictures")
        self.assertTrue(found["up_to_date"])
        self.assertGreater(len(found["holes"]), 0)
        self.assertEqual({hole["now"] for hole in found["holes"]}, {"open"})

    def test_folder_without_review(self):
        self.assertEqual(main([str(self.out), "--pictures"]), 1)


if __name__ == "__main__":
    unittest.main()
