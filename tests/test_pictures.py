"""Viste e sezioni del modello, e immagini delle zone e dei fori da controllare."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from meshclean.cli.main import main
from meshclean.core.render import SHARP, Look, View, section
from meshclean.core.seam import Solid
from meshclean.review import data, pictures
from tests.shapes import drilled_plate, relief_plate, touching_blocks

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

    def test_relief_is_the_depth_of_a_drawing(self):
        def groove(x, y):
            return -0.2 * ((abs(x - 20) < 1) & (abs(y - 15) < 5))

        def relief(top):
            # Vista di sbieco: la pendenza della faccia non deve sembrare profondità.
            return pictures.Relief(Look(Solid(relief_plate(top=top)), View([20, 15, 4], [0.2, 0, 1], 16, SIZE)))

        drawn, half, lost = relief(groove), relief(lambda x, y: groove(x, y) / 2), relief(None)
        full_mm = drawn.full_mm()
        self.assertAlmostEqual(full_mm, 0.2, delta=0.02)
        color, weight = drawn.painter(full_mm)(np.array([[20, 15, 3.8], [25, 15, 4.0]]))
        self.assertGreater(weight[0], 0.7)
        self.assertLess(weight[1], 0.1)
        self.assertLess(color[0].max(), 0.5)
        self.assertEqual(drawn.kept(drawn, full_mm), 1)
        self.assertAlmostEqual(drawn.kept(half, full_mm), 0.5, delta=0.1)
        self.assertLess(drawn.kept(lost, full_mm), 0.1)

    def test_the_way_through_a_hole_is_its_axis(self):
        turn = np.linspace(0, 2 * np.pi, 20, endpoint=False)
        loop = np.column_stack([1.9 * np.cos(turn), 1.9 * np.sin(turn), np.zeros(20)])
        sides, share = pictures.best_sides(self.plate, loop, likes=np.array([0, 0, 1.0]))
        self.assertGreater(abs(sides[0][2]), 0.95)
        self.assertEqual(share, 1)


def engraving(x, y):
    """Righe incise 0,3 mm in un angolo di 8 x 6 mm, meno dell'1% della superficie."""
    inside = (x > 28) & (x < 36) & (y > 20) & (y < 26)
    return -0.15 * inside * (1 - np.cos(2 * np.pi * (x - 28)))


class DetailsTest(unittest.TestCase):
    def test_a_lost_engraving_comes_first(self):
        engraved, plain = (Solid(relief_plate(top=top)) for top in (engraving, None))
        # 0,3 mm è entro il rumore ammesso qui, quindi non conta come riparazione.
        first = pictures.most_changed(pictures.Changes(engraved, plain, 0.35, 0.5))[0]
        self.assertTrue((abs(first["center_mm"] - [32, 23, 4]) < [5, 4, 0.5]).all(), first)
        self.assertGreater(first["toward"][2], 0.7)
        self.assertEqual(pictures.most_changed(pictures.Changes(engraved, engraved, 0.35, 0.5)), [])

    def test_a_faint_drawing_is_not_hidden_by_facets(self):
        def waves(x):
            return 0.6 * np.sin(2 * np.pi * x / 4) * (x < 20)

        def drawn(x, y):
            return waves(x) + engraving(x, y) / 5

        def facets(x, y):
            # Le onde a tratti dritti di 0,5 mm, scostati al massimo di 0,05 mm, e il disegno perso.
            start = np.floor(2 * x) / 2
            return waves(start) + (x - start) * 2 * (waves(start + 0.5) - waves(start))

        before, after = (Solid(relief_plate(top=top, size=(40, 30, 6))) for top in (drawn, facets))
        places = pictures.most_changed(pictures.Changes(before, after, 0.35, 0.5))
        self.assertEqual([place["reason"] for place in places], ["lost", "lost", "turned"])
        self.assertTrue((abs(places[0]["center_mm"] - [32, 23, 6]) < [5, 4, 0.5]).all(), places)
        # Sulle onde le normali girano di più, ma il disegno si riconosce ancora.
        self.assertLess(places[2]["center_mm"][0], 21)
        self.assertGreater(places[2]["turned_deg"], places[0]["turned_deg"])

    def test_repaired_places_are_left_to_their_pictures(self):
        engraved, plain = (Solid(relief_plate(top=top)) for top in (engraving, None))
        places = pictures.most_changed(pictures.Changes(engraved, plain, 0.0, 0.1))
        self.assertEqual([place for place in places if place["turned_deg"] > 20], [])

    def test_picture_and_list(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            relief_plate(top=engraving).export(folder / "lastra.stl")
            # "precise" conserva il disegno: per avere qualcosa da mostrare serve "fast".
            options = ["--quality", "draft", "--reduction", "fast", "-o", name, "--pictures"]
            self.assertEqual(main([str(folder / "lastra.stl"), "--size", "40", *options]), 0)
            found = json.loads((folder / "lastra_pictures" / "pictures.json").read_text(encoding="utf-8"))["details"]
            self.assertGreater(len(found), 0)
            self.assertTrue({"depth_mm", "kept_ratio"} <= set(found[0]))
            with Image.open(folder / "lastra_pictures" / found[0]["picture"]) as image:
                self.assertLess(max(image.size), 1600)
            # Senza ridurre le facce non cambia nulla: la tavola di prima sparisce.
            self.assertEqual(main([str(folder / "lastra.stl"), "--size", "40", "--no-decimate", "-o", name, "--pictures"]), 0)
            self.assertFalse((folder / "lastra_pictures" / "details.png").exists())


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
        found, opened = self.run_main(folder, "--choose", "zone1=keep", "hole1=keep", "--pictures")
        self.assertFalse(opened)
        self.assertTrue(found["up_to_date"])
        # Una zona con una scelta si mostra anche se era sicura, e i suoi forellini tornano nell'elenco.
        zone = found["zones"][0]
        self.assertEqual((zone["choice"], zone["done"]), ("keep", False))
        self.assertGreater(len(found["holes"]), 0)
        for hole in found["holes"]:
            closed = hole["diameter_mm"] <= 1 and hole["number"] != 1
            self.assertEqual((hole["choice"], hole["now"]), ("close", "closed") if closed else ("keep", "open"))
        self.assertLessEqual(found["holes"][0]["diameter_mm"], 1)
        saved = json.loads((self.out / "blocchi_choices.json").read_text(encoding="utf-8"))
        self.assertEqual(([zone["choice"] for zone in saved["zones"]], [hole["defect"] for hole in saved["holes"]]), (["keep"], [False]))
        # Un numero sbagliato non cambia nulla, nemmeno le scelte giuste che ha accanto.
        self.assertEqual(main([str(folder), "--choose", "zone1=auto", "zone9=join"]), 1)
        self.assertEqual(data.load_scene(folder)["views"][0]["zones"][0]["choice"], "keep")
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
        self.assertEqual(main([str(self.out), "--choose", "zone1=join"]), 1)

    def test_choices_need_a_folder_and_a_known_word(self):
        for wrong in ([self.source, "--size", "10", "--choose", "zone1=join"], [self.out, "--choose", "zone1=close"], [self.out, "--choose", "foro1=keep"], [self.out, "--choose", "hole=keep"]):
            with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
                main([str(argument) for argument in wrong])


if __name__ == "__main__":
    unittest.main()
