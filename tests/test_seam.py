"""Superfici che si toccano a tratti: zone trovate, unione e separazione, scelte dell'utente."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import trimesh

from meshclean.cli.job import rebuild
from meshclean.cli.main import main
from meshclean.core import diagnose, seam, seam_fix
from meshclean.core.deviation import build_tree
from meshclean.core.errors import MeshcleanError
from meshclean.core.holes import match_by_place
from meshclean.review import data
from meshclean.review.server import ReviewServer
from tests.shapes import drilled_plate, from_distance, touching_blocks

GAP_MM = 0.3


def held_strap():
    """Una cinghia a 0,6 mm da una lastra, tenuta solo da quattro attacchi sottili."""
    def distance(x, y, z):
        plate = np.max([abs(x) - 10, abs(y) - 4, abs(z) - 1.5], axis=0)
        # Al centro è più vicina: lì il vuoto è sotto il minimo.
        low = 1.7 + 0.004 * x * x
        strap = np.max([abs(x) - 9, abs(y) - 1.5, low - z, z - low - 1.5], axis=0)
        joints = np.min([np.maximum(np.hypot(x - at, y) - 0.3, abs(z - 1.8) - 0.6) for at in (-7, -2.5, 2.5, 7)], axis=0)
        return np.min([plate, strap, joints], axis=0)

    return from_distance(distance, [-10, -4, -1.5], [10, 4, 4], 0.1)


class FindTest(unittest.TestCase):
    def test_wanted_details_are_not_seams(self):
        self.assertIsNone(seam.find_seams(drilled_plate([(x, y, 0.8) for x in (-3, -1, 1, 3) for y in (-2, 0, 2)], size=(12, 8, 3)), GAP_MM))

        def slot(x, y, z):
            return np.maximum(np.max([abs(x) - 5, abs(y) - 5, abs(z) - 3], axis=0), -np.maximum(abs(x) - 0.125, -1 - z))

        self.assertIsNone(seam.find_seams(from_distance(slot, [-5, -5, -3], [5, 5, 3], 0.05), GAP_MM))

    def test_a_strap_on_few_joints_is_left_to_the_user(self):
        mesh = held_strap()
        seams = seam.find_seams(mesh, GAP_MM)
        self.assertEqual([(zone["held"], zone["sure"]) for zone in seams.zones], [(True, False)])
        result, _ = seam_fix.fix_seams(mesh, seams)
        self.assertEqual(diagnose.topology(result)["components"], 1)
        seams.zones[0]["choice"] = "split"
        result, _ = seam_fix.fix_seams(mesh, seams)
        self.assertEqual(diagnose.topology(result)["components"], 2)


class FixTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh = touching_blocks()
        cls.before = diagnose.topology(cls.mesh)
        cls.seams = seam.find_seams(cls.mesh, GAP_MM)

    def fix(self, choice="auto", kept=()):
        for zone in self.seams.zones:
            zone["choice"] = choice
        result, found = seam_fix.fix_seams(self.mesh, self.seams, kept)
        return result, diagnose.inspect(result, None), found

    def test_one_clean_border(self):
        self.assertGreaterEqual(self.before["through_holes"], 5)
        result, after, found = self.fix()
        self.assertTrue(found[0]["done"])
        self.assertEqual((after["through_holes"], after["components"], after["self_intersecting_faces"]), (0, 1, 0))
        self.assertFalse(self.seams.zones[0]["held"])
        # Lontano dalla fessura la superficie resta la stessa: sulle parti piane può solo avere meno vertici.
        far = np.asarray(self.mesh.vertices, dtype=float)[abs(self.mesh.vertices[:, 0]) > 1.6]
        vertices, faces = np.asarray(result.vertices, dtype=float), np.asarray(result.faces)
        self.assertLess(np.sqrt(np.max(build_tree(vertices, faces).squared_distance(vertices, faces, far)[0])), 1e-5)

    def test_keep_changes_nothing(self):
        result, after, found = self.fix("keep")
        self.assertFalse(found[0]["done"])
        self.assertEqual((after["through_holes"], len(result.faces)), (self.before["through_holes"], len(self.mesh.faces)))

    def test_join_fills_more_than_auto(self):
        auto, (_, after, joined) = self.fix()[2], self.fix("join")
        self.assertGreater(joined[0]["added_mm3"], auto[0]["added_mm3"])
        self.assertEqual(joined[0]["removed_mm3"], 0)
        # Sul bordo può restare un forellino: lo chiude poi la riparazione.
        self.assertLessEqual(after["through_holes"], 1)

    def test_a_hole_to_keep_stays(self):
        info = {**self.before, **diagnose.through_holes(self.mesh, self.before, 1.0)}
        wanted = info["through_hole_list"][-1]
        result, after, _ = self.fix(kept=[wanted])
        known = [{key: wanted[key] for key in ("center_mm", "diameter_mm", "defect")}]
        holes = diagnose.through_holes(result, after, 1.0, known)["through_hole_list"]
        self.assertIn(0, [hole["known"] for hole in holes])

    def test_a_hole_to_keep_stops_the_join(self):
        info = {**self.before, **diagnose.through_holes(self.mesh, self.before, 1.0)}
        (_, _, free), (_, after, stopped) = self.fix("join"), self.fix("join", info["through_hole_list"][-1:])
        self.assertEqual(free[0]["blocked"], 0)
        self.assertGreater(stopped[0]["blocked"], 0.5)
        self.assertGreater(after["through_holes"], 0)

    def test_split_detaches_blocks_that_only_touch(self):
        self.assertEqual(self.before["components"], 1)
        after = self.fix("split")[1]
        self.assertEqual((after["components"], after["through_holes"]), (2, 0))


class DetailTest(unittest.TestCase):
    def test_only_new_cavities_are_filled(self):
        block, old, new = (trimesh.creation.box(size) for size in ((10, 10, 10), (1, 1, 1), (2, 2, 2)))
        old.apply_translation((-2, 0, 0))
        new.apply_translation((2, 0, 0))
        for hollow in (old, new):
            hollow.invert()
        result = seam_fix.fill_new_cavities(trimesh.util.concatenate([block, old, new]), np.concatenate([block.vertices, old.vertices]))
        self.assertAlmostEqual(result.volume, 999)

    def test_a_wide_hole_is_recognized_by_its_place(self):
        def hole(x, diameter, **more):
            return {"center_mm": [x, 0, 0], "diameter_mm": diameter, **more}

        found = [hole(1, 5.2, known=None), hole(20, 3, known=1), hole(40, 9, known=None), hole(60, 2, known=None)]
        match_by_place(found, [hole(0, 5), hole(20, 3), hole(40, 5), hole(63, 2)])
        # Il terzo ha un altro diametro, il quarto è in un altro posto.
        self.assertEqual([one["known"] for one in found], [0, 1, None, None])


class ChoiceTest(unittest.TestCase):
    def test_zone_choices_are_found_again_even_at_another_size(self):
        zones = [{"center_mm": [x, 0, 0], "radius_mm": 2.0, "choice": choice} for x, choice in ((0, "join"), (10, "auto"), (20, "split"))]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "c.json"
            data.save_choices(path, 60, [], zones)
            _, known = data.load_choices(path, 30)
            now = [{"center_mm": [x, 0.3, 0], "radius_mm": 1.0, "choice": "auto"} for x in (10, 5, 0)]
            self.assertEqual(data.mark_zone_choices(now, known), 2)
            self.assertEqual([zone["choice"] for zone in now], ["split", "auto", "join"])
            self.assertEqual(data.mark_zone_choices([{"center_mm": [50, 0, 0], "radius_mm": 1.0, "choice": "auto"}], known), 0)
            path.write_text(json.dumps({"size_mm": 60, "holes": [], "zones": [{"center_mm": [0, 0, 0], "radius_mm": 1, "choice": "boh"}]}))
            with self.assertRaises(MeshcleanError):
                data.load_choices(path, 30)


class ProgramTest(unittest.TestCase):
    def run_main(self, *options):
        with mock.patch("meshclean.cli.main.open_review") as opened:
            self.assertEqual(main([str(self.source), "--size", "10", "-o", str(self.out), *options]), 0)
        report = json.loads((self.out / "blocchi_report.json").read_text(encoding="utf-8"))
        return report, opened.call_args and opened.call_args.args[0]

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.out = Path(temporary.name)
        self.source = self.out / "blocchi.stl"
        touching_blocks().export(self.source)

    def test_choices_from_the_page(self):
        report, folder = self.run_main("--review")
        self.assertEqual((report["result"]["through_holes"], report["seams"]["zones_fixed"]), (0, 1))
        self.assertIn("blocchi_repaired.stl", report["output"])
        server = ReviewServer(folder, rebuild)
        self.addCleanup(server.server_close)
        for wrong in ((9, "join"), (-1, "join"), (0, "boh")):
            with self.assertRaises(ValueError):
                server.choose_zone(*wrong)
        self.assertEqual(server.choose_zone(0, "keep"), {"choice": "keep"})
        rebuild(folder)
        self.assertEqual(json.loads((folder / "scene.json").read_text(encoding="utf-8"))["applied_zones"], ["keep"])
        # Senza la correzione i forellini si chiudono uno per uno, e la scelta vale anche per le esecuzioni successive.
        report, _ = self.run_main()
        self.assertEqual(report["seams"]["zones_fixed"], 0)
        self.assertGreater(report["repair"]["holes_closed"], 0)

    def test_without_seams(self):
        report, _ = self.run_main("--no-seams", "--diagnose")
        self.assertEqual(report["diagnosis"]["seams"]["zones"], [])


if __name__ == "__main__":
    unittest.main()
