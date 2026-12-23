"""Misura dei fori passanti su forme dai diametri noti."""

import unittest
from unittest import mock

import numpy as np
import trimesh
from trimesh.creation import icosphere, torus
from trimesh.util import concatenate

from meshclean.core import diagnose
from meshclean.core.holes import Surface
from tests.shapes import drilled_plate, from_distance


def measure(mesh, limit=1.0):
    info = diagnose.topology(mesh)
    assert info["volume_mm3"] > 0
    return info["through_holes"], diagnose.through_holes(mesh, info, limit)


class HolesTest(unittest.TestCase):
    def assert_diameters(self, mesh, expected, delta=0.05):
        count, result = measure(mesh)
        self.assertEqual(count, len(expected))
        self.assertEqual(result["unmeasured_through_holes"], 0)
        np.testing.assert_allclose([hole["diameter_mm"] for hole in result["through_hole_list"]], expected, atol=delta)
        return result

    def test_drilled_plate(self):
        result = self.assert_diameters(drilled_plate([(-12, 0, 0.5), (-8, 2, 0.8), (-3, -1, 1.2), (3, 0, 4), (10, 0, 6)]),
                                       [0.5, 0.8, 1.2, 4, 6])
        self.assertEqual(result["small_through_holes"], 2)
        first = result["through_hole_list"][0]
        np.testing.assert_allclose(first["center_mm"][:2], [-12, 0], atol=0.05)
        self.assertAlmostEqual(abs(first["axis"][2]), 1, delta=0.01)

    def test_narrowest_point_of_a_tunnel_with_several_necks(self):
        # Tre strozzature lungo un tunnel di 16 mm: 1,4 mm, 1,2 mm e 1,0 mm.
        def distance(x, y, z):
            radius = 1.2 - sum((1.2 - size / 2) * np.exp(-(((z - at) / 1.2) ** 2)) for at, size in ((-6, 1.4), (0, 1.2), (6, 1.0)))
            return np.maximum(np.max([abs(x) - 5, abs(y) - 5, abs(z) - 8], axis=0), 0.8 * (radius - np.hypot(x, y)))

        result = self.assert_diameters(from_distance(distance, [-5, -5, -8], [5, 5, 8], 0.1), [1.0])
        self.assertAlmostEqual(result["through_hole_list"][0]["center_mm"][2], 6, delta=0.3)

    def test_local_search_finds_the_same_loops_as_a_global_one(self):
        mesh = drilled_plate([(-8, 2, 0.8), (-3, -1, 1.2), (3, 0, 4)])
        surface = Surface(np.asarray(mesh.vertices, dtype=float), np.asarray(mesh.faces, dtype=np.int64))
        whole = (np.arange(surface.n), surface.graph, surface.graph_edge)
        for hole in measure(mesh)[1]["through_hole_list"]:
            seed, radius = int(hole["loop_index"][0]), 0.6 * hole["loop_mm"]
            near = surface.short_loops(seed, radius)
            with mock.patch.object(surface, "near_graph", return_value=whole):
                far = surface.short_loops(seed, radius)
            self.assertGreater(len(near), 0)
            self.assertEqual({name: loop.tolist() for name, loop in near.items()}, {name: loop.tolist() for name, loop in far.items()})

    def test_no_holes(self):
        self.assertEqual(measure(icosphere(3, 5))[1]["through_hole_list"], [])

    def test_oblique_slit_has_narrow_width(self):
        def distance(x, y, z):
            block = np.max([abs(x) - 8, abs(y) - 6, abs(z) - 3], axis=0)
            return np.maximum(block, -np.maximum(abs(x - z) / 2**0.5 - 0.2, abs(y) - 2.5))

        result = self.assert_diameters(from_distance(distance, [-8, -6, -3], [8, 6, 3], 0.1), [10.8 / np.pi], 0.1)
        self.assertAlmostEqual(result["through_hole_list"][0]["width_mm"], 0.4, delta=0.03)

    def test_curved_tunnel_and_thin_bridge(self):
        # Un ponte da 0,6 mm crea un foro largo; un tunnel curvo da 0,7 mm crea un foro stretto.
        def distance(x, y, z):
            ball = np.sqrt(x * x + y * y + z * z) - 8
            bridge = np.sqrt((np.hypot(x - 8, z) - 4) ** 2 + y * y) - 0.3
            tunnel = np.sqrt((np.hypot(x + 8, y) - 5) ** 2 + (z - 1) ** 2) - 0.35
            return np.maximum(np.minimum(ball, bridge), -tunnel)

        _, result = measure(from_distance(distance, [-9] * 3, [13, 9, 9], 0.12))
        narrow, wide = result["through_hole_list"]
        self.assertAlmostEqual(narrow["diameter_mm"], 0.7, delta=0.05)
        self.assertGreater(wide["diameter_mm"], 5)
        self.assertGreater(wide["center_mm"][0], 8)

    def test_holes_meeting_inside(self):
        def distance(x, y, z):
            block = np.max([abs(x) - 5, abs(y) - 5, abs(z) - 5], axis=0)
            vertical = np.hypot(x, y) - 1
            side = np.maximum(np.hypot(y, z - 1) - 0.6, -x)
            return np.maximum(block, -np.minimum(vertical, side))

        self.assert_diameters(from_distance(distance, [-5] * 3, [5] * 3, 0.12), [1.2, 2])

    def test_separate_parts(self):
        # Il toro più largo ha un foro di 14 mm, il più stretto di 2.
        far = torus(3, 2, major_sections=96, minor_sections=64).apply_translation([40, 0, 0])
        self.assert_diameters(concatenate([torus(10, 3, major_sections=96, minor_sections=64), far]), [2, 14], 0.2)

    def test_linked_rings(self):
        # Due anelli incatenati ma staccati: ognuno ha solo il proprio foro.
        other = torus(10, 2, major_sections=96, minor_sections=48)
        other.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])).apply_translation([10, 0, 0])
        count, result = measure(concatenate([torus(10, 2, major_sections=96, minor_sections=48), other]))
        self.assertEqual((count, len(result["through_hole_list"])), (2, 2))
        for hole in result["through_hole_list"]:
            self.assertAlmostEqual(hole["diameter_mm"], 16, delta=0.3)

    def test_pinched_vertex(self):
        # Due tori che si toccano in un vertice: ognuno conserva il suo foro.
        ring = torus(10, 3, major_sections=96, minor_sections=48)
        vertices, faces = np.array(ring.vertices), np.array(ring.faces)
        a, b = vertices[:, 0].argmax(), vertices[:, 0].argmin()
        shift = vertices[a] - vertices[b]
        moved = np.where(faces == b, a, faces + len(vertices))
        both = trimesh.Trimesh(np.concatenate([vertices, vertices + shift]), np.concatenate([faces, moved]), process=False)
        self.assertEqual(diagnose.topology(both)["pinched_vertices"], 1)
        self.assert_diameters(both, [14, 14], 0.3)

    def test_surface_through_itself_never_lists_extra_holes(self):
        ring = torus(10, 3, major_sections=96, minor_sections=48)
        vertices = np.array(ring.vertices)
        vertices[vertices[:, 0].argmin()] = vertices[vertices[:, 0].argmax()] - [1, 0, 0]
        count, result = measure(trimesh.Trimesh(vertices, ring.faces, process=False))
        self.assertLessEqual(len(result["through_hole_list"]), count)

    def test_result_does_not_depend_on_triangle_order(self):
        mesh = drilled_plate([(-8, 2, 0.8), (3, 0, 3)], size=(22, 9, 2), voxel=0.15)
        random = np.random.default_rng(2)
        order = random.permutation(len(mesh.vertices))
        faces = random.permutation(np.argsort(order)[mesh.faces])
        self.assert_diameters(trimesh.Trimesh(mesh.vertices[order], faces, process=False), [0.8, 3])


if __name__ == "__main__":
    unittest.main()
