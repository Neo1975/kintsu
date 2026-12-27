"""Prove dei ritocchi dopo la riduzione delle facce."""

import unittest

import numpy as np
import trimesh

from meshclean.core import diagnose
from meshclean.core.deviation import Reference
from meshclean.core.polish import CENTER, crossed_faces, flips, fresh, judge, peaks, polish, splits, unfold


def tent(diagonal: str) -> trimesh.Trimesh:
    """Blocco con un tetto a due falde. La faccia di sopra ha 4 vertici: due diagonali, una sola segue il colmo."""
    points = np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0], [0, 0, 5], [10, 0, 8], [10, 10, 5], [0, 10, 8]], dtype=float)
    top = {"good": [[4, 5, 7], [5, 6, 7]], "bad": [[4, 5, 6], [4, 6, 7]]}[diagonal]
    sides = [[0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]]
    return trimesh.Trimesh(points, [[0, 2, 1], [0, 3, 2], *sides, *top], process=False)


def notched(folded: bool) -> trimesh.Trimesh:
    """Lastra con una tacca nel lato. Se folded, sopra è girata una diagonale: una faccia scavalca la tacca, l'altra è ribaltata."""
    outline = np.array([[0, 0], [20, 0], [20, 10], [12, 10], [10, 4], [8, 10], [0, 10]], dtype=float)
    points = np.vstack([np.column_stack([outline, np.full(7, z)]) for z in (0.0, 5.0)])
    bottom = np.array([[0, 1, 4], [0, 4, 5], [1, 2, 3], [1, 3, 4], [0, 5, 6]])
    top = np.array([[0, 1, 5], [1, 4, 5], *bottom[2:]]) if folded else bottom
    sides = [face for i in range(7) for j in [(i + 1) % 7] for face in ([i, j, 7 + j], [i, 7 + j, 7 + i])]
    return trimesh.Trimesh(points, np.concatenate([bottom[:, ::-1], sides, top + 7]), process=False)


class PolishTest(unittest.TestCase):
    def check(self, mesh):
        info = diagnose.topology(mesh)
        self.assertEqual((info["closed"], info["non_manifold_edges"], info["components"]), (True, 0, 1))
        self.assertEqual(len(crossed_faces(np.asarray(mesh.vertices), np.asarray(mesh.faces))), 0)

    def test_wrong_diagonal_is_flipped(self):
        reference = Reference(tent("good"))
        self.assertGreater(reference.compare(tent("bad"))["max_mm"], 1)
        fixed = polish(tent("bad"), reference, 0.01, 0.1)
        self.check(fixed)
        self.assertEqual(len(fixed.faces), 12)
        self.assertLess(reference.compare(fixed)["max_mm"], 1e-6)

    def test_folded_face_is_unfolded(self):
        # Vertici, punti medi degli spigoli e centri sono tutti al posto giusto: si vede solo da dentro la faccia.
        reference, mesh = Reference(notched(False)), notched(True)
        vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
        self.assertLess(judge(vertices[faces], reference, CENTER)[0].max(), 1e-6)
        self.assertEqual((~judge(vertices[faces], reference, CENTER)[1]).sum(), 1)
        self.assertGreater(reference.compare(mesh)["max_mm"], 0.5)
        for find in (flips, unfold):
            edits = find(vertices, faces, reference, 0.1)
            _, changed, _ = edits.apply(vertices, faces, np.ones(len(edits.rows), dtype=bool))
            fixed = trimesh.Trimesh(vertices, changed, process=False)
            self.check(fixed)
            self.assertLess(reference.compare(fixed)["max_mm"], 1e-6)

    def test_slivers_and_reversed_faces_are_not_sane(self):
        reference = Reference(trimesh.creation.box((10, 10, 10)))
        corners = np.array([[[0, 0, 5], [2, 0, 5], [0, 2, 5]], [[0, 0, 5], [0, 2, 5], [2, 0, 5]], [[0, 0, 5], [2, 0, 5], [1, 1e-4, 5]]], dtype=float)
        distance, sane = judge(corners, reference, CENTER)
        self.assertLess(distance.max(), 1e-6)
        self.assertEqual(sane.tolist(), [True, False, False])

    def test_good_mesh_is_left_alone(self):
        for mesh in (tent("good"), notched(False)):
            fixed = polish(mesh, Reference(mesh), 0.01, 0.1)
            np.testing.assert_array_equal(fixed.faces, mesh.faces)

    def test_missing_points_are_added(self):
        ball = trimesh.creation.icosphere(5, 10)
        coarse = trimesh.creation.icosphere(1, 10)
        reference = Reference(ball)
        vertices, faces = np.asarray(coarse.vertices), np.asarray(coarse.faces)
        for find, added in ((splits, 2), (peaks, 2)):
            edits = find(vertices, faces, reference, 0.2)
            points, changed, source = edits.apply(vertices, faces, np.ones(len(edits.rows), dtype=bool))
            self.assertEqual(len(changed), len(faces) + added * len(edits.rows))
            self.assertEqual((source >= 0).sum(), (edits.rows.shape[1] + 2) * len(edits.rows))
            np.testing.assert_allclose(np.linalg.norm(points[len(vertices):], axis=1), 10, atol=0.02)
            self.check(trimesh.Trimesh(points, changed, process=False))
        fixed = polish(coarse, reference, 0.02, 0.2)
        self.check(fixed)
        self.assertLess(reference.compare(fixed)["max_mm"], 0.7 * reference.compare(coarse)["max_mm"])

    def test_new_points_do_not_fall_on_a_vertex(self):
        vertices = np.array([[0, 0, 0], [1, 0, 0]], dtype=float)
        points = np.array([[0, 0, 1], [1, 0, 1e-12], [0, 0, 1], [0, 1, 0]], dtype=float)
        self.assertEqual(fresh(points, np.zeros((0, 3))).tolist(), [True, True, False, True])
        self.assertEqual(fresh(points[[0, 3]], vertices).tolist(), [True, True])
        self.assertEqual(fresh(np.array([[1.0, 0, 0], [0, 0, 1]]), vertices).tolist(), [False, True])

    def test_edits_can_be_undone_one_by_one(self):
        coarse = trimesh.creation.icosphere(1, 10)
        reference = Reference(trimesh.creation.icosphere(5, 10))
        vertices, faces = np.asarray(coarse.vertices), np.asarray(coarse.faces)
        edits = splits(vertices, faces, reference, 0.2)
        keep = np.zeros(len(edits.rows), dtype=bool)
        np.testing.assert_array_equal(edits.apply(vertices, faces, keep)[1], faces)
        keep[1::2] = True
        points, changed, source = edits.apply(vertices, faces, keep)
        self.assertEqual((len(points) - len(vertices), len(changed) - len(faces)), (keep.sum(), 2 * keep.sum()))
        self.assertEqual(set(source[source >= 0]), set(np.flatnonzero(keep)))
        self.check(trimesh.Trimesh(points, changed, process=False))

    def test_flat_faces_need_no_flip(self):
        cube = trimesh.creation.box((10, 10, 10)).subdivide()
        self.assertIsNone(flips(np.asarray(cube.vertices), np.asarray(cube.faces), Reference(cube), 0.01))


if __name__ == "__main__":
    unittest.main()
