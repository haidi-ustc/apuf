"""PLAN §5.1. Row-vector periodic geometry, strict physical and list radii."""
import unittest

import numpy as np
import torch

from contract_helpers import (RC, assert_efs, evaluate, geometry, reference, rows,
                              single_thread, small_model, structure)
from src.neighbors import (CachedNeighborGraph, build_neighbor_graph,
                           build_neighbor_graph_with_info, edge_rows,
                           float32_distance_error_bound, precision_safe_skin)


class GeometryContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        single_thread(cls)
        cls.model = small_model(1501)

    def builders(self, atoms, cutoff, skin=0.0):
        yield build_neighbor_graph(atoms, cutoff, skin)
        ei, es, used = build_neighbor_graph_with_info(atoms, cutoff, skin, "numpy")
        self.assertEqual(used, "numpy")
        yield ei, es

    def test_graph_completeness(self):
        """B = float32_distance_error_bound(pos, H, pbc, rc); d32 < rc-B is interior."""
        for seed in range(15010, 15013):
            for kind in ("orthogonal", "skew", "partial"):
                atoms = structure(seed, kind)
                with self.subTest(**geometry(seed, atoms), kind=kind):
                    args = atoms.positions, atoms.cell.array, atoms.pbc
                    bound = float32_distance_error_bound(*args, RC)
                    skin, _ = precision_safe_skin(*args, RC, 0.001)
                    physical = rows(reference(atoms, RC))
                    interior32 = rows(reference(atoms, RC - bound, torch.float32))
                    physical32 = rows(reference(atoms, RC, torch.float32))
                    for graph in self.builders(atoms, RC):
                        self.assertSetEqual(rows(graph), physical)
                        self.assertTrue(interior32 <= rows(graph))
                    buffered = rows(reference(atoms, RC + skin))
                    for graph in self.builders(atoms, RC, skin):
                        self.assertSetEqual(rows(graph), buffered)
                        self.assertTrue(physical32 <= rows(graph))

    def test_cutoff_boundary(self):
        """Power-of-two cell and dyadic origin make the exact tie representable."""
        seed = 15020
        atoms = structure(seed, count=2)
        atoms.set_cell(np.eye(3) * 16)
        origin = np.random.default_rng(seed).integers(1, 4, size=3) / 2
        for offset in (-1e-6, 0.0, 1e-6):
            atoms.positions[:] = [origin, origin + [RC + offset, 0, 0]]
            with self.subTest(**geometry(seed, atoms), offset=offset):
                expected = {(0, 1, 0, 0, 0), (1, 0, 0, 0, 0)} if offset < 0 else set()
                self.assertSetEqual(rows(reference(atoms, RC)), expected)
                d32 = torch.linalg.vector_norm(torch.tensor(atoms.positions[1]).float()
                                               - torch.tensor(atoms.positions[0]).float())
                bound = float32_distance_error_bound(atoms.positions, atoms.cell.array,
                                                     atoms.pbc, RC + abs(offset))
                self.assertLessEqual(abs(float(d32) - (RC + offset)), bound)
                for graph in self.builders(atoms, RC):
                    self.assertSetEqual(rows(graph), expected)
                # The tie and exterior probe lie strictly inside the buffered list.
                skin, _ = precision_safe_skin(atoms.positions, atoms.cell.array, atoms.pbc,
                                              RC, 0.001)
                for graph in self.builders(atoms, RC, skin):
                    self.assertSetEqual(rows(graph), {(0, 1, 0, 0, 0), (1, 0, 0, 0, 0)})

    def test_periodic_self_images(self):
        seed = 15030
        atoms = structure(seed, "orthogonal", count=1)
        with self.subTest(**geometry(seed, atoms)):
            expected = {(0, 0, -1, 0, 0), (0, 0, 1, 0, 0)}
            for graph in self.builders(atoms, RC):
                self.assertSetEqual(rows(graph), expected)
                self.assertTrue(torch.isfinite(evaluate(self.model, atoms, graph)[0]))

    def test_wrap(self):
        seed = 15040
        atoms = structure(seed)
        for step in (-1, 1):
            offsets = np.zeros((len(atoms), 3), dtype=int)
            offsets[0, 0] = step
            moved = atoms.copy()
            moved.positions += offsets @ atoms.cell.array
            with self.subTest(**geometry(seed, moved), step=step):
                graph = build_neighbor_graph(atoms, RC, skin=0)
                expected = {(i, j, *tuple(s + offsets[i] - offsets[j]))
                            for i, j, *s in rows(graph)}
                rebuilt = build_neighbor_graph(moved, RC, skin=0)
                self.assertSetEqual(rows(rebuilt), expected)
                assert_efs(evaluate(self.model, moved, rebuilt), evaluate(self.model, atoms, graph))

    def test_strain_fixed_edges(self):
        seed = 15050
        atoms = structure(seed, "orthogonal", count=2)
        atoms.set_cell(np.diag([2.75, 4.5, 5.0]), scale_atoms=True)
        deformation = np.array([[1.03, .02, 0], [.02, .98, .01], [0, .01, 1.01]])
        moved = atoms.copy()
        moved.set_cell(atoms.cell.array @ deformation, scale_atoms=True)
        with self.subTest(**geometry(seed, atoms), deformation=deformation.tolist()):
            def vectors(frame, edges):
                i, j = edges[:, :2].T
                return frame.positions[i] - (frame.positions[j] + edges[:, 2:] @ frame.cell.array)

            before = edge_rows(*build_neighbor_graph(atoms, RC, skin=0))
            after = edge_rows(*build_neighbor_graph(moved, RC, skin=0))
            np.testing.assert_array_equal(before, after)
            across_face = np.all(before == [0, 1, -1, 0, 0], axis=1)
            self.assertEqual(across_face.sum(), 1)
            # f_j - f_i = (.70, .07, .08); neighbour image is at f_j - (1,0,0).
            np.testing.assert_allclose(vectors(atoms, before[across_face])[0],
                                       np.array([.30, -.07, -.08]) @ atoms.cell.array,
                                       atol=1e-12, rtol=0)
            np.testing.assert_allclose(vectors(moved, after), vectors(atoms, before) @ deformation,
                                       atol=1e-12, rtol=0)

    def test_strain_changed_edges(self):
        seed = 15060
        atoms = structure(seed, "orthogonal", count=2)
        cache = CachedNeighborGraph(RC, skin=0)
        with self.subTest(**geometry(seed, atoms), stretch=1.2):
            before = rows(cache.get(atoms))
            atoms.set_cell(atoms.cell.array @ np.diag([1.2, 1, 1]), scale_atoms=True)
            after = rows(cache.get(atoms))
            self.assertIn((0, 0, 1, 0, 0), before)
            self.assertNotIn((0, 0, 1, 0, 0), after)
            self.assertSetEqual(after, rows(reference(atoms, RC)))
            self.assertEqual(cache.rebuild_count, 2)

    def test_duplicate_edges(self):
        seed = 15070
        atoms = structure(seed)
        atoms.positions[1] = atoms.positions[0]
        with self.subTest(**geometry(seed, atoms)):
            for graph in self.builders(atoms, RC):
                triples = rows(graph)
                self.assertEqual(len(triples), graph[0].shape[1])
                self.assertFalse(any(i == j and s == [0, 0, 0] for i, j, *s in triples))
                self.assertIn((0, 1, 0, 0, 0), triples)
                self.assertIn((0, 1, 1, 0, 0), triples)

    def test_cache_rebuild(self):
        seed, skin = 15080, 0.5
        atoms = structure(seed)
        cache = CachedNeighborGraph(RC, skin)
        with self.subTest(**geometry(seed, atoms), skin=skin):
            initial = evaluate(self.model, atoms, cache.get(atoms))[0]
            self.assertEqual(cache.rebuild_count, 1)
            atoms.positions[:, 0] += 0.24
            translated = evaluate(self.model, atoms, cache.get(atoms))[0]
            torch.testing.assert_close(translated, initial, atol=1e-10, rtol=1e-10)
            self.assertEqual(cache.rebuild_count, 1)
            atoms.positions[1, 0] -= 0.10
            e_cached = evaluate(self.model, atoms, cache.get(atoms))[0]
            e_fresh = evaluate(self.model, atoms)[0]
            torch.testing.assert_close(e_cached, e_fresh, atol=1e-10, rtol=1e-10)
            self.assertEqual(cache.rebuild_count, 1)
            atoms.positions[0, 0] += 0.02
            cache.get(atoms)
            self.assertEqual(cache.rebuild_count, 2)
            cell = atoms.cell.array.copy()
            cell[0, 0] += 0.1
            atoms.set_cell(cell)
            cache.get(atoms)
            self.assertEqual(cache.rebuild_count, 3)
            atoms.set_pbc([True, False, True])
            self.assertSetEqual(rows(cache.get(atoms)), rows(reference(atoms, RC + skin)))
            self.assertEqual(cache.rebuild_count, 4)
            before = rows(cache.get(atoms))
            atoms.positions[0] += atoms.cell.array[0]
            expected = rows(reference(atoms, RC + skin))
            self.assertNotEqual(before, expected)
            self.assertSetEqual(rows(cache.get(atoms)), expected)
            count = cache.rebuild_count
            reduced = atoms[:-1]
            self.assertSetEqual(rows(cache.get(reduced)), rows(reference(reduced, RC + skin)))
            self.assertEqual(cache.rebuild_count, count + 1)

    def test_random_dense_sparse(self):
        """40 independent cells; hidden=8, rank=2, radial_channels=2, all features enabled."""
        for index in range(40):
            seed = 15100 + index
            atoms = structure(seed, ("orthogonal", "skew", "partial")[index % 3],
                              count=2 + index % 5)
            with self.subTest(**geometry(seed, atoms)):
                assert_efs(evaluate(self.model, atoms), evaluate(self.model, atoms, dense=True))
