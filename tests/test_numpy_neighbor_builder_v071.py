"""v0.7.1 numpy neighbour builder: per-frame multiset parity with real ASE.

Every comparison is a sorted multiset of directed (i, j, Sx, Sy, Sz) rows for
one frame, against ase.neighborlist.neighbor_list called directly (not
mocked, not through src.neighbors). Each test names the builder mutation it
catches.
"""
import time
import unittest
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read
from ase.neighborlist import neighbor_list

from src.neighbors import (
    build_neighbor_graph, build_neighbor_graph_with_info, edge_rows,
    numpy_builder_plan, numpy_neighbor_arrays,
)

LI_SAMPLE = Path(__file__).resolve().parents[1]/"examples"/"Li.xyz"


def ase_rows(atoms, radius):
    i, j, s = neighbor_list("ijS", atoms, radius, self_interaction=True)
    keep = ~((i == j) & np.all(s == 0, axis=1))
    return edge_rows(np.stack((i[keep], j[keep])), s[keep])


def numpy_rows(atoms, radius):
    result = numpy_neighbor_arrays(atoms.positions, atoms.cell.array, atoms.pbc, radius)
    assert result is not None, "numpy builder declined a geometry the test expects it to handle"
    i, j, s = result
    return edge_rows(np.stack((i, j)), s)


class NumpyBuilderParityTests(unittest.TestCase):
    def assertSameMultiset(self, atoms, radius):
        expected = ase_rows(atoms, radius)
        got = numpy_rows(atoms, radius)
        self.assertEqual(got.shape, expected.shape)
        self.assertTrue(np.array_equal(got, expected))
        return got

    def test_reviewer_5p25_axis_needs_shift_minus_two(self):
        """Catches: image shell sized from the cutoff without the skin
        (floor(5.0/5.25)+1 = 1 never enumerates S = -2), and a wrapper that
        forwards only the cutoff to the numpy builder."""
        atoms = Atoms("Li2", positions=[[0, 0, 0], [5.20, 0, 0]],
                      cell=np.diag([5.25, 20.0, 20.0]), pbc=True)
        rows = self.assertSameMultiset(atoms, 5.5)
        self.assertIn([0, 1, -2, 0, 0], rows.tolist())  # |5.20 - 2*5.25| = 5.30 A
        ei, es, used = build_neighbor_graph_with_info(atoms, 5.0, 0.5, "numpy")
        self.assertEqual(used, "numpy")
        self.assertTrue(np.array_equal(edge_rows(ei.numpy(), es.numpy()), ase_rows(atoms, 5.5)))

    def test_atom_displaced_by_several_lattice_vectors(self):
        """Catches: shifts returned in the wrapped convention (offset not
        restored) or with the offset sign flipped. Unwrapped input must give
        ASE's rows, and the rows must map to the undisplaced graph by
        S' = S + D for edges leaving the moved atom and S - D for edges into it."""
        frames = read(str(LI_SAMPLE), index="0:1")
        atoms = frames[0]
        base = self.assertSameMultiset(atoms, 5.5)
        moved = atoms.copy()
        shift = np.array([3, -2, 5])
        moved.positions[5] += shift @ moved.cell.array
        got = self.assertSameMultiset(moved, 5.5)
        mapped = base.copy()
        out_edges = (mapped[:, 0] == 5) & (mapped[:, 1] != 5)
        in_edges = (mapped[:, 1] == 5) & (mapped[:, 0] != 5)
        mapped[out_edges, 2:] += shift
        mapped[in_edges, 2:] -= shift
        self.assertTrue(np.array_equal(edge_rows(mapped[:, :2].T, mapped[:, 2:]), got))

    def test_skewed_triclinic_cell(self):
        """Catches: shell sized from lattice-vector lengths |a_k| instead of
        plane spacings h_k = V/|a_l x a_m| (here |a_k| >> h_k)."""
        cell = np.array([[6.0, 0.0, 0.0], [5.4, 2.2, 0.0], [5.0, 1.6, 2.3]])
        rng = np.random.default_rng(1)
        atoms = Atoms(numbers=[3]*10, scaled_positions=rng.random((10, 3)), cell=cell, pbc=True)
        self.assertSameMultiset(atoms, 5.5)
        self.assertSameMultiset(atoms, 5.0)

    def test_mixed_pbc_with_atoms_outside_nonperiodic_extent(self):
        """Catches: wrapping or shifting along a non-periodic axis (every
        edge must have S_y == 0) and a shell enumerated on that axis."""
        rng = np.random.default_rng(2)
        positions = rng.uniform([0, -3, 0], [7, 10, 7], size=(14, 3))
        atoms = Atoms(numbers=[3]*14, positions=positions, cell=np.diag([7.0, 7.0, 7.0]),
                      pbc=[True, False, True])
        rows = self.assertSameMultiset(atoms, 5.5)
        self.assertTrue(np.all(rows[:, 3] == 0))

    def test_pairs_just_inside_at_and_just_outside_the_radius(self):
        """Catches: '<=' instead of ASE's strict '<' (the exact-radius pair
        would be kept), and a coarse prefilter without margin dropping r-1e-6."""
        positions = [[10.0, 2.0, 10.0], [15.499999, 2.0, 10.0],   # r - 1e-6
                     [10.0, 10.0, 10.0], [15.5, 10.0, 10.0],      # exactly r = 5.5
                     [10.0, 18.0, 10.0], [15.500001, 18.0, 10.0]]  # r + 1e-6
        atoms = Atoms("Li6", positions=positions, cell=np.diag([30.0, 30.0, 30.0]), pbc=True)
        rows = self.assertSameMultiset(atoms, 5.5).tolist()
        self.assertIn([0, 1, 0, 0, 0], rows)
        self.assertNotIn([2, 3, 0, 0, 0], rows)
        self.assertNotIn([4, 5, 0, 0, 0], rows)

    def test_small_cell_multiplicity(self):
        """Catches: deduplicating (i, j) pairs or under-sized shells when
        many periodic images of the same pair lie inside the radius."""
        atoms = Atoms("Li2", positions=[[0.1, 0.2, 0.3], [1.4, 1.1, 1.2]],
                      cell=[[2.6, 0, 0], [0.4, 2.5, 0], [0.2, 0.3, 2.7]], pbc=True)
        rows = self.assertSameMultiset(atoms, 5.5)
        pair_counts = {}
        for i, j in rows[:, :2].tolist():
            pair_counts[(i, j)] = pair_counts.get((i, j), 0) + 1
        self.assertGreater(max(pair_counts.values()), 20)

    def test_example_frames_and_rattled_copies(self):
        """Catches: any frame-level disagreement on the repository's Li data,
        at the training radius and at the old skin radius."""
        frames = read(str(LI_SAMPLE), index="0:63")
        rng = np.random.default_rng(3)
        for index, atoms in enumerate(frames):
            for radius in (5.001, 5.5):
                with self.subTest(frame=index, radius=radius):
                    self.assertSameMultiset(atoms, radius)
            if index % 9 == 0:
                rattled = atoms.copy()
                rattled.positions += rng.normal(scale=0.3, size=rattled.positions.shape)
                rattled.positions[::4] += 2.0*rattled.cell.array[0]  # unwrapped atoms
                with self.subTest(frame=index, rattled=True):
                    self.assertSameMultiset(rattled, 5.5)


class NumpyBuilderFallbackTests(unittest.TestCase):
    def test_non_periodic_and_missing_cell_vector_route_to_ase(self):
        """Catches: inverting an absent cell (no cell vector on a
        non-periodic axis) instead of declining before any allocation."""
        molecule = Atoms("Li3", positions=[[0, 0, 0], [2.5, 0, 0], [0, 2.6, 0]], pbc=False)
        shell, reason = numpy_builder_plan(molecule.positions, molecule.cell.array, molecule.pbc, 5.5)
        self.assertIsNone(shell)
        self.assertEqual(reason, "non_periodic")
        slab = Atoms("Li2", positions=[[0, 0, 0], [1.5, 1.5, 4.0]],
                     cell=[[3.0, 0, 0], [0, 3.0, 0], [0, 0, 0]], pbc=[True, True, False])
        self.assertEqual(numpy_builder_plan(slab.positions, slab.cell.array, slab.pbc, 5.5)[1],
                         "missing_cell_vector")
        for atoms in (molecule, slab):
            ei, es, used = build_neighbor_graph_with_info(atoms, 5.0, 0.5, "numpy")
            self.assertEqual(used, "ase")
            self.assertTrue(np.array_equal(edge_rows(ei.numpy(), es.numpy()), ase_rows(atoms, 5.5)))

    def test_candidate_cap_declines_before_allocating(self):
        """Catches: building the N^2 x images candidate array before checking
        the cap (6e7 candidates here would need ~1.4 GB per float array)."""
        rng = np.random.default_rng(4)
        positions = rng.uniform(0, 30, size=(1500, 3))
        t = time.perf_counter()
        result = numpy_neighbor_arrays(positions, np.eye(3)*30.0, [True]*3, 5.5)
        self.assertIsNone(result)
        self.assertLess(time.perf_counter()-t, 1.0)
        self.assertEqual(numpy_builder_plan(positions, np.eye(3)*30.0, [True]*3, 5.5)[1],
                         "candidate_cap")

    def test_candidate_count_uses_periodic_axes_only(self):
        """Catches: counting images on non-periodic axes. 300 atoms with one
        periodic 4 A axis is 300^2 x 5 = 4.5e5 candidates (handled); counting
        5 images on every axis would be 1.1e7 and wrongly fall back to ASE."""
        rng = np.random.default_rng(5)
        positions = rng.uniform([0, 0, 0], [4, 30, 30], size=(300, 3))
        atoms = Atoms(numbers=[3]*300, positions=positions, cell=np.diag([4.0, 30.0, 30.0]),
                      pbc=[True, False, False])
        ei, es, used = build_neighbor_graph_with_info(atoms, 5.0, 0.5, "numpy")
        self.assertEqual(used, "numpy")
        self.assertTrue(np.array_equal(edge_rows(ei.numpy(), es.numpy()), ase_rows(atoms, 5.5)))

    def test_default_builder_is_unchanged(self):
        """build_neighbor_graph keeps ASE as its default builder."""
        atoms = read(str(LI_SAMPLE), index="0:1")[0]
        ei, es = build_neighbor_graph(atoms, 5.0, 0.5)
        self.assertTrue(np.array_equal(edge_rows(ei.numpy(), es.numpy()), ase_rows(atoms, 5.5)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
