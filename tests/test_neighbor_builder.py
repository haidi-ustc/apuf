import sys
import types
import unittest
from unittest.mock import patch
import numpy as np
from src.neighbors import build_neighbor_graph, CachedNeighborGraph


class FakeAtoms:
    pass


class NeighborBuilderTests(unittest.TestCase):
    def test_keeps_periodic_self_images_but_drops_zero_self_edge(self):
        i=np.array([0,0,0,1],dtype=np.int64)
        j=np.array([0,1,0,0],dtype=np.int64)
        shifts=np.array([[0,0,0],[0,0,0],[1,0,0],[0,0,0]],dtype=np.int64)
        module=types.ModuleType("ase.neighborlist")
        def fake_neighbor_list(quantities,atoms,cutoff,self_interaction):
            self.assertEqual(quantities,"ijS")
            self.assertTrue(self_interaction)
            self.assertAlmostEqual(cutoff,4.3)
            return i,j,shifts
        module.neighbor_list=fake_neighbor_list
        ase=types.ModuleType("ase")
        with patch.dict(sys.modules,{"ase":ase,"ase.neighborlist":module}):
            edge,edge_shifts=build_neighbor_graph(FakeAtoms(),3.8,0.5)
        self.assertEqual(edge.shape,(2,3))
        self.assertTrue(np.array_equal(edge.numpy(),np.array([[0,0,1],[1,0,0]])))
        self.assertTrue(np.array_equal(edge_shifts.numpy(),
                                       np.array([[0,0,0],[1,0,0],[0,0,0]])))


    def test_skin_cache_reuses_graph_until_half_skin_is_consumed(self):
        class MovingAtoms:
            def __init__(self):
                self.positions=np.array([[0.,0.,0.],[1.,0.,0.]])
                self.cell=types.SimpleNamespace(array=np.eye(3)*8.0)
                self.pbc=np.array([True,True,True])
            def __len__(self): return 2
        atoms=MovingAtoms()
        calls=[]
        def fake_builder(a,cutoff,skin):
            calls.append(1)
            return (torch.tensor([[0],[1]],dtype=torch.long),
                    torch.zeros((1,3),dtype=torch.long))
        import torch
        cache=CachedNeighborGraph(3.8,skin=0.5)
        with patch("src.neighbors.build_neighbor_graph",side_effect=fake_builder):
            cache.get(atoms)
            atoms.positions[0,0]+=0.1
            cache.get(atoms)  # below skin/2: reuse
            self.assertEqual(len(calls),1)
            atoms.positions[0,0]+=0.2
            cache.get(atoms)  # total displacement 0.3: rebuild
            self.assertEqual(len(calls),2)
            atoms.cell.array[0,0]+=0.01
            cache.get(atoms)  # cell change: rebuild
            self.assertEqual(len(calls),3)


if __name__=="__main__":
    unittest.main(verbosity=2)
