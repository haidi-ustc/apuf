import math
import unittest
import torch
from src.apuf_invariant import APUFInvariant, energy_force_stress
from src.neighbors import dense_reference_graph


class SparseGeometryV070Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2026)
        self.model=APUFInvariant(max_z=118,hidden=24,rank=4,radial_channels=3,
                                 cutoff=3.8,image_range=1,
                                 radial_scalars=True,radial_species=True,
                                 angular_quadrupole=True).double()
        self.z=torch.tensor([3,3,8,1],dtype=torch.long)
        self.pos=torch.tensor([[0.1,0.2,0.3],[1.6,0.3,0.4],
                               [0.4,1.7,0.5],[2.0,2.0,1.1]],dtype=torch.float64)
        self.cell=torch.tensor([[6.0,0.0,0.0],[-0.3,5.9,0.0],[0.2,0.1,6.1]],dtype=torch.float64)
        self.shifts=torch.tensor([[i,j,k] for i in range(-1,2)
                                  for j in range(-1,2) for k in range(-1,2)],
                                 dtype=torch.float64)
        self.edge_index,self.edge_shifts=dense_reference_graph(
            self.pos,self.cell,self.model.cutoff,self.shifts,skin=0.5
        )

    def test_sparse_dense_energy_match(self):
        dense=self.model(self.z,self.pos,self.cell,image_shifts=self.shifts)
        sparse=self.model(self.z,self.pos,self.cell,edge_index=self.edge_index,
                          edge_shifts=self.edge_shifts)
        self.assertTrue(torch.allclose(dense,sparse,atol=1e-10,rtol=1e-10))

    def test_sparse_dense_force_and_stress_match(self):
        _,fd,sd=energy_force_stress(self.model,self.z,self.pos,self.cell,create_graph=False,
                                    pbc=(True,True,True),image_shifts=self.shifts)
        _,fs,ss=energy_force_stress(self.model,self.z,self.pos,self.cell,create_graph=False,
                                    pbc=(True,True,True),edge_index=self.edge_index,
                                    edge_shifts=self.edge_shifts)
        self.assertTrue(torch.allclose(fd,fs,atol=2e-9,rtol=2e-9))
        self.assertTrue(torch.allclose(sd,ss,atol=2e-9,rtol=2e-9))

    def test_sparse_rotation_invariance(self):
        t=0.43; c=math.cos(t); s=math.sin(t)
        q=torch.tensor([[c,-s,0.],[s,c,0.],[0.,0.,1.]],dtype=torch.float64)
        e1=self.model(self.z,self.pos,self.cell,edge_index=self.edge_index,
                      edge_shifts=self.edge_shifts)
        e2=self.model(self.z,self.pos@q.T,self.cell@q.T,edge_index=self.edge_index,
                      edge_shifts=self.edge_shifts)
        self.assertTrue(torch.allclose(e1,e2,atol=1e-9,rtol=1e-9))

    def test_sparse_permutation_invariance(self):
        perm=torch.tensor([2,0,3,1])
        inverse=torch.empty_like(perm); inverse[perm]=torch.arange(len(perm))
        edges=self.edge_index.clone()
        edges[0]=inverse[edges[0]]
        edges[1]=inverse[edges[1]]
        e1=self.model(self.z,self.pos,self.cell,edge_index=self.edge_index,
                      edge_shifts=self.edge_shifts)
        e2=self.model(self.z[perm],self.pos[perm],self.cell,edge_index=edges,
                      edge_shifts=self.edge_shifts)
        self.assertTrue(torch.allclose(e1,e2,atol=1e-9,rtol=1e-9))

    def test_quadrupole_readout_is_active(self):
        self.assertEqual(self.model.angular_readout[0].in_features,2*3*3)
        e=self.model(self.z,self.pos,self.cell,edge_index=self.edge_index,
                     edge_shifts=self.edge_shifts)
        grad=torch.autograd.grad(e,self.model.angular_readout[0].weight)[0]
        self.assertGreater(float(grad[:,9:].abs().sum()),0.0)

    def test_radial_species_readout_is_active(self):
        expected=24+4+3+3*4
        self.assertEqual(self.model.radial_readout[0].in_features,expected)
        e=self.model(self.z,self.pos,self.cell,edge_index=self.edge_index,
                     edge_shifts=self.edge_shifts)
        grad=torch.autograd.grad(e,self.model.radial_readout[0].weight)[0]
        self.assertGreater(float(grad[:,-12:].abs().sum()),0.0)


    def test_angular_species_low_rank_is_active(self):
        self.assertEqual(self.model.angular_species_rank,4)
        e=self.model(self.z,self.pos,self.cell,edge_index=self.edge_index,
                     edge_shifts=self.edge_shifts)
        grads=torch.autograd.grad(e,(self.model.angular_center_species.weight,
                                     self.model.angular_neighbor_species.weight))
        self.assertGreater(float(grads[0].abs().sum()),0.0)
        self.assertGreater(float(grads[1].abs().sum()),0.0)


    def test_reflection_invariance(self):
        reflection=torch.diag(torch.tensor([-1.0,1.0,1.0],dtype=torch.float64))
        e1=self.model(self.z,self.pos,self.cell,edge_index=self.edge_index,
                      edge_shifts=self.edge_shifts)
        e2=self.model(self.z,self.pos@reflection.T,self.cell@reflection.T,
                      edge_index=self.edge_index,edge_shifts=self.edge_shifts)
        self.assertTrue(torch.allclose(e1,e2,atol=1e-9,rtol=1e-9))


if __name__=="__main__":
    unittest.main(verbosity=2)
