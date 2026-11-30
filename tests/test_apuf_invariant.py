import math
import unittest
import torch
from src.apuf_invariant import APUFInvariant, energy_force_stress


class APUFInvariantTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.model=APUFInvariant(max_z=118,hidden=24,rank=4,radial_channels=3,
                                 cutoff=3.8,image_range=1).double()
        self.z=torch.tensor([14,8,8,1],dtype=torch.long)
        self.pos=torch.tensor([[0.1,0.2,0.3],[1.6,0.3,0.4],
                               [0.4,1.7,0.5],[2.0,2.0,1.1]],dtype=torch.float64)
        self.cell=torch.eye(3,dtype=torch.float64)*8.0

    def test_energy_rotation_invariance(self):
        t=0.57; c=math.cos(t); s=math.sin(t)
        q=torch.tensor([[c,-s,0.],[s,c,0.],[0.,0.,1.]],dtype=torch.float64)
        e1=self.model(self.z,self.pos,self.cell)
        e2=self.model(self.z,self.pos@q.T,self.cell@q.T)
        self.assertTrue(torch.allclose(e1,e2,atol=1e-9,rtol=1e-9))

    def test_energy_translation_invariance(self):
        shift=torch.tensor([1.7,-0.8,2.2],dtype=torch.float64)
        e1=self.model(self.z,self.pos,self.cell)
        e2=self.model(self.z,self.pos+shift,self.cell)
        self.assertTrue(torch.allclose(e1,e2,atol=1e-9,rtol=1e-9))

    def test_energy_permutation_invariance(self):
        p=torch.tensor([2,0,3,1])
        e1=self.model(self.z,self.pos,self.cell)
        e2=self.model(self.z[p],self.pos[p],self.cell)
        self.assertTrue(torch.allclose(e1,e2,atol=1e-9,rtol=1e-9))

    def test_force_stress_finite_and_symmetric(self):
        e,f,s=energy_force_stress(self.model,self.z,self.pos,self.cell,create_graph=True)
        self.assertTrue(torch.isfinite(e))
        self.assertTrue(torch.isfinite(f).all())
        self.assertTrue(torch.isfinite(s).all())
        self.assertTrue(torch.allclose(s,s.T,atol=1e-9,rtol=1e-9))

    def test_force_finite_difference(self):
        e,f,s=energy_force_stress(self.model,self.z,self.pos,self.cell,create_graph=False)
        h=1e-5
        pp=self.pos.clone(); pm=self.pos.clone()
        pp[0,0]+=h; pm[0,0]-=h
        fd=-(self.model(self.z,pp,self.cell)-self.model(self.z,pm,self.cell))/(2*h)
        self.assertAlmostEqual(float(f[0,0].detach()),float(fd),places=5)

    def test_stress_finite_difference(self):
        e,f,s=energy_force_stress(self.model,self.z,self.pos,self.cell,create_graph=False)
        h=1e-5
        ep=torch.zeros((3,3),dtype=torch.float64); em=ep.clone()
        ep[0,0]=h; em[0,0]=-h
        fd=(self.model(self.z,self.pos,self.cell,strain=ep)-
            self.model(self.z,self.pos,self.cell,strain=em))/(2*h*torch.linalg.det(self.cell))
        self.assertAlmostEqual(float(s[0,0].detach()),float(fd),places=5)

    def test_force_only_path_skips_stress_derivative(self):
        energy, force, stress = energy_force_stress(
            self.model, self.z, self.pos, self.cell,
            create_graph=True, compute_stress=False
        )
        self.assertTrue(torch.isfinite(energy))
        self.assertTrue(torch.isfinite(force).all())
        self.assertIsNone(stress)

    def test_gradient_accumulation_batch_updates_parameters(self):
        optimizer=torch.optim.SGD(self.model.parameters(),lr=1e-3)
        before=[parameter.detach().clone() for parameter in self.model.parameters()]
        optimizer.zero_grad(set_to_none=True)
        batch_size=4
        for k in range(batch_size):
            shifted=self.pos.clone()
            shifted[1,0]+=0.01*k
            energy,force,_=energy_force_stress(
                self.model,self.z,shifted,self.cell,
                create_graph=True,compute_stress=False
            )
            loss=(energy/batch_size).square() + (force.square().mean()/batch_size)
            loss.backward()
        optimizer.step()
        after=list(self.model.parameters())
        self.assertTrue(any(not torch.equal(old,new.detach()) for old,new in zip(before,after)))

    def test_cached_image_shift_path_matches_internal_path(self):
        shifts=torch.tensor([[i,j,k] for i in range(-1,2)
                             for j in range(-1,2) for k in range(-1,2)],
                            dtype=torch.float64)
        e1=self.model(self.z,self.pos,self.cell)
        e2=self.model(self.z,self.pos,self.cell,image_shifts=shifts)
        self.assertTrue(torch.allclose(e1,e2,atol=1e-10,rtol=1e-10))


if __name__=="__main__":
    unittest.main(verbosity=2)
