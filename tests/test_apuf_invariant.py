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

    def _reference_energy(self, z, pos, cell, strain, shifts):
        """v0.6.4 formula with explicit unit vectors (plus the v0.6.6 density term
        when the model has it), kept as a regression oracle for the 1/|r| fold."""
        m=self.model
        if strain is not None:
            f=torch.eye(3,dtype=pos.dtype)+strain
            pos=pos@f.T; cell=cell@f.T
        n=z.numel()
        dr=pos[:,None,None,:]-(pos[None,:,None,:]+(shifts@cell)[None,None,:,:])
        dist=torch.linalg.vector_norm(dr,dim=-1)
        excluded=torch.eye(n,dtype=torch.bool)[:,:,None]&(shifts.abs().sum(-1)==0)[None,None,:]
        inside=(dist<m.cutoff)&(~excluded)
        env_c=0.5*(torch.cos(torch.pi*(dist/m.cutoff).clamp(0.0,1.0))+1.0)
        envelope=torch.where(inside,env_c*torch.exp(-dist/m.decay),torch.zeros_like(dist))
        env=envelope.sum(-1)@m.neighbor_basis(z)
        h=m.element(z)+m.alpha*torch.einsum("ndr,nr->nd",m.low_rank[z],torch.tanh(env))
        unit=dr/dist.clamp_min(1e-8).unsqueeze(-1)
        centers=(torch.arange(m.radial_channels,dtype=pos.dtype)+1.0)/(m.radial_channels+1.0)*m.cutoff
        widths=m.cutoff/(m.radial_channels+1.0)
        rb=torch.exp(-((dist.unsqueeze(-1)-centers)**2)/(2.0*widths**2))
        rb=rb*inside.unsqueeze(-1).to(pos.dtype)*env_c.unsqueeze(-1)
        radial_in=[h,env]
        if m.radial_scalars:  # K element-blind Gaussian shell densities
            radial_in.append(rb.sum(dim=(1,2)))
        if m.radial_species:  # K x R species-conditioned radial shell features
            radial_in.append(torch.einsum("njsk,jr->nkr",rb,m.neighbor_basis(z)).reshape(n,-1))
        e_rad=m.radial_readout(torch.cat(radial_in,dim=-1)).squeeze(-1)
        coeff_base=m.angular_coeff(z)[:,None,None,:]
        if m.angular_species_rank:
            center=m.angular_center_species(z).reshape(n,m.radial_channels,m.angular_species_rank)
            neighbor=m.angular_neighbor_species(z)
            pair=torch.einsum("nkr,jr->njk",center,neighbor)
            coeff=torch.sigmoid(coeff_base+pair[:,:,None,:])
        else:
            coeff=torch.sigmoid(coeff_base)
        w=rb*coeff
        mom=torch.einsum("njsk,njsd->nkd",w,unit)
        gram=torch.einsum("nkd,nld->nkl",mom,mom)
        angular=[gram]
        if m.angular_quadrupole:
            qw=rb/(dist.clamp_min(1e-8).square().unsqueeze(-1))*coeff
            tr=(rb*coeff).sum(dim=(1,2))
            qxx=(qw*dr[...,0,None]*dr[...,0,None]).sum(dim=(1,2))-tr/3
            qyy=(qw*dr[...,1,None]*dr[...,1,None]).sum(dim=(1,2))-tr/3
            qzz=(qw*dr[...,2,None]*dr[...,2,None]).sum(dim=(1,2))-tr/3
            qxy=(qw*dr[...,0,None]*dr[...,1,None]).sum(dim=(1,2))
            qxz=(qw*dr[...,0,None]*dr[...,2,None]).sum(dim=(1,2))
            qyz=(qw*dr[...,1,None]*dr[...,2,None]).sum(dim=(1,2))
            q=torch.stack((torch.stack((qxx,qxy,qxz),-1),
                           torch.stack((qxy,qyy,qyz),-1),
                           torch.stack((qxz,qyz,qzz),-1)),-2)
            angular.append(torch.einsum("nkab,nlab->nkl",q,q))
        e_ang=m.angular_readout(torch.cat([a.reshape(n,-1) for a in angular],dim=-1)).squeeze(-1)
        return (e_rad+e_ang+m.atomic_energy[z]).sum()

    def test_folded_angular_weight_matches_unit_vector_reference(self):
        shifts=torch.tensor([[i,j,k] for i in range(-1,2)
                             for j in range(-1,2) for k in range(-1,2)],
                            dtype=torch.float64)
        pos=self.pos.clone().requires_grad_(True)
        eps=torch.zeros((3,3),dtype=torch.float64,requires_grad=True)
        strain=0.5*(eps+eps.T)
        e_new=self.model(self.z,pos,self.cell,strain=strain,image_shifts=shifts)
        # strain is shared with the reference graph below, so keep it alive.
        g_new=torch.autograd.grad(e_new,(pos,eps),retain_graph=True)
        e_ref=self._reference_energy(self.z,pos,self.cell,strain,shifts)
        g_ref=torch.autograd.grad(e_ref,(pos,eps))
        self.assertTrue(torch.allclose(e_new,e_ref,atol=1e-12,rtol=1e-12))
        for a,b in zip(g_new,g_ref):
            self.assertTrue(torch.allclose(a,b,atol=1e-11,rtol=1e-10))

    def test_cached_image_shift_path_matches_internal_path(self):
        shifts=torch.tensor([[i,j,k] for i in range(-1,2)
                             for j in range(-1,2) for k in range(-1,2)],
                            dtype=torch.float64)
        e1=self.model(self.z,self.pos,self.cell)
        e2=self.model(self.z,self.pos,self.cell,image_shifts=shifts)
        self.assertTrue(torch.allclose(e1,e2,atol=1e-10,rtol=1e-10))


if __name__=="__main__":
    unittest.main(verbosity=2)
