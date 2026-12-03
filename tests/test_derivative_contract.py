"""PLAN §5.4. Float64 central differences of the production scalar energy on CPU.

Each periodic sweep freezes the rc + skin graph and checks its physical cutoff
mask at every probe, so forming a derivative never differentiates a graph rebuild.
The wrapper constructs symmetric stress by symmetrizing the strain and its gradient.
We check that construction exactly and check its six independent values against energy slopes.
Torque uses an isolated cluster because a periodic cell can transmit boundary torque.
"""
from decimal import Decimal
import math

import numpy as np
import torch

from benchmarks.compare_three_models import normalize_row
from contract_helpers import (ContractCase, RC, assert_efs, evaluate, reference,
                              rows, single_thread, structure, contract_model)
from src.apuf_invariant import energy_force_stress
from src.neighbors import build_neighbor_graph
from test_stress_convention import _VolumeSpring
from train_apuf import GPA_PER_EV_A3, evaluate as trainer_evaluate


STEPS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7)
SKIN = 0.25
EPS = np.finfo(np.float64).eps


def fixture(count):
    """Select by distances alone. Seeds reproduce the accepted skew cells directly."""
    for attempt in range(1000):
        seed = 16000 + 1000 * (count - 2) + attempt
        atoms = structure(seed, count=count)
        graph = build_neighbor_graph(atoms, RC, SKIN, builder="numpy")
        i, j = graph[0].numpy()
        vectors = atoms.positions[j] - atoms.positions[i] + graph[1].numpy() @ atoms.cell.array
        radii = np.linalg.norm(vectors, axis=1)
        if np.min(np.abs(radii - RC)) > 0.04 and np.min(radii) > 0.25:
            return seed, atoms, graph
    raise AssertionError(f"No cutoff-clear {count}-atom fixture in the seeded sequence")


class FrozenGeometry:
    """Hold the directed list, edge shifts and image shell fixed across all probes.

    The unperturbed graph contains all distances through rc + skin. A Cartesian
    probe moves one atom by at most 0.01 Å. Every homogeneous probe has minimum
    stretch >= 0.99. Thus even a distance just outside the graph stays above
    0.99 (rc + skin) - 0.01 Å > rc. Inside the graph we check the physical
    cutoff mask at each probe. Unique graph shifts plus zero suffice for dense
    evaluation for the same reason.
    """
    def __init__(self, atoms, graph):
        self.z = torch.as_tensor(atoms.numbers)
        self.pos = torch.as_tensor(atoms.positions)
        self.cell = torch.as_tensor(atoms.cell.array)
        self.volume = atoms.get_volume()
        self.graph = graph
        self.i, self.j = graph[0]
        self.shifts = graph[1].double()
        self.images = torch.cat((self.shifts, self.pos.new_zeros((1, 3)))).unique(dim=0)
        self.kwargs = dict(pbc=atoms.pbc, image_shifts=self.images,
                           edge_index=graph[0], edge_shifts=graph[1])
        self.inside = self.cutoff_mask(self.pos, self.cell)

    def cutoff_mask(self, pos, cell):
        vector = pos[self.i] - (pos[self.j] + self.shifts @ cell)
        return torch.linalg.vector_norm(vector, dim=1) < RC

    def efs(self, model):
        values = energy_force_stress(model, self.z, self.pos, self.cell,
                                     create_graph=False, **self.kwargs)
        return tuple(v.detach() for v in values)

    def dense_efs(self, model):
        return energy_force_stress(model, self.z, self.pos, self.cell, create_graph=False,
                                   pbc=self.kwargs["pbc"], image_shifts=self.images)

    def energy(self, model, pos, cell):
        if not torch.equal(self.inside, self.cutoff_mask(pos, cell)):
            raise AssertionError("A pair crossed the physical cutoff during the sweep")
        with torch.no_grad():
            return model(self.z, pos, cell, **self.kwargs).item()


def probes(g, force, stress):
    """Yield the AD target, signed denominator scale, and physical FD geometry."""
    for atom in range(len(g.z)):
        for axis in range(3):
            delta = torch.zeros_like(g.pos)
            delta[atom, axis] = 1
            yield (f"F{atom}{'xyz'[axis]}", force[atom, axis].item(), -1.,
                   lambda t, d=delta: (g.pos + t*d, g.cell))

    eye = torch.eye(3, dtype=g.pos.dtype)

    def deform(matrix):
        return g.pos @ matrix.T, g.cell @ matrix.T

    # Engineering shear parameter: eps_ab = eps_ba = t/2 for a != b.
    for a, b in ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)):
        direction = torch.zeros_like(eye)
        direction[a, b] = direction[b, a] = 1. if a == b else 0.5
        yield ("sigma_" + "xyz"[a] + "xyz"[b], stress[a, b].item(), g.volume,
               lambda t, d=direction: deform(eye + t*d))

    def pure_shear(t):
        # Principal stretches exp(+t), exp(-t), 1 preserve volume exactly.
        matrix = eye.clone()
        matrix[0, 0] = matrix[1, 1] = math.cosh(t)
        matrix[0, 1] = matrix[1, 0] = math.sinh(t)
        return deform(matrix)

    trace = stress.trace().item()
    yield "hydrostatic", trace, g.volume, lambda t: deform((1+t)*eye)
    yield "pure_shear_xy", 2*stress[0, 1].item(), g.volume, pure_shear
    # t is a volume increment in Å³, independent of the hydrostatic strain test.
    yield "dE_dV", trace/3., 1., lambda t: deform((1+t/g.volume)**(1/3)*eye)


class DerivativeContract(ContractCase):
    @classmethod
    def setUpClass(cls):
        single_thread(cls)
        cls.cases = []
        for count in range(2, 6):
            seed, atoms, graph = fixture(count)
            cls.cases.append((seed, atoms, contract_model(seed), FrozenGeometry(atoms, graph)))

    def check_curve(self, seed, name, target, scale, points, model, g):
        """For D(h)=D(0)+c h², adjacent decade steps predict the leading error.

        The finer error is |D(10h)-D(h)|/99, and the coarsest gets 100/99
        times its difference from its finer neighbor. A 4x allowance covers
        higher orders. Energy evaluation/cancellation has a separate 32-eps
        floor on a scale of at least one eV. Both estimates use only energies.
        """
        fd, floors = [], []
        for h in STEPS:
            plus = g.energy(model, *points(h))
            minus = g.energy(model, *points(-h))
            fd.append((plus-minus)/(2*h*scale))
            floors.append(32*EPS*max(1., abs(plus), abs(minus))/(h*abs(scale)))
        truncation = [100*abs(fd[0]-fd[1])/99]
        truncation.extend(abs(coarse-fine)/99 for coarse, fine in zip(fd, fd[1:]))
        bounds = [4*trunc + floor for trunc, floor in zip(truncation, floors)]
        best = min(range(len(STEPS)), key=bounds.__getitem__)
        crossing = "unbracketed"
        for i in range(1, len(STEPS)):
            if 4*truncation[i-1] > floors[i-1] and 4*truncation[i] <= floors[i]:
                crossing = f"[{STEPS[i]:g},{STEPS[i-1]:g}]"
                break
        errors = [abs(d-target) for d in fd]
        minimum = min(errors)
        i = errors.index(minimum)
        if errors.count(minimum) > 1:
            observed = "tied"
        elif i == 0 or i == len(STEPS)-1:
            observed = "endpoint"
        else:
            observed = "interior"
        print(f"s16 seed={seed} {name} AD={target:.12g} selected_h={STEPS[best]:g}"
              f" estimated_crossover={crossing} observed_min_h={STEPS[i]:g}"
              f" observed_min_error={minimum:.3e} observed_minimum={observed}"
              "  h / FD / abs_error / truncation / floor / tolerance "
              + "  ".join(f"{h:g}/{d:.12g}/{abs(d-target):.3e}/{tr:.3e}/{fl:.3e}/{tol:.3e}"
                          for h, d, tr, fl, tol in zip(STEPS, fd, truncation, floors, bounds)))
        for h, value, tolerance in zip(STEPS, fd, bounds):
            self.assertLessEqual(abs(value - target), tolerance, f"{name} h={h:g}")

    def test_derivative_sweeps(self):
        for seed, atoms, model, g in self.cases:
            with self.case(seed, atoms):
                self.assertEqual(rows(g.graph), rows(reference(atoms, RC+SKIN)))
                self.assertTrue(bool((g.shifts[g.inside] != 0).any()))
                self.assertGreater(0.99*(RC+SKIN) - max(STEPS), RC)
                self.assertGreater((1-max(STEPS)/g.volume)**(1/3), 0.99)
                efs = g.efs(model)
                # Independent dense tensor contractions use the frozen image shifts.
                assert_efs(efs, g.dense_efs(model))
                self.assertTrue(torch.equal(efs[2], efs[2].T))
                for name, target, scale, points in probes(g, efs[1], efs[2]):
                    with self.case(seed, atoms, direction=name):
                        self.check_curve(seed, name, target, scale, points, model, g)

    def test_periodic_force_balance_and_rotation(self):
        for seed, atoms, model, g in self.cases:
            with self.case(seed, atoms):
                energy, force, stress = g.efs(model)
                residual = torch.linalg.vector_norm(force.sum(dim=0)).item()
                operations = len(g.shifts) + len(atoms)
                gamma = operations*EPS/(1.-operations*EPS)
                floor = gamma*torch.linalg.vector_norm(force, dim=1).sum().item()
                print(f"s16 seed={seed} net_force={residual:.3e} roundoff_floor={floor:.3e} eV/Å")
                self.assertGreater(floor, 0.)
                self.assertLessEqual(residual, floor)
                q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
                q[:, 0] *= np.sign(np.linalg.det(q))
                self.assertAlmostEqual(np.linalg.det(q), 1., places=13)
                rotated = atoms.copy()
                rotated.set_cell(atoms.cell.array @ q.T)
                rotated.positions[:] = atoms.positions @ q.T
                matrix = torch.from_numpy(q)
                assert_efs(evaluate(model, rotated, g.graph),
                           (energy, force @ matrix.T, matrix @ stress @ matrix.T))

    def test_isolated_torque(self):
        """A periodic image transmits torque through the cell. An isolated cluster
        has no boundary torque, so its Cartesian forces have zero net moment
        about its centroid, including for noncentral many-body interactions.
        """
        for seed, atoms, model, _ in self.cases:
            cluster = atoms.copy()
            cluster.pbc = False
            centered = cluster.positions - cluster.positions.mean(axis=0)
            diameter = np.linalg.norm(centered[:, None] - centered[None, :], axis=2).max()
            cluster.positions[:] = centered*(2./diameter)
            with self.case(seed, cluster):
                g = FrozenGeometry(cluster, build_neighbor_graph(cluster, RC, SKIN))
                _, force, _ = energy_force_stress(model, g.z, g.pos, g.cell, create_graph=False,
                                                 **g.kwargs)
                r = g.pos - g.pos.mean(dim=0)
                torque = torch.linalg.vector_norm(torch.cross(r, force, dim=1).sum(dim=0)).item()
                scale = (torch.linalg.vector_norm(r, dim=1) * torch.linalg.vector_norm(force, dim=1)).sum()
                floor = 128*EPS*scale.item()
                print(f"s16 seed={seed} torque={torque:.3e} floor={floor:.3e} eV")
                self.assertGreater(floor, 0.)
                self.assertLessEqual(torque, floor)

    def test_tensile_positive_volume_slope(self):
        """Tensile stress is +dE/dV. A positive stiffness has negative stress
        under compression. The concave calibration reverses both slopes.
        """
        seed, atoms, _, g = self.cases[0]
        eye = torch.eye(3, dtype=g.pos.dtype)
        for k in (0.5, -0.5):
            spring = _VolumeSpring(g.volume, k)
            for fraction in (-0.01, 0.01):
                stretch = (1+fraction)**(1/3)
                with self.case(seed, atoms, stiffness=k, volume_fraction=fraction):
                    _, _, s = energy_force_stress(spring, g.z, g.pos*stretch, g.cell*stretch,
                                                  create_graph=False, pbc=atoms.pbc)
                    torch.testing.assert_close(s, (k*fraction)*eye, rtol=0., atol=64*EPS)
                    self.assertTrue(torch.equal(s, s.T))
                    hydrostatic = s.trace().item()/3
                    self.assertGreater(hydrostatic*(k*fraction), 0.)
                    pressure = -hydrostatic
                    if k > 0:
                        self.assertGreater(pressure*(-fraction), 0.)

    def test_gpa_conversion_in_metrics_and_report(self):
        # 2019 SI definition and the CODATA 2014 published central value in J/eV.
        cubic_angstrom = Decimal("1e-10")**3
        pascals_per_gpa = Decimal("1e9")
        si = Decimal("1.602176634e-19") / cubic_angstrom / pascals_per_gpa
        historical = Decimal("1.6021766208e-19") / cubic_angstrom / pascals_per_gpa
        self.assertEqual(GPA_PER_EV_A3, float(historical))
        # Only the historical constant is rounded to binary64 in this comparison.
        half_ulp = Decimal.from_float(math.ulp(float(historical))) / 2
        budget = abs(si - historical) + half_ulp  # relative bound 8.23879207e-9
        self.assertLessEqual(abs(Decimal.from_float(GPA_PER_EV_A3) - si), budget)
        seed, atoms, model, g = self.cases[0]
        with self.case(seed, atoms):
            e, f, s = g.efs(model)
            offset = 1./128
            item = dict(z=g.z, pos=g.pos, cell=g.cell, energy=e, force=f, stress=s-offset,
                        natoms=len(atoms), **g.kwargs)
            metrics = trainer_evaluate(model, [item], torch.device("cpu"))
            self.assertAlmostEqual(metrics["stress_mae_eV_A3"], offset, places=14)
            native = metrics["stress_mae_eV_A3"]
            self.assertEqual(metrics["stress_mae_GPa"], native*GPA_PER_EV_A3)
            row = normalize_row("APUF", 0, 0., {"stress_mae_eV_A3": native}, {})
            self.assertEqual(row["stress_mae_GPa"], native*GPA_PER_EV_A3)
