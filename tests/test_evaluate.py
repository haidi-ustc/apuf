"""Analytic checks for the held-out metric protocol."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from tools import evaluate as ev


class MetricTests(unittest.TestCase):
    def score(self, sizes, energies, forces=None, stresses=None):
        rows = []
        for i, n in enumerate(sizes):
            f = np.zeros((n, 3)) if forces is None else forces[i]
            s = np.zeros((3, 3)) if stresses is None else stresses[i]
            rows.append(ev.Errors(n, energies[i], f, s))
        return ev.metrics(rows)

    def test_perfect(self):
        for metric in self.score([2], [0.]).values():
            self.assertEqual(metric['value'], 0.)
            self.assertGreater(metric['count'], 0)

    def test_offset_and_outlier_weighting(self):
        scores = self.score([1, 3], [4., 4.])
        self.assertEqual(scores['energy_mae']['value'], 4.)
        self.assertAlmostEqual(scores['energy_per_atom_mae']['value'], 8 / 3)
        f = [np.zeros((1, 3)), np.array([[0, 3, 4], [0, 0, 0], [0, 0, 0]])]
        scores = self.score([1, 3], [0., 6.], f)
        expected = dict(energy_rmse=np.sqrt(18), energy_per_atom_rmse=np.sqrt(2),
                        force_component_mae=7/12, force_component_rmse=5/np.sqrt(12),
                        force_norm_mean=1.25, force_norm_median=0., force_norm_p90=3.5)
        for key, value in expected.items():
            self.assertAlmostEqual(scores[key]['value'], value, msg=key)
        self.assertEqual(scores['force_norm_p90']['count'], 4)

    def test_tensor_decomposition_and_conversion(self):
        s = np.array([[5., 3., 0.], [3., 1., 0.], [0., 0., 3.]])
        scores = self.score([2], [0.], stresses=[s])
        for key, value in dict(hydrostatic_mae=3., hydrostatic_rmse=3.,
                               deviatoric_six_mae=7/6, deviatoric_six_rmse=np.sqrt(17/6),
                               stress_six_mae=2., stress_nine_mae=15/9).items():
            self.assertAlmostEqual(scores[key]['value'], value, msg=key)
            self.assertAlmostEqual(scores[key + '_GPa']['value'], value * 160.21766208)

    def test_pure_shear(self):
        scores = self.score([1], [0.], stresses=[np.array([[0, 6, 0], [6, 0, 0], [0, 0, 0]])])
        self.assertEqual(scores['stress_six_mae']['value'], 1.)
        self.assertEqual(scores['stress_nine_mae']['value'], 4/3)


def frame(elements, energy, distance=1.):
    return (f'{len(elements)}\nProperties=species:S:1:pos:R:3:forces:R:3 energy={energy}\n'
            + ''.join(f'{el} {i*distance} 0 0 {i} 0 0\n' for i, el in enumerate(elements)))


class SplitTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name, data in dict(train=frame(['H'], 2) + frame(['H', 'H'], 8),
                               valid=frame(['H'], 4), test=frame(['H', 'H'], 4)).items():
            (self.root / (name + '.extxyz')).write_text(data)

    def evaluate(self, *args):
        path = self.root / 'out.json'
        ev.main(['--split-dir', str(self.root), '--json', str(path), *args])
        return json.loads(path.read_text())

    def test_four_frames(self):
        report = self.evaluate('--seed', '7', '--seed', '2', '--md', str(self.root / 'out.md'))
        for split, expected in [('valid', [1., .4]), ('test', [2., 3.2])]:
            group = report['splits'][split]['overall']
            for name, value in zip(['constant', 'composition_linear'], expected):
                self.assertAlmostEqual(group[name]['metrics']['energy_mae']['value'], value)
            ratio = group['composition_linear']['relative_to']['constant']['energy_mae']
            self.assertAlmostEqual(ratio['value'], expected[1] / expected[0])
            self.assertIsNone(group['radial']['metrics']['force_norm_mean']['value'])
            self.assertIn('energy only', group['radial']['metrics']['force_norm_mean']['reason'])
            self.assertIsNone(group['constant']['metrics']['stress_six_mae']['value'])
        self.assertIsNone(report['seed_summary']['std'])
        self.assertTrue(report['seed_summary']['reason'])
        self.assertIn('composition_linear', (self.root / 'out.md').read_text())

    def test_radial_learns_only_train_shell_residuals(self):
        pair = ['H', 'H']
        (self.root / 'train.extxyz').write_text(frame(pair, 0, 1.) + frame(pair, 4, 2.))
        (self.root / 'test.extxyz').write_text(frame(pair, 8, 2.))
        test = self.evaluate('--baseline', 'radial')['splits']['test']
        group = test['overall']['radial']
        distance = test['by_property']['distance_to_train']['bins'][0]
        self.assertEqual((distance['min'], distance['max']), (0., 0.))
        # The train elemental fit gives 2 eV per pair. The occupied second shell
        # adds 2/(1+ridge) eV to the test pair, independent of its label.
        self.assertAlmostEqual(group['metrics']['energy_mae']['value'], 6 - 2 / (1 + 1e-6))

    def test_missing_labels_and_zero_ratio(self):
        (self.root / 'test.extxyz').write_text('1\nProperties=species:S:1:pos:R:3 energy=3\nH 0 0 0\n')
        group = self.evaluate('--baseline', 'constant')['splits']['test']['overall']['constant']
        self.assertIsNone(group['relative_to']['constant']['energy_mae']['value'])
        self.assertIn('zero', group['relative_to']['constant']['energy_mae']['reason'])
        self.assertIsNone(group['metrics']['force_component_mae']['value'])
        self.assertEqual(group['metrics']['force_component_mae']['count'], 0)

    def test_reuses_manifest(self):
        (self.root / 'manifest.json').write_text(json.dumps({
            'elemental_reference': {'basis': 'train_only', 'values': {'H': 7.}, 'units': 'eV/atom'}}))
        group = self.evaluate('--baseline', 'composition_linear')['splits']['test']['overall']
        self.assertEqual(group['composition_linear']['metrics']['energy_mae']['value'], 10.)

    def test_refuses_unidentified_compositions(self):
        for train, test in [(frame(['H'], 2), ['He']), (frame(['H', 'He'], 3), ['He'])]:
            (self.root / 'train.extxyz').write_text(train)
            (self.root / 'valid.extxyz').write_text(train)
            (self.root / 'test.extxyz').write_text(frame(test, 100))
            with self.assertRaisesRegex(ValueError, 'test.*He'):
                self.evaluate('--baseline', 'constant')

    def test_element_force_mask_and_fingerprint_bins(self):
        (self.root / 'train.extxyz').write_text(frame(['H'], 2) + frame(['He'], 8))
        (self.root / 'test.extxyz').write_text(frame(['H', 'He'], 11))
        split = self.evaluate('--baseline', 'constant')['splits']['test']
        for el, expected in [('H', 0.), ('He', 1.)]:
            scores = split['by_element'][el]['constant']['metrics']
            self.assertEqual(scores['force_norm_mean']['value'], expected)
            self.assertEqual(scores['energy_mae']['value'], 1.)
        bins = split['by_property']['distance_to_train']['bins']
        self.assertEqual((bins[0]['min'], bins[0]['max']), (1., 1.))
        self.assertEqual(split['by_property']['coordination']['bins'][0]['min'], 1.)
        self.assertTrue(split['by_property']['density']['missing_reason'])


if __name__ == '__main__':
    unittest.main()
