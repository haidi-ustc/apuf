import unittest
from train_apuf import CoverageShuffle


class CoverageShuffleTests(unittest.TestCase):
    def test_one_cycle_covers_every_index_once(self):
        sampler=CoverageShuffle(17,123)
        selected=[]
        for _ in range(3):
            selected.extend(sampler.take(5))
        selected.extend(sampler.take(2))
        self.assertEqual(len(selected),17)
        self.assertEqual(set(selected),set(range(17)))

    def test_deterministic_for_same_seed(self):
        a=CoverageShuffle(100,77)
        b=CoverageShuffle(100,77)
        self.assertEqual(a.take(30),b.take(30))
        self.assertEqual(a.take(30),b.take(30))

    def test_different_seed_changes_order(self):
        a=CoverageShuffle(100,77)
        b=CoverageShuffle(100,78)
        self.assertNotEqual(a.take(30),b.take(30))

    def test_no_duplicate_inside_epoch_batch(self):
        sampler=CoverageShuffle(200,42)
        chosen=sampler.take(150)
        self.assertEqual(len(chosen),len(set(chosen)))


if __name__=="__main__":
    unittest.main(verbosity=2)
