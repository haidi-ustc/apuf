import tempfile
import unittest
from pathlib import Path
from src.data_pipeline import parse_extxyz, split_indices, prepare_dataset


class ExtXYZPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sample=Path(__file__).resolve().parents[1]/"examples"/"Li.xyz"

    def test_li_extxyz_detects_complete_frames_and_truncated_tail(self):
        frames,meta=parse_extxyz(self.sample,return_metadata=True)
        self.assertEqual(len(frames),63)
        self.assertEqual(frames[0]["natoms"],32)
        self.assertEqual(frames[0]["composition"],{"Li":32})
        self.assertTrue(frames[0]["has_forces"])
        self.assertTrue(frames[0]["has_stress"])
        self.assertIsNotNone(frames[0]["energy"])
        self.assertEqual(meta["dropped_truncated_tail"]["available_atoms"],3)

    def test_auto_split_is_deterministic_and_non_overlapping(self):
        frames=parse_extxyz(self.sample)
        a=split_indices(frames,method="auto",seed=7)
        b=split_indices(frames,method="auto",seed=7)
        self.assertEqual(a,b)
        self.assertEqual(a["method_used"],"sequential")
        sets=[set(a[k]) for k in ("train","valid","test")]
        self.assertFalse(sets[0]&sets[1]); self.assertFalse(sets[0]&sets[2]); self.assertFalse(sets[1]&sets[2])
        self.assertEqual(len(set.union(*sets)),63)

    def test_prepare_writes_train_valid_test_and_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            report=prepare_dataset(self.sample,td,use_mattersim=False)
            out=Path(td)
            self.assertEqual(report["frames"],63)
            self.assertTrue((out/"train.extxyz").exists())
            self.assertTrue((out/"valid.extxyz").exists())
            self.assertTrue((out/"test.extxyz").exists())
            self.assertTrue((out/"dataset_manifest.json").exists())
            self.assertEqual(report["splits"]["train"]["count"],51)
            self.assertEqual(report["splits"]["valid"]["count"],6)
            self.assertEqual(report["splits"]["test"]["count"],6)

    def test_strict_mode_rejects_truncated_tail(self):
        with self.assertRaises(ValueError):
            parse_extxyz(self.sample,allow_truncated_tail=False)


if __name__=="__main__":
    unittest.main(verbosity=2)
