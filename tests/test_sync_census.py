"""Stage s24 I2: host↔device sync census (static part pure; dynamic part CUDA only)."""
import unittest

from tools import sync_census

FIXTURE = '''
def update(x, xs):
    a = x.item()
    b = x.cpu()
    c = x.tolist()
    if bool((x > 0).detach()):
        pass
    if x.any():
        pass
    i = torch.nonzero(x)
    f = float(x)
    n = int(x.numel())
    return a, b, c, i, f, n

def elsewhere(x):
    return x.item()
'''


class StaticCensusTests(unittest.TestCase):
    def test_fixture_count(self):
        """Carrying assertion: every candidate construct is found once, only in the named function."""
        sites = sync_census.scan_source(FIXTURE, "fixture.py", {"update"})
        categories = sorted(s["category"] for s in sites)
        self.assertEqual(categories, sorted([".item()", ".cpu()", ".tolist()", "bool()", "if <tensor reduction>",
                                             "torch.nonzero", "float()", "int()"]))
        self.assertTrue(all(s["function"] == "update" for s in sites))
        self.assertEqual(len(sync_census.scan_source(FIXTURE, "fixture.py")), len(sites) + 1)

    def test_training_path_census_names_the_volume_guard(self):
        """The guard identified in plan v2 F2 is a candidate, at a file:line inside energy_force_stress,
        and the refactored training loop itself adds no candidate."""
        report = sync_census.static_census()
        guard = [s for s in report["sites"] if "MIN_CELL_VOLUME" in s["source"] and s["category"] == "bool()"]
        self.assertEqual(len(guard), 1)
        self.assertEqual((guard[0]["file"], guard[0]["function"]), ("src/apuf_invariant.py", "energy_force_stress"))
        self.assertFalse([s for s in report["sites"] if s["file"] == "train_apuf.py"])
        self.assertEqual(report["candidates"], len(report["sites"]))


class DynamicCensusTests(unittest.TestCase):
    def test_volume_guard_syncs_once_per_stressed_frame(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        if not torch.cuda.is_available():
            self.skipTest("dynamic census needs CUDA")
        import tempfile
        from pathlib import Path
        from src.data_pipeline import prepare_dataset
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as d:
            prepare_dataset(root / "examples" / "Li.xyz", Path(d), use_mattersim=False)
            sync = sync_census.dynamic_census(d, updates=3, warmup=1, batch=4, seed=0, volume_guard="sync")
            host = sync_census.dynamic_census(d, updates=3, warmup=1, batch=4, seed=0, volume_guard="hostside")
        guard = [s for s in sync["sites"] if s["file"] == "src/apuf_invariant.py"]
        self.assertTrue(guard)
        self.assertEqual(sum(s["count"] for s in guard), sync["stressed_frames_per_update"] * 3)
        self.assertFalse([s for s in host["sites"] if s["file"] == "src/apuf_invariant.py"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
