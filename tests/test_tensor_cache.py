"""Stage s24 S1: persistent tensor cache.

KeyLogicTests are pure standard library (run anywhere, Python >= 3.9). The torch tests
(GPU host) prove a cache hit is bit-identical to a cold make_cache: torch.equal and the same
dtype for every tensor of every item, equal non-tensor fields and equal neighbour stats.
"""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import tensor_cache  # noqa: E402

HAVE_TORCH = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("ase") is not None


def inputs_for(split, **override):
    base = dict(cutoff=5.0, neighbor_skin=0.5, neighbor_backend="sparse", neighbor_builder="ase",
                image_range=1, dtype="float32", code_sha256={"make_cache": "a", "src/neighbors.py": "b"},
                versions={"numpy": "1", "ase": "2", "torch": "3", "mattersim": "absent"})
    frame_ids = override.pop("frame_ids", [0, 1, 2])
    base.update(override)
    return tensor_cache.key_inputs(split, frame_ids, **base)


class KeyLogicTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.split = self.dir / "train.extxyz"
        self.split.write_text("frame data v1\n", encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_key_is_deterministic_and_order_free(self):
        a = inputs_for(self.split)
        b = inputs_for(self.split, code_sha256={"src/neighbors.py": "b", "make_cache": "a"})
        self.assertEqual(tensor_cache.cache_key(a), tensor_cache.cache_key(b))
        self.assertEqual(len(tensor_cache.cache_key(a)), 64)
        json.dumps(a)                                  # manifest-serialisable

    def test_every_input_changes_the_key(self):
        """Catches: a key input that is recorded but not hashed (stale cache served)."""
        reference = tensor_cache.cache_key(inputs_for(self.split))
        variants = {
            "frame_ids": inputs_for(self.split, frame_ids=[0, 1]),
            "frame_order": inputs_for(self.split, frame_ids=[0, 2, 1]),
            "cutoff": inputs_for(self.split, cutoff=5.5),
            "skin": inputs_for(self.split, neighbor_skin=1e-3),
            "backend": inputs_for(self.split, neighbor_backend="dense"),
            "builder": inputs_for(self.split, neighbor_builder="numpy"),
            "image_range": inputs_for(self.split, image_range=2),
            "dtype": inputs_for(self.split, dtype="float64"),
            "code": inputs_for(self.split, code_sha256={"make_cache": "changed", "src/neighbors.py": "b"}),
            "versions": inputs_for(self.split, versions={"numpy": "1", "ase": "2", "torch": "3",
                                                         "mattersim": "1.2.0"}),
        }
        other = self.dir / "valid.extxyz"
        other.write_text("frame data v1\n", encoding="utf-8")
        variants["split_path"] = inputs_for(other)
        keys = {name: tensor_cache.cache_key(v) for name, v in variants.items()}
        for name, key in keys.items():
            self.assertNotEqual(key, reference, name)
        self.split.write_text("frame data v2\n", encoding="utf-8")
        self.assertNotEqual(tensor_cache.cache_key(inputs_for(self.split)), reference, "split content")

    def write_entry(self, inputs, items=b"payload", manifest_patch=None):
        key = tensor_cache.cache_key(inputs)
        entry = tensor_cache.entry_dir(self.dir / "cache", key)
        entry.mkdir(parents=True)
        (entry / "items.pt").write_bytes(items)
        manifest = {"key": key, "key_inputs": inputs, "items_sha256": tensor_cache.sha256_file(entry / "items.pt")}
        manifest.update(manifest_patch or {})
        (entry / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return entry

    def test_lookup_accepts_only_a_consistent_entry(self):
        inputs = inputs_for(self.split)
        self.assertIsNone(tensor_cache.lookup(self.dir / "cache", inputs)[1])          # empty
        entry = self.write_entry(inputs)
        self.assertEqual(tensor_cache.lookup(self.dir / "cache", inputs)[1], entry)     # hit
        (entry / "items.pt").write_bytes(b"payload, corrupted")
        self.assertIsNone(tensor_cache.lookup(self.dir / "cache", inputs)[1])          # digest
        (entry / "items.pt").write_bytes(b"payload")
        (entry / "manifest.json").write_text("{not json", encoding="utf-8")
        self.assertIsNone(tensor_cache.lookup(self.dir / "cache", inputs)[1])          # manifest

    def test_lookup_rejects_manifest_with_different_inputs(self):
        inputs = inputs_for(self.split)
        self.write_entry(inputs, manifest_patch={"key_inputs": inputs_for(self.split, cutoff=6.0)})
        self.assertIsNone(tensor_cache.lookup(self.dir / "cache", inputs)[1])


@unittest.skipUnless(HAVE_TORCH, "torch/ase not installed (GPU host test)")
class CacheEqualityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ase.io import read, write
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.split = cls.dir / "train.extxyz"
        frames = read(str(ROOT / "examples" / "Li.xyz"), index=":6")
        frames[5].pbc = (True, True, False)
        write(str(cls.split), frames, format="extxyz")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def structures(self):
        from src.data_pipeline import load_ase_atoms
        return load_ase_atoms(str(self.split))[0]

    def build(self, device, use_cache, cache_dir):
        import torch
        import train_apuf
        stats, report = {}, {}
        structures = self.structures()
        cache = train_apuf.cached_make_cache(
            structures, torch.device(device), 5.0, split_path=str(self.split),
            frame_ids=list(range(len(structures))), cache_dir=str(cache_dir), use_cache=use_cache,
            neighbor_skin=1e-3, stats=stats, report=report)
        return cache, stats, report

    def assert_identical(self, a, b):
        import torch
        self.assertEqual(len(a), len(b))
        for x, y in zip(a, b):
            self.assertEqual(set(x), set(y))
            for key in x:
                u, v = x[key], y[key]
                if isinstance(u, torch.Tensor):
                    self.assertIsInstance(v, torch.Tensor, key)
                    self.assertEqual((u.dtype, u.shape, u.device), (v.dtype, v.shape, v.device), key)
                    self.assertTrue(torch.equal(u, v), key)            # bitwise for float32
                else:
                    self.assertEqual(u, v, key)

    def run_devices(self):
        import torch
        return ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

    def test_cold_miss_and_warm_hit_are_bit_identical(self):
        """Carrying assertion: cold (no cache) == first build (miss, saved) == reload (hit)."""
        for device in self.run_devices():
            cache_dir = self.dir / f"cache_{device}"
            cold, cold_stats, cold_report = self.build(device, False, cache_dir)
            miss, miss_stats, miss_report = self.build(device, True, cache_dir)
            hit, hit_stats, hit_report = self.build(device, True, cache_dir)
            self.assertEqual(cold_report["enabled"], False)
            self.assertEqual((miss_report["hit"], hit_report["hit"]), (False, True))
            self.assertEqual(miss_report["key"], hit_report["key"])
            self.assert_identical(cold, miss)
            self.assert_identical(cold, hit)
            self.assertEqual(cold_stats, miss_stats)
            self.assertEqual(cold_stats, hit_stats)
            manifest = json.loads((Path(hit_report["directory"]) / "manifest.json").read_text())
            self.assertEqual(manifest["frames"], 6)
            self.assertEqual(manifest["key_inputs"]["frame_ids"], list(range(6)))

    def test_changed_split_misses(self):
        cache_dir = self.dir / "cache_changed"
        _, _, first = self.build("cpu", True, cache_dir)
        original = self.split.read_bytes()
        try:
            self.split.write_bytes(original.replace(b"Li ", b"Li  ", 1))   # same data, different bytes
            _, _, second = self.build("cpu", True, cache_dir)
        finally:
            self.split.write_bytes(original)
        self.assertFalse(second["hit"])
        self.assertNotEqual(first["key"], second["key"])

    def test_flags(self):
        import train_apuf
        d = train_apuf.build_arg_parser().parse_args([])
        self.assertEqual((d.no_cache, Path(d.cache_dir).name), (False, "tensor_cache"))
        self.assertTrue(train_apuf.build_arg_parser().parse_args(["--no-cache"]).no_cache)


if __name__ == "__main__":
    unittest.main(verbosity=2)
