"""Persistent, content-addressed tensor cache for train_apuf.make_cache (stage s24 S1).

make_cache spends minutes per run on label parsing and neighbour graphs (≈450 s for
6 007 frames). The host-side items it builds (CPU tensors, before pinning/transfer) are a
pure function of:

  * the split file (absolute path and SHA-256 of its bytes) and the frame ids taken from it;
  * cutoff, neighbour skin, neighbour backend, neighbour builder, image range, dtype;
  * the code that builds them (SHA-256 of the make_cache/get_labels/host_volume_ok source and
    of src/neighbors.py) and the numpy / ASE / torch versions that execute it.

`key_inputs` collects exactly these, `cache_key` hashes their canonical JSON, and the
items live in `<cache_dir>/<key>/items.pt` with a `manifest.json` that records the key
inputs, the items file digest and the build time. A load re-derives the key, checks the
manifest and the items digest, and refuses anything that does not match. Writes go to a
temporary directory renamed into place, so an interrupted build never leaves a partial
entry.

Key logic is pure standard library; torch is imported only to save/load the items.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

SCHEMA = 1
DEFAULT_CACHE_DIR = "results/tensor_cache"


def sha256_file(path, chunk=1 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def key_inputs(split_path, frame_ids, *, cutoff, neighbor_skin, neighbor_backend, neighbor_builder,
               image_range, dtype, code_sha256, versions, split_sha256=None):
    """Everything that changes the cached tensors, as a JSON-serialisable dict."""
    path = Path(split_path).resolve()
    return {
        "schema": SCHEMA,
        "split_path": str(path),
        "split_sha256": split_sha256 or sha256_file(path),
        "frame_ids": [int(i) for i in frame_ids],
        "cutoff": float(cutoff),
        "neighbor_skin": float(neighbor_skin),
        "neighbor_backend": str(neighbor_backend),
        "neighbor_builder": str(neighbor_builder),
        "image_range": int(image_range),
        "dtype": str(dtype),
        "code_sha256": dict(sorted(code_sha256.items())),
        "versions": dict(sorted(versions.items())),
    }


def cache_key(inputs):
    return hashlib.sha256(json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def entry_dir(cache_dir, key):
    return Path(cache_dir) / key


def lookup(cache_dir, inputs):
    """(key, directory) if a valid entry exists for `inputs`, else (key, None)."""
    key = cache_key(inputs)
    directory = entry_dir(cache_dir, key)
    manifest_path = directory / "manifest.json"
    items_path = directory / "items.pt"
    if not (manifest_path.exists() and items_path.exists()):
        return key, None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return key, None
    if manifest.get("key") != key or manifest.get("key_inputs") != inputs:
        return key, None
    if manifest.get("items_sha256") != sha256_file(items_path):
        return key, None
    return key, directory


def save(cache_dir, inputs, payload, build_seconds):
    """Write payload (items + stats) atomically; returns the entry directory."""
    import torch
    key = cache_key(inputs)
    final = entry_dir(cache_dir, key)
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{key[:12]}-", dir=str(cache_dir)))
    try:
        items_path = staging / "items.pt"
        torch.save(payload, items_path)
        manifest = {"key": key, "key_inputs": inputs, "items_sha256": sha256_file(items_path),
                    "frames": len(payload["items"]), "build_seconds": build_seconds,
                    "created": time.strftime("%Y-%m-%d %H:%M:%S %z", time.localtime())}
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
        if final.exists():                  # a concurrent writer won, or a stale invalid entry
            shutil.rmtree(final, ignore_errors=True)
        os.replace(staging, final)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
    return final


def load(directory):
    import torch
    return torch.load(Path(directory) / "items.pt", map_location="cpu", weights_only=False)
