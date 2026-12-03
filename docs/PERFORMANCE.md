# Performance — APUF-Invariant training throughput (stage s24)

Units are frames (structures) per second of training. Rows marked *driver* are GPU-host measurements reported at the start of s24 S1–S3. Rows marked *pending* have no measurement yet; they show the command that will fill them. Memory columns are blank where the measurement did not report memory. No number on this page is estimated.

APUF size for every row: 8 739 active / 80 601 total parameters (hidden 64, rank 8) unless the row says otherwise.

## 1. Volume guard (S2)

| config | syncs / update | s / epoch | frames/s | Δ epoch time | peak memory | source |
|---|---:|---:|---:|---:|---:|---|
| `--volume-guard sync` (default, v0.7.2) | 8.05 | 68.40 | 17.54 | — | not reported | driver |
| `--volume-guard hostside` | 0.05 | 63.08 | 19.02 | −7.8 % | not reported | driver |
| `--volume-guard off` | 0.05 | not reported | not reported | — | not reported | driver (census only) |

The sync census attributes all of the `sync` budget to the volume check `bool((V > 1e-12).detach())` (`src/apuf_invariant.py` `energy_force_stress`, reached from `train_apuf.training_sample_loss`). That is one device read per stressed frame.

**Recommended: `--volume-guard hostside`.** It applies the same check: `make_cache` evaluates `|det(cell)| > 1e-12` on the CPU cell once per frame and stores it as `volume_ok`. A degenerate periodic cell still raises `ValueError` before the 1/V division. Only the location of the check changes, not its outcome. Evidence (`tests/test_volume_guard.py`):

| test | assertion |
|---|---|
| `test_all_modes_give_identical_energy_force_stress_float64` | sync / hostside / off: bitwise-equal E/F/S on 4 Li frames, float64 |
| `NearDegenerateBatchTests.test_batch_with_cell_just_above_threshold_is_identical_in_every_mode` | batch of 3 Li frames + a cell with V = 1.5e-12 Å³: E/F/S agree to 1e-10 (float64) in all three modes |
| `NearDegenerateBatchTests.test_cell_just_below_threshold_raises_in_sync_and_hostside` | V = 0.5e-12 Å³: `sync` and `hostside` raise `ValueError`; `off` does not check |
| `NearDegenerateBatchTests.test_cells_straddle_the_threshold_in_float32_and_float64` | float32 cached decision equals float64 decision for both cells |

`off` is not recommended. It removes the check rather than moving it. The default stays `sync`, so a run without flags reproduces v0.7.2.

## 2. Where the step time goes (driver)

Model width, default batch, `sync` guard:

| hidden | frames/s | peak memory |
|---:|---:|---:|
| 32 | 18.44 | not reported |
| 64 | 18.89 | not reported |
| 128 | 17.76 | not reported |

Batch size:

| batch | frames/s | relative | peak memory |
|---:|---:|---:|---:|
| 8 | reference | 1.00 | not reported |
| 32 | 25.51 | +35 % | not reported |

Halving or doubling the width leaves frames/s flat, so the step is not compute-bound. Raising the batch raises frames/s, so the cost is per-structure dispatch: B forwards, B force grads, B strain grads and B backwards per update. S3 addresses this.

## 3. Tensor cache (S1)

| config | frames | seconds | source |
|---|---:|---:|---|
| v0.7.2 (no persistent cache, every run) | 6 007 | ≈ 450 | driver |
| S1 cold (`--cache-dir`, miss: build + save) | 6 007 | pending | `[CACHE] split=train … hit=False seconds=…` |
| S1 warm (hit: load + verify digest + transfer) | 6 007 | pending | `[CACHE] split=train … hit=True seconds=…` |
| `--no-cache` | 6 007 | = v0.7.2 path | — |

Bit-identity: `tests/test_tensor_cache.py::CacheEqualityTests` requires `torch.equal` with the same dtype, shape and device for every tensor of every item. It also requires equal `pbc`, `natoms`, `volume_ok` and neighbour stats across three builds: cold (`--no-cache`), miss and hit. It runs on the CPU and, when available, on CUDA.

## 4. Batched frames (S3)

`--batch-frames` (opt-in, sparse backend). The B frames of an update form one disjoint-union graph, with each frame's strain ε_b and atom offsets. The update runs one forward, one `autograd.grad` over [positions, ε] and one backward over the summed per-frame losses. `--no-batch-frames` (default) is the v0.7.2 loop.

| config | frames/s | Δ vs loop | peak memory | source |
|---|---:|---:|---:|---|
| loop, `hostside`, batch 8 | pending | — | pending | `profile_step.py apuf --frame-path loop batched --volume-guard hostside` |
| batched, `hostside`, batch 8 | pending | pending | pending | same run (interleaved arms) |
| loop, `hostside`, batch 32 | pending | — | pending | same, order file with `--batch 32` |
| batched, `hostside`, batch 32 | pending | pending | pending | same |

Replay gate (`tools/replay_batched.py`, `tests/test_batched_frames.py`): float64 rtol 1e-10 / atol 1e-12 on per-frame E/F/S, per-frame and batch losses, pre-clip gradients, the clipped AdamW step and the Adam moments.

| replay | updates | result | source |
|---|---:|---|---|
| float64, CPU | pending | pending | `python tools/replay_batched.py --device cpu` |
| float64, CUDA | pending | pending | `python tools/replay_batched.py --device cuda` |
| float32, CUDA (reported, not gated) | pending | pending | same run, `float32` block, with `loop_vs_loop_floor` |
