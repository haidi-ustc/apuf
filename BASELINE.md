# Frozen v0.7.2 Li baseline

Run `git rev-parse v0.7.2-baseline` in this repository. The expected commit is `9a997fafd0b1aa918f2e3f9da1e78a0686980536`. The two-host MD5 comparison found 134 byte-identical files among 135 shared paths. The exception is `examples/Li.xyz`, reduced to 32 frames here. The archive host had no Git repository. The manifest documents the compared files. Its entries for `train_apuf.py` and `CHANGELOG.md` match the blobs at `11458bc` and differ from those at the baseline tag. [Source manifest](reports/v072_source_manifest.md5)

The driver ran the reproduction tool at `11458bc`. The archived checkpoint loads with 80,601 parameters, code version 0.7.2 and best epoch 22. Training early-stopped at epoch 32 of a 40-epoch budget. The driver ran 101 tests successfully at the baseline commit.

The archived sequential split of 7,509 Li frames has 6,007 train (16 or 32 atoms), 751 validation (16) and 751 test (8, 12 or 16). The chronological holdout also withholds Li8 and Li12 from training. The manifest contains the original frame indices. Use the existing split files.

**Gate 0: PASS on provenance, load and reproduction; two deliverables outstanding (training-host environment lock, owner acceptance of the task-2 substitute)**

On the same checkpoint and split, the reproduction tool and the driver’s independent `CachedNeighborGraph` harness agree on test energy, component-weighted force and nine-entry stress at the quoted precision. All three reproduce the archive. The six-component test stress is now measured. [Measurement report and full checkpoint and split digests](reports/reproduction_metrics.json)

| Quantity | Train | Valid | Test |
|---|---:|---:|---:|
| Frames | 6,007 | 751 | 751 |
| Atoms per frame | 16, 32 | 16 | 8, 12, 16 |
| Energy MAE (eV/atom) | 0.00777514 | 0.00439419 | 0.00679073 |
| Force MAE (eV/Å) | 0.02754573 | 0.01447019 | 0.02031893 |
| Stress MAE, six components (eV/Å³) | 0.00140871 | 0.00075117 | 0.00096496 |
| Stress MAE, six components (GPa) | 0.22570078 | 0.12035070 | 0.15460430 |
| Stress MAE, nine entries, trainer/selection definition (eV/Å³) | 0.00113327 | 0.00059570 | 0.00075695 |
| Stress MAE, nine entries, trainer/selection definition (GPa) | 0.18157046 | 0.09544189 | 0.12127606 |
| Train-centred constant MAE (eV/atom), **PASS** on test | 0.25597274 | 0.11633880 | 0.11020011 |
| Split-centred constant MAE (eV/atom), diagnostic | 0.25597274 | 0.07544218 | 0.10318975 |

The train-centred constant is −1.7065599113 eV/atom. Its test MAE reproduces the archived 0.11020010652140942 eV/atom. Fitting the constant to the test labels explains the driver’s earlier 0.103190 eV/atom. The driver also measured 0.02166740 eV/Å when weighting frames equally for force. [Metric contract](docs/PHYSICS_CONTRACT.md)

## Limits of this freeze

- **substitute for PLAN §4 task 2, subject to owner acceptance**. The five-key checkpoint has no fields for the training seed, skin, backend, loss profile or precision, so the literal checkpoint-only check is unachievable. The run’s sidecars record seed 42, sparse backend, ASE builder, skin 0.5 Å, `skin_escalated_frames=0`, E/F/S loss weights 1/1/0.1 with stress in GPa, and TF32 off. Evaluating the saved weights reproduces the epoch-22 validation and test rows numerically. Test energy and force match exactly. Validation energy is 0.004394201096147299 eV/atom in the archive and 0.004394193645566702 in the reproduction, and nine-entry test stress differs by one float32 step. These comparisons support the sidecar association but cannot establish a bit-level match of both rows or uniquely identify training settings. [Run log](results/three_model_common_v072/apuf/train.log) · [Epoch history](results/three_model_common_v072/apuf/apuf.pt.training.jsonl) · [Reproduction](reports/reproduction_metrics.json)
- An exact training environment lock does not exist. The archive README records Python 3.10.19 and torch 2.9.1+cu128. The driver reproduced the archived test metrics with Python 3.9.20 and torch 2.2.0+cu121 on an RTX 4090 D. Those environment differences preserved the results at the quoted precision for this checkpoint and split. [Archive README](results/three_model_common_v072/README.md)
- The frozen JSON labels sparse backend, ASE builder and 0.5 Å skin as requested evaluation settings. The tool supplies these values to the cache builder and does not instrument the executed graph path.

## Measurement-host commands

Run from the root of the s14 checkout with the archived checkpoint and split files mounted at the listed paths. The evaluator writes full input digests, the all-split metrics and the train-centred baseline and split-centred diagnostic to the JSON report.

```sh
python -m unittest discover -s tests -v
python train_apuf.py --help
python benchmarks/benchmark_apuf_invariant.py --atoms 12 --steps 2 --device auto
R=results/three_model_common_v072
python tools/reproduce_v072_baseline.py --checkpoint "$R/apuf/apuf.pt" --split-dir "$R/split" --device auto --json reports/reproduction_metrics.json
```

**Driver-run Lean check.** Inside the initialized Lean cache with the project sources synced, the driver ran `lake env lean` per source file (reported 11/11, including `APUF.lean`). To repeat the typecheck on every module imported by the current root and then the root itself, run from the repository root:

```sh
(cd ../.apuf-lean-cache && set -e
 for src in $(awk '/^import APUF[.]/ {gsub(/[.]/,"/",$2); print $2 ".lean"}' APUF.lean) APUF.lean; do
   lake env lean -o ".lake/build/lib/lean/${src%.lean}.olean" "$src"
 done)
```
