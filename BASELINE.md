# Frozen v0.7.2 Li baseline

Check out `v0.7.2-baseline` for the measured source at `9a997fa`. The stage s14 commit contains the reproduction tool. The driver matched the source package against the archive host using a 135-file MD5 manifest. The packaged full Li example was reduced to 32 frames here. The archived checkpoint loads with 80,601 parameters, code version 0.7.2 and best epoch 22 of 40. The driver ran 101 tests successfully at the baseline commit.

The archived sequential split of 7,509 Li frames has 6,007 train (16 or 32 atoms), 751 validation (16) and 751 test (8, 12 or 16). The chronological holdout also withholds Li8 and Li12 from training. The manifest contains the original frame indices. Use the existing split files.

| Test quantity | Archived | Driver | Verdict |
|---|---:|---:|---|
| Energy (eV/atom) | 0.0067907255 | 0.0067907301 | PASS |
| Force, component-weighted (eV/Å) | 0.020318925 | 0.020318933 | PASS |
| Stress, nine entries (eV/Å³) | 0.0007569456 | 0.0007569453 | PASS |
| Stress, nine entries (GPa) | 0.12127605 | 0.1212761 | PASS |
| Stress, six components (GPa) | — | — | NOT_RUN |
| Constant energy (eV/atom) | 0.1102001065 | 0.103190 | INCONCLUSIVE |

PASS records numerical reproduction at the precision shown by the original comparison table. The driver's frame-weighted force MAE was 0.02166740 eV/Å. The metric contract specifies which errors and denominators to use. [Metric contract](docs/PHYSICS_CONTRACT.md)

The five checkpoint keys identify weights and architecture. The original process did not embed its Git state, seed, skin, graph backend, training arithmetic, loss profile or selection rule. The sidecars describe those settings. The training environment was Python 3.10.19, torch 2.9.1+cu128 on an RTX 4090 D. The driver target is Python 3.9 with torch 2.2.0+cu121. A complete archive environment lock is unavailable. [Provenance](reports/v072_provenance.json) · [Load report](reports/checkpoint_compatibility.md)

## Measurement-host commands

Run from the root of the s14 checkout with the archived checkpoint and split files mounted at the listed paths. The evaluator writes full input digests, the all-split metrics and both constant-predictor conventions to the JSON report.

```sh
python -m unittest discover -s tests -v
python train_apuf.py --help
python benchmarks/benchmark_apuf_invariant.py --atoms 12 --steps 2 --device auto
(cd proof && lake build APUF)
R=results/three_model_common_v072
python tools/reproduce_v072_baseline.py --checkpoint "$R/apuf/apuf.pt" --split-dir "$R/split" --device auto --json reports/reproduction_metrics.json
```
