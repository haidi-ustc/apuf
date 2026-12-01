# Three-model from-scratch comparison — APUF-Lite v0.7.2

Single self-contained result folder: split, all three model outputs, the master log and this note.

## What was run

`benchmarks/compare_three_models.py` with the v0.7.2 common loss profile
(energy 1.0 eV/atom, force 1.0 eV/A, stress 0.1 in GPa^2, all labelled structures
supervised for stress each batch), one shared split, one seed, one budget:

- epochs 40, max-steps-per-epoch 1500, batch size 8, initial lr 5e-4, seed 42, CUDA
- device: NVIDIA GeForce RTX 4090 D
- protocol id in the report: `three-framework-from-scratch-common-unit-loss-v1`

## Data (regenerated in this checkout)

The requested inputs `results/s06_long/split/{train,valid,test}.extxyz` do not exist in
this tree — this checkout is the v0.7.2 source package, whose `results/` holds only logs
and a 63-frame smoke split. The split was therefore rebuilt from the Li trajectory that
produced it, with the repository's own deterministic splitter:

```
python tools/prepare_dataset.py --input /home/slave/dev/pes/data/Li.xyz \
  --out-dir results/three_model_common_v072/split \
  --train-ratio 0.8 --valid-ratio 0.1 --test-ratio 0.1 \
  --split-method sequential --seed 42 --no-mattersim-tools
```

- source: `/home/slave/dev/pes/data/Li.xyz`, 7509 frames, all with energy + forces + stress
  (Li8/Li12/Li16/Li32; sha256 `26b790601a03dc28a8ff6c334ee0546746519714dbaa11c0b85d15c08ecb1f12`)
- sequential holdout (chronological, no shuffling): 6007 train / 751 valid / 751 test
- provenance and per-frame indices: `split/dataset_manifest.json`

The 6007/751/751 counts differ from the historical 6008/751/750 by one frame because the
splitter's remainder rule assigns the two leftover frames to valid and test; the union is
still all 7509 frames, disjoint and in file order.

## Environment

Run in conda env `mlb-mattersim` (/home/slave/anaconda3/envs/mlb-mattersim):
Python 3.10.19, torch 2.9.1+cu128, torch_geometric 2.7.0, mattersim 1.2.0,
chgnet 0.4.2, ase 3.24.0. One interpreter was used for all three frameworks
(--python-apuf/--python-mattersim/--python-chgnet the same path).

The conda env literally named `mattersim` cannot run this: it has only ase 3.23.0 and no
torch, torch_geometric, mattersim or chgnet. `dev` and `.venvs/mlipbench2` also carry the
full stack (mattersim 1.2.5 in the venv) and are equivalent alternatives.

## Results (test split, 751 frames, evaluated once after validation selection)

| model | params | train wall (s) | E MAE (eV/atom) | F MAE (eV/A) | S MAE (eV/A^3) | S MAE (GPa) | E / const |
|---|---|---|---|---|---|---|---|
| APUF-Invariant | 80,601 | 449.7 | 0.006791 | 0.020319 | 0.0007569 | 0.12128 | 0.0616 |
| MatterSim M3GNet (scratch) | 75,593 | 597.7 | 0.010832 | 0.015627 | 0.0006222 | 0.09969 | 0.0983 |
| CHGNet (scratch) | 72,733 | 1574.8 | 0.109498 | 0.076390 | 0.0017851 | 0.28600 | 0.9936 |

Reference: training-mean constant predictor = 0.11020 eV/atom on this test split.

Ranks: APUF has the lowest energy error (1.6x better than M3GNet, 16x better than CHGNet);
M3GNet has the lowest force error (APUF +30%) and the lowest stress error (APUF +22%);
CHGNet is the weakest on all three and barely beats the constant predictor on energy.

Selected checkpoint per framework (native selection rule, not harmonised):

- APUF: best epoch 22, APUF normalised E/F/S validation score
- MatterSim: best epoch 35, lowest combined val loss, EMA weights
- CHGNet: `bestE_epoch9_...` — its Trainer picks the lowest validation **energy** MAE,
  so it stopped improving at epoch 9 of 40. Its 40-epoch budget was mostly spent after
  selection; this is the framework's own rule, recorded here as a comparability limit.

## Files

```
split/train.extxyz, split/valid.extxyz, split/test.extxyz   shared inputs (6007/751/751)
split/dataset_manifest.json                                 split provenance + indices
three_model_common_v072.log                                 master stdout (tee)
three_model_comparison.json                                 master report, all rows + limits
apuf/train.log, apuf/training_timing.json, apuf/apuf.pt      APUF run + checkpoint
apuf/apuf.pt.training.{jsonl,csv}                            APUF per-epoch history
mattersim.log, mattersim.json                               M3GNet run + metrics
chgnet.log, chgnet.json                                     CHGNet run + metrics
```

Reproduce exactly (same env, same seed):

```
cd /home/slave/dev/pes/APUF-Lite-v0.7.2
PY=/home/slave/anaconda3/envs/mlb-mattersim/bin/python
R=results/three_model_common_v072
$PY benchmarks/compare_three_models.py \
  --train $R/split/train.extxyz --valid $R/split/valid.extxyz --test $R/split/test.extxyz \
  --epochs 40 --max-steps-per-epoch 1500 --batch-size 8 --seed 42 --lr 5e-4 --device cuda \
  --python-apuf $PY --python-mattersim $PY --python-chgnet $PY \
  --out-dir $R 2>&1 | tee $R/three_model_common_v072.log
```
