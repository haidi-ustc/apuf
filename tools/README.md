# tools/ — dataset and comparison helpers

| tool | purpose |
|---|---|
| `prepare_dataset.py` | parse an extxyz file, deduplicate, split train/valid/test, write a manifest |
| `compare_mattersim.py` | evaluate a pretrained MatterSim checkpoint against this split |
| `patch_mattersim_source.py` | patch the bundled MatterSim finetuner validation loader |
| `diagnose_v071.py` | v0.7.1 gates: cache profile, builder parity vs ASE, checkpoint and training-gradient parity across graph configurations |

The size-matched, from-scratch comparisons live in `benchmarks/` instead, because they are
measurements of this project's claims rather than data utilities.
