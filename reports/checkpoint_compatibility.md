# Archived APUF checkpoint compatibility

| Item | Recorded value or caller action | Verdict |
|---|---|---|
| `state_dict` | Driver loaded all trained tensors strictly with the frozen constructor, 80,601 parameters. | PASS |
| `config` | Supplies cutoff 5 Å and all nine saved architecture arguments listed in the provenance JSON. Constructor supplies decay 2.0, image range 1, alpha 0.25. For pre-v0.7 flags missing from config, `model_from_config` disables the corresponding features. | PASS |
| `history`, `best_epoch` | History through the saved improvement, epoch 22. The sidecar logs 32 epochs and marks epoch 32 as early-stopped. The budget was 40 epochs. | PASS |
| `code_version` | 0.7.2. Source anchor comes from the driver’s manifest comparison. | PASS |
| Git, training seed | Absent. Seed defaults to 42 in the trainer. The seed and Git state of the saved weights cannot be recovered on load. | INCONCLUSIVE |
| Graph and skin | Caller supplies sparse edges, ASE builder and skin 0.5 Å from the run log. Without edges the model runs dense. Cache helper defaults to sparse/ASE/0.5 Å, trainer CLI to sparse/ASE/0.001 Å. | INCONCLUSIVE |
| Precision, TF32 | Caller constructs float32 model and cache and explicitly disables both CUDA TF32 flags. Loading weights alone inherits the receiving model dtype and process settings. | INCONCLUSIVE |
| Split | Caller supplies the archived files and manifest. Loading chooses no split. Trainer can take explicit paths or split a source supplied via `--data`. Driver evaluated the archived split. | PASS |
| Loss and selection | Sidecars give E/F/S weights 1/1/0.1, stress in GPa, and best normalized validation score. Loading neither restores nor requires these training settings. | INCONCLUSIVE |
| Exact environment lock | README and timing record identify major versions. A complete environment export is missing. | BLOCKED |

The driver reproduced the archived test energy, force and nine-entry stress MAEs. The old payload has five keys. New saves add optional `provenance`, and the loader returns `None` for it on old files. PLAN §3.3 still requires external records for the full resolved configuration, frame IDs and split generator, package and hardware details, determinism, timing/memory, complete logs, test metrics and per-frame predictions.
