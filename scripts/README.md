# scripts/ — environment and acceptance helpers

| script | purpose |
|---|---|
| `install_apuf.sh` | create the PES virtualenv and install requirements (`keep` or `cuda`) |
| `setup_apuf_benchmark_env.sh` | build the MatterSim benchmark environment and patch its finetuner |
| `setup_lean_once.sh` | install elan and fetch the pinned Lean toolchain |
| `setup_apuf_lean_cache.sh` | warm or reuse the shared mathlib cache (`online` once, offline after) |
| `finetune_mattersim.sh` | run MatterSim's own finetune entry point on this dataset |
| `onekey_test.ps1` | PowerShell counterpart of the root `onekey_test.sh` |

The root `onekey_test.sh` is the acceptance entry point and is intentionally kept at the
repository root, because that is the documented command for the release feedback loop.
