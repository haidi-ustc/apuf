# scripts/ — environment and acceptance helpers

| script | purpose |
|---|---|
| `install_apuf.sh` | create the PES virtualenv and install requirements (`keep` or `cuda`) |
| `setup_apuf_benchmark_env.sh` | build the MatterSim benchmark environment and patch its finetuner |
| `finetune_mattersim.sh` | run MatterSim's own finetune entry point on this dataset |
| `onekey_test.ps1` | PowerShell counterpart of the root `onekey_test.sh` |

Lean helpers moved to `proof/` in v0.6.9: `setup_lean_once.sh`, `setup_apuf_lean_cache.sh`,
`setup_apuf_lean_cache.ps1`.

The root `onekey_test.sh` is the acceptance entry point and is intentionally kept at the
repository root, because that is the documented command for the release feedback loop.


## Three-framework comparison environments

MatterSim is installed in the isolated `pes/.venv-apuf-bench` environment by:

```bash
bash scripts/setup_apuf_benchmark_env.sh
```

Install CHGNet into the same environment (reusing the existing PyTorch/CUDA):

```bash
bash scripts/setup_chgnet_env.sh
```

The three-model comparison can then use:
- APUF: `../.venv/bin/python`
- MatterSim: `../.venv-apuf-bench/bin/python`
- CHGNet: `../.venv-apuf-bench/bin/python`

The `references/chgnet-source-audit.tar.gz` archive is the source snapshot
provided for this comparison's API/loss audit. Runtime installation uses the
official CHGNet 0.3.0 package in the shared benchmark environment.
