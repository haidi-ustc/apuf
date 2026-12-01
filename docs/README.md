# docs/README.md — documentation index

Current documents (kept up to date):

| file | what it covers |
|---|---|
| `APUF_INVARIANT_V06.md` | base model definition: invariants, readout, radial_scalars |
| `GEOMETRY_AND_SPARSE_V070.md` | species-conditioned radial shells, quadrupole Gram invariants, sparse periodic edges |
| `CAPACITY_V066.md` | the measured capacity plateau and the radial-scalar fix |
| `FORCE_STRESS_TRAINING.md` | stress sign/units convention, loss weighting, tests |
| `PROFILING_V065.md` | per-phase timing, the 1/r fold, per-update cost model |
| `TRAINING_OPTIMIZATION_V064.md` | sampler, gradient accumulation, LR schedule |
| `DATA_PIPELINE_MATTERSIM_V061.md` | dataset parsing, splits, MatterSim finetune path |
| `MATTERSIM_COMPARISON.md` | pretrained-MatterSim protocol and commands |
| `MODEL_COMPARISON.md` | three-way measured comparison: APUF vs MatterSim vs CHGNet |
| `TEST_REPORT_V069.md` | v0.6.9 acceptance run, training curve, ablations, limitations |

Superseded design notes are **not** shipped in this project tree. They live in the release
`old/` area as `APUF-Lite-legacy-0.6.9/` (`docs-archive/`, `lean-legacy/`, `results-archive/`),
and remain reachable through git history. Nothing in this repository imports them.

Where a number appears in more than one place, the source of truth is the run artifact in
`results/` or the measured table in `MODEL_COMPARISON.md`; prose dates back to the release
that produced it.

| `THREE_MODEL_FAIR_COMPARISON_V072.md` | common GPa stress-loss profile and APUF/MatterSim/CHGNet comparison protocol |
