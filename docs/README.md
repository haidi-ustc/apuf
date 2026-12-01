# docs/README.md — documentation index

Current documents (kept up to date):

| file | what it covers |
|---|---|
| `APUF_INVARIANT_V06.md` | model definition: invariants, readout, radial_scalars |
| `CAPACITY_V066.md` | the measured capacity plateau and the radial-scalar fix |
| `FORCE_STRESS_TRAINING.md` | stress sign/units convention, loss weighting, tests |
| `PROFILING_V065.md` | per-phase timing, the 1/r fold, per-update cost model |
| `TRAINING_OPTIMIZATION_V064.md` | sampler, gradient accumulation, LR schedule |
| `DATA_PIPELINE_MATTERSIM_V061.md` | dataset parsing, splits, MatterSim finetune path |
| `MATTERSIM_COMPARISON.md` | pretrained-MatterSim protocol and commands |
| `MODEL_COMPARISON.md` | three-way measured comparison: APUF vs MatterSim vs CHGNet |
| `TEST_REPORT_V069.md` | v0.6.9 acceptance run, training curve, ablations, limitations |

Archived design notes (`docs/archive/`) are superseded but kept for provenance:
`APUF_THEORY_V04.md`, `APUF_THEORY_V05.md`, `APUF_THEORY_V05_1.md`, `APUF_THEORY_V05_2.md`,
`LECER_V03_MATHEMATICS.md`, `LECER_APPROXIMATION_BOUNDS_V048.md`,
`TRAINING_PERFORMANCE_V062.md`, `TRAINING_PERFORMANCE_V063.md`.

Where a number appears in more than one place, the source of truth is the run artifact in
`results/` or the measured table in `MODEL_COMPARISON.md`; prose dates back to the release
that produced it.
