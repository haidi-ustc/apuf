# Stage s14 status

| Date (UTC) | Phase | Owner |
|---|---|---|
| 2026-12-01 | Phase 0, M0 baseline freeze | Development agent (source), measurement driver (execution) |

**Gate 0: PASS on provenance, load and reproduction; two deliverables outstanding (training-host environment lock, owner acceptance of the task-2 substitute)**

The driver reproduced the archived test energy, force and nine-entry stress with two independent evaluation paths. The three-split report includes full split digests, six-component stress and the train-centred constant. The split-centred diagnostic accounts for the earlier constant discrepancy. [Measured baseline and limits](BASELINE.md)

| Driver check | Result |
|---|---|
| Clean-tree reproduction | Ran at `ff49612`, JSON committed in `a761688` |
| Unit suite at `11458bc` | PASS, 105 tests in 73.7 s (101 tests at `9a997fa`) |
| Trainer CLI help | PASS |
| Benchmark, 12 atoms, 2 steps, device auto | PASS |
| Lean typecheck with `lake env lean` | PASS, 10 modules plus `APUF.lean` (11/11) |
| Lean `sorry` / `admit` scan | PASS |

## Blockers and deferred work

| Item | Status | Evidence or action |
|---|---|---|
| Training-host environment lock | BLOCKED | The archive has no export. The driver locked the reproduction host. [Reproduction lock](reports/environment_lock_reproduction.txt) |
| PLAN §4 task-2 substitute | Pending owner acceptance | Review the sidecars and the precision of the epoch-22 validation and test comparisons. [Basis and limits](BASELINE.md) |
| Per-frame test predictions (PLAN §3.3) | Deliberately deferred | This freeze retains aggregate errors. Per-frame predictions remain a separate output for paired comparisons. |

**Next action** — Proceed to PLAN.md Phase 1, physics contract hardening, after owner acceptance of the task-2 substitute.
