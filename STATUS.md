# Stage s14 status

| Date (UTC) | Phase | Owner | Gate |
|---|---|---|---|
| 2026-12-01 | Phase 0, M0 baseline freeze | Development agent (source), measurement driver (execution) | PASS (M0) |

The driver reproduced the archived test energy, force and nine-entry stress with two independent evaluation paths. The three-split report includes full split digests, six-component stress and the train-centred constant. The split-centred diagnostic accounts for the earlier constant discrepancy. [Measured baseline and limits](BASELINE.md)

| Driver check at `11458bc` | Result |
|---|---|
| Unit suite | PASS, 105 tests in 73.7 s (101 tests at `9a997fa`) |
| Trainer CLI help | PASS |
| Benchmark, 12 atoms, 2 steps, device auto | PASS |
| Lean typecheck with `lake env lean` | PASS, 10 modules plus `APUF.lean` (11/11) |
| Lean `sorry` / `admit` scan | PASS |

**Next action (development agent)** — Start PLAN.md Phase 1, physics contract hardening.
