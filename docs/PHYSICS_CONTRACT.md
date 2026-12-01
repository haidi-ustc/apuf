# v0.7.2 baseline metric contract

Each frame has total energy E in eV, atom count N, forces in eV/Å and tensile-positive symmetric stress in eV/Å³. Δ denotes prediction minus reference. Compute each row separately on each explicit split.

| Quantity | Aggregation |
|---|---|
| Energy MAE (eV/atom) | Average of abs(ΔE)/N, one vote per frame. |
| Force MAE (eV/Å) | Sum abs(ΔF) over all atoms and x, y, z, divided by 3 × total atoms. |
| Stress MAE (eV/Å³) | Sum absolute errors for xx, yy, zz, yz, xz, xy, divided by 6 × labelled frames. Each independent component counts once. |
| Archived stress MAE (eV/Å³) | Sum absolute errors for the full symmetric 3 × 3 tensor, divided by 9 × labelled frames. Each off-diagonal pair contributes twice. The trainer uses this value for validation and checkpoint selection. |
| Stress MAE (GPa) | Multiply the corresponding eV/Å³ MAE by 160.21766208. |
| Constant energy MAE (eV/atom) | Fit c = mean over **training frames** of E/N. Predict that same c on every split. Report mean over **evaluation frames** of abs(E/N − c). Each frame has equal weight in both means. |

On the archived test split, component-weighted force MAE was 0.020318933 eV/Å in the driver's reproduction. Averaging the per-frame force MAEs gave 0.02166740 eV/Å because test frame sizes vary. Compare the archived stress value to the reproduction JSON fields prefixed with `archived_stress_`. The unprefixed stress fields use six components.

The constant follows `constant_predictor_mae` in `benchmarks/compare_mattersim_scratch.py`. The archived `mattersim.json` reports 0.11020010652140942 eV/atom. The driver measured 0.103190 eV/atom. Its fitting convention is INCONCLUSIVE. The reproduction tool records the training constant, each split's mean E/N, and the error from centering on that split's own mean. The last quantity uses evaluation labels for fitting and serves only to diagnose the discrepancy. Matching a rounded value alone cannot establish what the driver computed.
