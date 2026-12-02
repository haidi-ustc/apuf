# Label convention audit

Overall status **declaration_only**.

Groups vote with n ≥ 30, volume span/mean ≥ 1%, and |r| ≥ 0.9. Insufficient groups abstain.


## Li.xyz

**declaration_only** · 7509 complete frames · SHA-256 `26b790601a03dc28a8ff6c334ee0546746519714dbaa11c0b85d15c08ecb1f12`

Declaration `li-dataset-label-conventions-v2` · SHA-256 `10b62a45a21a053c0ec05075af34d5ef479639c2c23004754359444485cbb0a7`

- **stress.sign** · resolved · declared `tensile_positive` · measured votes=[{"composition": {"Li": 32}, "frames": 2652, "slope": 0.6628541154500621, "correlation": 0.9093171663671948, "measured": "tensile_positive"}], abstaining_groups=3. Eligible calibrated hydrostatic votes agree with the source declaration
- **stress.unit** · resolved · declared `eV/A^3` · measured votes=[{"composition": {"Li": 32}, "frames": 2652, "slope": 0.6628541154500621, "correlation": 0.9093171663671948, "measured": "eV/A^3"}], abstaining_groups=3. Eligible calibrated hydrostatic votes agree with the source declaration
- **energy.normalization** · resolved · declared `total` · measured finite_frames=7509, frames=7509, raw_energy=[-60.996, -3.8513], n=7509, raw_divided_by_n=[-1.9061, -0.24071], n=7509, per_atom_eV=[-1.9061, -0.24071], n=7509, reference_frames=0, total_in_range=0, per_atom_in_range=0, declared_normalization_out_of_range=0, decisive_reference_frames=0, eligible_normalization_votes=["total"]. E/N magnitude or competing total and per-atom slopes corroborate the normalization
- **energy.unit** · resolved · declared `eV` · measured finite_frames=7509, frames=7509, raw_energy=[-60.996, -3.8513], n=7509, raw_divided_by_n=[-1.9061, -0.24071], n=7509, per_atom_eV=[-1.9061, -0.24071], n=7509, reference_frames=0, total_in_range=0, per_atom_in_range=0, declared_normalization_out_of_range=0, decisive_reference_frames=0, compatible_stress_scale_votes=1, curvature_evidence=[{"composition": {"Li": 32}, "slope": 0.6628541154500621, "alternate_normalization_slope": 0.02071419110781444}], corroborating_corrected_normalization_groups=0, alternate_unit_measurements=[]. Relative to the declared stress and length units, an eligible E(V) slope identifies the energy scale.
- **force.unit** · declaration_only · declared `eV/A` · measured shape_N_by_3_frames=7509, finite_magnitude_frames=7509, reader_agrees_frames=7509, max_norm_raw=3.172888391631354, max_norm_eV_per_A_under_declaration=3.172888391631354. Stored and ASE force magnitudes come from the same numbers. The absolute unit has no independent calibration.
- **force.atom_order** · unverifiable · declared `stored_atom_rows` · measured frames=7509, reader_agrees_frames=7509, matching_independent_id_frames=0, identity_mismatch_frames=0. Force readback and atom properties alone cannot identify the upstream force assignment
- **stress.layout** · declaration_only · declared `symmetric_3x3` · measured stored_widths={"9": 7509}, symmetric_matrices=7509, ase_matches=7509, compared_independent_six_vectors=0, six_vector_conflicts=0, max_abs_asymmetry=0.0, max_abs_ase_packing_error=0.0. Symmetry and raw/ASE agreement are representation checks; no independent axis-distinguishing six-vector corroborates every stored layout.
- **stress.shear_factor** · declaration_only · declared `1` · measured compared_frames=0, distinguishable_nonzero_frames=0, disagreeing_frames=0, independent_six_vectors=0, max_abs_error_by_factor={"1": null, "2": null}. A distinguishable independent six-vector is absent. ASE packs the same stored components and cannot test their physical shear scale.
- **cell.handedness** · resolved · declared `None` · measured handedness="right", determinant=[134.44, 879.56], n=7509, positive=7509, negative=0, zero=0, ase_determinants=[134.44, 879.56], n=7509, ase_determinant_matches=7509. Handedness is directly observable from the signed determinants

### Composition groups

- {'Li': 32} · agree · n=2652, volume span/mean=104.049%, r=0.90932, slope=0.66285 · unit discriminator eV/A^3 · fitted slope deviation from declared scale -33.71%
- {'Li': 16} · abstain · n=4774, volume span/mean=189.960%, r=0.83024, slope=0.70144 · unit discriminator eV/A^3 · fitted slope deviation from declared scale -29.86% · absolute fit correlation below 0.9 or unavailable · inherited from [{'Li': 32}]
- {'Li': 12} · abstain · n=72, volume span/mean=39.917%, r=0.21859, slope=2.1823 · unit discriminator eV/A^3 · fitted slope deviation from declared scale +118.23% · absolute fit correlation below 0.9 or unavailable · inherited from [{'Li': 32}]
- {'Li': 8} · abstain · n=11, volume span/mean=31.501%, r=-0.58058, slope=-0.095184 · unit discriminator eV/A^3 · fitted slope deviation from declared scale -109.52% · fewer than 30 usable frames, absolute fit correlation below 0.9 or unavailable · inherited from [{'Li': 32}]
