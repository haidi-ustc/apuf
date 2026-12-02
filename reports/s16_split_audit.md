# Label convention audit

Overall status **declaration_only**.

Groups vote with n ≥ 30, volume span/mean ≥ 1%, and |r| ≥ 0.9. Insufficient groups abstain.


## test.extxyz

**declaration_only** · 751 complete frames · SHA-256 `79a3261fc3151f210e106bb498b0225b12c1e82a91e34fbd571008afbadeb832`

Declaration `li-dataset-label-conventions-v2` · SHA-256 `10b62a45a21a053c0ec05075af34d5ef479639c2c23004754359444485cbb0a7`

Split membership verified by source and split SHA-256 in reports/v072_provenance.json.

- **stress.sign** · resolved · declared `tensile_positive` · measured votes=[{"composition": {"Li": 16}, "frames": 668, "slope": 1.0413025382848378, "correlation": 0.9694493238797547, "measured": "tensile_positive"}], abstaining_groups=2. Eligible calibrated hydrostatic votes agree with the source declaration
- **stress.unit** · resolved · declared `eV/A^3` · measured votes=[{"composition": {"Li": 16}, "frames": 668, "slope": 1.0413025382848378, "correlation": 0.9694493238797547, "measured": "eV/A^3"}], abstaining_groups=2. Eligible calibrated hydrostatic votes agree with the source declaration
- **energy.normalization** · resolved · declared `total` · measured finite_frames=751, frames=751, raw_energy=[-30.42, -12.305], n=751, raw_divided_by_n=[-1.9013, -1.527], n=751, per_atom_eV=[-1.9013, -1.527], n=751, reference_frames=0, total_in_range=0, per_atom_in_range=0, declared_normalization_out_of_range=0, decisive_reference_frames=0, eligible_normalization_votes=["total"]. E/N magnitude or competing total and per-atom slopes corroborate the normalization
- **energy.unit** · resolved · declared `eV` · measured finite_frames=751, frames=751, raw_energy=[-30.42, -12.305], n=751, raw_divided_by_n=[-1.9013, -1.527], n=751, per_atom_eV=[-1.9013, -1.527], n=751, reference_frames=0, total_in_range=0, per_atom_in_range=0, declared_normalization_out_of_range=0, decisive_reference_frames=0, compatible_stress_scale_votes=1, curvature_evidence=[{"composition": {"Li": 16}, "slope": 1.0413025382848378, "alternate_normalization_slope": 0.06508140864280236}], corroborating_corrected_normalization_groups=0, alternate_unit_measurements=[]. Relative to the declared stress and length units, an eligible E(V) slope identifies the energy scale.
- **force.unit** · declaration_only · declared `eV/A` · measured shape_N_by_3_frames=751, finite_magnitude_frames=751, reader_agrees_frames=751, max_norm_raw=2.4010654982040784, max_norm_eV_per_A_under_declaration=2.4010654982040784. Stored and ASE force magnitudes come from the same numbers. The absolute unit has no independent calibration.
- **force.atom_order** · unverifiable · declared `stored_atom_rows` · measured frames=751, reader_agrees_frames=751, matching_independent_id_frames=0, identity_mismatch_frames=0. Force readback and atom properties alone cannot identify the upstream force assignment
- **stress.layout** · declaration_only · declared `symmetric_3x3` · measured stored_widths={"9": 751}, symmetric_matrices=751, ase_matches=751, compared_independent_six_vectors=0, six_vector_conflicts=0, max_abs_asymmetry=0.0, max_abs_ase_packing_error=0.0. Symmetry and raw/ASE agreement are representation checks; no independent axis-distinguishing six-vector corroborates every stored layout.
- **stress.shear_factor** · declaration_only · declared `1` · measured compared_frames=0, distinguishable_nonzero_frames=0, disagreeing_frames=0, independent_six_vectors=0, max_abs_error_by_factor={"1": null, "2": null}. A distinguishable independent six-vector is absent. ASE packs the same stored components and cannot test their physical shear scale.
- **cell.handedness** · resolved · declared `None` · measured handedness="right", determinant=[183.68, 472.99], n=751, positive=751, negative=0, zero=0, ase_determinants=[183.68, 472.99], n=751, ase_determinant_matches=751. Handedness is directly observable from the signed determinants

### Composition groups

- {'Li': 16} · agree · n=668, volume span/mean=50.789%, r=0.96945, slope=1.0413 · unit discriminator eV/A^3 · fitted slope deviation from declared scale +4.13%
- {'Li': 12} · abstain · n=72, volume span/mean=39.917%, r=0.21859, slope=2.1823 · unit discriminator eV/A^3 · fitted slope deviation from declared scale +118.23% · absolute fit correlation below 0.9 or unavailable · inherited from [{'Li': 16}]
- {'Li': 8} · abstain · n=11, volume span/mean=31.501%, r=-0.58058, slope=-0.095184 · unit discriminator eV/A^3 · fitted slope deviation from declared scale -109.52% · fewer than 30 usable frames, absolute fit correlation below 0.9 or unavailable · inherited from [{'Li': 16}]

## train.extxyz

**declaration_only** · 6007 complete frames · SHA-256 `47290ef2edb891b032b663f90505602b87a5304a391d49f6bb2e0b2cd81edbf3`

Declaration `li-dataset-label-conventions-v2` · SHA-256 `10b62a45a21a053c0ec05075af34d5ef479639c2c23004754359444485cbb0a7`

Split membership verified by source and split SHA-256 in reports/v072_provenance.json.

- **stress.sign** · resolved · declared `tensile_positive` · measured votes=[{"composition": {"Li": 32}, "frames": 2652, "slope": 0.6628541154500621, "correlation": 0.9093171663671948, "measured": "tensile_positive"}], abstaining_groups=1. Eligible calibrated hydrostatic votes agree with the source declaration
- **stress.unit** · resolved · declared `eV/A^3` · measured votes=[{"composition": {"Li": 32}, "frames": 2652, "slope": 0.6628541154500621, "correlation": 0.9093171663671948, "measured": "eV/A^3"}], abstaining_groups=1. Eligible calibrated hydrostatic votes agree with the source declaration
- **energy.normalization** · resolved · declared `total` · measured finite_frames=6007, frames=6007, raw_energy=[-60.996, -3.8513], n=6007, raw_divided_by_n=[-1.9061, -0.24071], n=6007, per_atom_eV=[-1.9061, -0.24071], n=6007, reference_frames=0, total_in_range=0, per_atom_in_range=0, declared_normalization_out_of_range=0, decisive_reference_frames=0, eligible_normalization_votes=["total"]. E/N magnitude or competing total and per-atom slopes corroborate the normalization
- **energy.unit** · resolved · declared `eV` · measured finite_frames=6007, frames=6007, raw_energy=[-60.996, -3.8513], n=6007, raw_divided_by_n=[-1.9061, -0.24071], n=6007, per_atom_eV=[-1.9061, -0.24071], n=6007, reference_frames=0, total_in_range=0, per_atom_in_range=0, declared_normalization_out_of_range=0, decisive_reference_frames=0, compatible_stress_scale_votes=1, curvature_evidence=[{"composition": {"Li": 32}, "slope": 0.6628541154500621, "alternate_normalization_slope": 0.02071419110781444}], corroborating_corrected_normalization_groups=0, alternate_unit_measurements=[]. Relative to the declared stress and length units, an eligible E(V) slope identifies the energy scale.
- **force.unit** · declaration_only · declared `eV/A` · measured shape_N_by_3_frames=6007, finite_magnitude_frames=6007, reader_agrees_frames=6007, max_norm_raw=3.172888391631354, max_norm_eV_per_A_under_declaration=3.172888391631354. Stored and ASE force magnitudes come from the same numbers. The absolute unit has no independent calibration.
- **force.atom_order** · unverifiable · declared `stored_atom_rows` · measured frames=6007, reader_agrees_frames=6007, matching_independent_id_frames=0, identity_mismatch_frames=0. Force readback and atom properties alone cannot identify the upstream force assignment
- **stress.layout** · declaration_only · declared `symmetric_3x3` · measured stored_widths={"9": 6007}, symmetric_matrices=6007, ase_matches=6007, compared_independent_six_vectors=0, six_vector_conflicts=0, max_abs_asymmetry=0.0, max_abs_ase_packing_error=0.0. Symmetry and raw/ASE agreement are representation checks; no independent axis-distinguishing six-vector corroborates every stored layout.
- **stress.shear_factor** · declaration_only · declared `1` · measured compared_frames=0, distinguishable_nonzero_frames=0, disagreeing_frames=0, independent_six_vectors=0, max_abs_error_by_factor={"1": null, "2": null}. A distinguishable independent six-vector is absent. ASE packs the same stored components and cannot test their physical shear scale.
- **cell.handedness** · resolved · declared `None` · measured handedness="right", determinant=[134.44, 879.56], n=6007, positive=6007, negative=0, zero=0, ase_determinants=[134.44, 879.56], n=6007, ase_determinant_matches=6007. Handedness is directly observable from the signed determinants

### Composition groups

- {'Li': 32} · agree · n=2652, volume span/mean=104.049%, r=0.90932, slope=0.66285 · unit discriminator eV/A^3 · fitted slope deviation from declared scale -33.71%
- {'Li': 16} · abstain · n=3355, volume span/mean=180.919%, r=0.83554, slope=0.66116 · unit discriminator eV/A^3 · fitted slope deviation from declared scale -33.88% · absolute fit correlation below 0.9 or unavailable · inherited from [{'Li': 32}]

## valid.extxyz

**declaration_only** · 751 complete frames · SHA-256 `dfbcf83510d7f3a7b27e6f97328bee84d19d1135268190f737b0575f666e2b4f`

Declaration `li-dataset-label-conventions-v2` · SHA-256 `10b62a45a21a053c0ec05075af34d5ef479639c2c23004754359444485cbb0a7`

Split membership verified by source and split SHA-256 in reports/v072_provenance.json.

- **stress.sign** · resolved · declared `tensile_positive` · measured votes=[{"composition": {"Li": 16}, "frames": 751, "slope": 1.0009633054772646, "correlation": 0.96496165975867, "measured": "tensile_positive"}], abstaining_groups=0. Eligible calibrated hydrostatic votes agree with the source declaration
- **stress.unit** · resolved · declared `eV/A^3` · measured votes=[{"composition": {"Li": 16}, "frames": 751, "slope": 1.0009633054772646, "correlation": 0.96496165975867, "measured": "eV/A^3"}], abstaining_groups=0. Eligible calibrated hydrostatic votes agree with the source declaration
- **energy.normalization** · resolved · declared `total` · measured finite_frames=751, frames=751, raw_energy=[-30.466, -24.695], n=751, raw_divided_by_n=[-1.9042, -1.5434], n=751, per_atom_eV=[-1.9042, -1.5434], n=751, reference_frames=0, total_in_range=0, per_atom_in_range=0, declared_normalization_out_of_range=0, decisive_reference_frames=0, eligible_normalization_votes=["total"]. E/N magnitude or competing total and per-atom slopes corroborate the normalization
- **energy.unit** · resolved · declared `eV` · measured finite_frames=751, frames=751, raw_energy=[-30.466, -24.695], n=751, raw_divided_by_n=[-1.9042, -1.5434], n=751, per_atom_eV=[-1.9042, -1.5434], n=751, reference_frames=0, total_in_range=0, per_atom_in_range=0, declared_normalization_out_of_range=0, decisive_reference_frames=0, compatible_stress_scale_votes=1, curvature_evidence=[{"composition": {"Li": 16}, "slope": 1.0009633054772646, "alternate_normalization_slope": 0.06256020659232904}], corroborating_corrected_normalization_groups=0, alternate_unit_measurements=[]. Relative to the declared stress and length units, an eligible E(V) slope identifies the energy scale.
- **force.unit** · declaration_only · declared `eV/A` · measured shape_N_by_3_frames=751, finite_magnitude_frames=751, reader_agrees_frames=751, max_norm_raw=0.5233163112086227, max_norm_eV_per_A_under_declaration=0.5233163112086227. Stored and ASE force magnitudes come from the same numbers. The absolute unit has no independent calibration.
- **force.atom_order** · unverifiable · declared `stored_atom_rows` · measured frames=751, reader_agrees_frames=751, matching_independent_id_frames=0, identity_mismatch_frames=0. Force readback and atom properties alone cannot identify the upstream force assignment
- **stress.layout** · declaration_only · declared `symmetric_3x3` · measured stored_widths={"9": 751}, symmetric_matrices=751, ase_matches=751, compared_independent_six_vectors=0, six_vector_conflicts=0, max_abs_asymmetry=0.0, max_abs_ase_packing_error=0.0. Symmetry and raw/ASE agreement are representation checks; no independent axis-distinguishing six-vector corroborates every stored layout.
- **stress.shear_factor** · declaration_only · declared `1` · measured compared_frames=0, distinguishable_nonzero_frames=0, disagreeing_frames=0, independent_six_vectors=0, max_abs_error_by_factor={"1": null, "2": null}. A distinguishable independent six-vector is absent. ASE packs the same stored components and cannot test their physical shear scale.
- **cell.handedness** · resolved · declared `None` · measured handedness="right", determinant=[185.66, 310.61], n=751, positive=751, negative=0, zero=0, ase_determinants=[185.66, 310.61], n=751, ase_determinant_matches=751. Handedness is directly observable from the signed determinants

### Composition groups

- {'Li': 16} · agree · n=751, volume span/mean=49.940%, r=0.96496, slope=1.001 · unit discriminator eV/A^3 · fitted slope deviation from declared scale +0.10%
