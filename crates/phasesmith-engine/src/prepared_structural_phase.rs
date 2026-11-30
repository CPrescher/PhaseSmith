//! Owned structural-phase preparation for application-neutral callers.

use crate::structural_pattern::StructuralPreparationCache;

use phasesmith_core::{
    ConstantWavelengthInstrument, CwContributionsView, FcjGeometry, SupportPolicy,
};
use phasesmith_crystallography::{
    IntegratedIntensityCorrectionModel, PreparedElectronScattering, PreparedNeutronScattering,
    PreparedXrayScattering, SpaceGroup, UnitCell,
};
use phasesmith_execution::ExecutionContext;

use crate::structural_pattern::{
    BuiltInScatteringModel, MonochromaticPositionCorrection, StructuralPatternDenseResult,
    StructuralPatternError, StructuralPatternInputView, StructuralPatternJvpResult,
    StructuralPatternResult, StructuralPatternVjpResult,
    calculate_structural_pattern_dense_with_context, calculate_structural_pattern_jvp_with_context,
    calculate_structural_pattern_selected_with_context,
    calculate_structural_pattern_vjp_with_context, calculate_structural_pattern_with_context,
};

/// Owned crystallographic and scattering data for one structural phase.
#[derive(Clone, Debug, PartialEq)]
pub struct StructuralPhaseDefinition {
    /// Direct unit cell.
    pub cell: UnitCell,
    /// Validated exact symmetry group.
    pub space_group: SpaceGroup,
    /// Canonical Miller indices.
    pub hkl: Vec<[i32; 3]>,
    /// Powder multiplicity for every reflection.
    pub multiplicity: Vec<usize>,
    /// Asymmetric-unit fractional coordinates.
    pub fractional_xyz: Vec<[f64; 3]>,
    /// Asymmetric-site occupancies.
    pub occupancy: Vec<f64>,
    /// Asymmetric-site isotropic displacement in square ångströms.
    pub u_iso_angstrom2: Vec<f64>,
    /// True for asymmetric sites described by fixed CIF U tensors.
    pub anisotropic_mask: Vec<bool>,
    /// CIF U tensors in component order `11,22,33,23,13,12`.
    pub u_aniso_cif_angstrom2: Vec<[f64; 6]>,
    /// Exact built-in scattering-table key for every asymmetric site.
    pub scattering_species: Vec<String>,
    /// Fixed real X-ray dispersion offset for every site, or empty when absent.
    pub scattering_real_offset: Vec<f64>,
    /// Fixed imaginary X-ray dispersion offset for every site, or empty when absent.
    pub scattering_imag_offset: Vec<f64>,
    /// Structural phase scale.
    pub scale: f64,
    /// Fixed symmetry-expansion deduplication tolerance.
    pub coordinate_tolerance: f64,
    /// Built-in native scattering selection.
    pub scattering_model: BuiltInScatteringModel,
    /// Integrated-intensity correction selection.
    pub correction_model: IntegratedIntensityCorrectionModel,
}

impl StructuralPhaseDefinition {
    /// Validate owned reflection, site, scattering, and offset data.
    ///
    /// # Errors
    ///
    /// Returns [`StructuralPatternError`] when array shapes disagree, offsets
    /// are invalid, or a built-in scattering-table key is unknown.
    pub fn validate(&self) -> Result<(), StructuralPatternError> {
        validate_definition(self)
    }
}

/// Borrowed experiment and sample-physics data for evaluating a prepared phase.
#[derive(Clone, Copy, Debug)]
pub struct PreparedStructuralPatternInputView<'a> {
    /// Sorted pattern grid in degrees `2theta`.
    pub x_deg: &'a [f64],
    /// Monochromatic constant-wavelength instrument parameters.
    pub instrument: ConstantWavelengthInstrument,
    /// Optional Finger--Cox--Jephcoat axial-divergence geometry.
    pub axial_geometry: Option<FcjGeometry>,
    /// Explicit zero/sample-displacement position correction.
    pub position_correction: MonochromaticPositionCorrection,
    /// Vectorized sample-physics contribution batch.
    pub contributions: CwContributionsView<'a>,
    /// Exact finite profile-support policy.
    pub support: SupportPolicy,
    /// Explicit CW profile accuracy controls.
    pub profile_accuracy: phasesmith_core::ProfileAccuracy,
    /// Whether calculation includes axial derivative rows; omitted rows are zero.
    pub calculate_axial_derivatives: bool,
}

/// Reusable, application-neutral structural phase with an owned worker budget.
#[derive(Clone)]
pub struct PreparedStructuralPhase {
    definition: StructuralPhaseDefinition,
    execution: ExecutionContext,
}

impl PreparedStructuralPhase {
    /// Validate and take ownership of one structural phase.
    ///
    /// # Errors
    ///
    /// Returns [`StructuralPatternError`] when reflection/site arrays disagree,
    /// fixed offsets are invalid, or a scattering-table key is unknown.
    pub fn new(
        definition: StructuralPhaseDefinition,
        execution: ExecutionContext,
    ) -> Result<Self, StructuralPatternError> {
        definition.validate()?;
        Ok(Self {
            definition,
            execution,
        })
    }

    /// Return the number of prepared reflections.
    #[must_use]
    pub fn reflection_count(&self) -> usize {
        self.definition.hkl.len()
    }

    /// Return the structural parameter count in the native derivative layout.
    #[must_use]
    pub fn structural_parameter_count(&self) -> usize {
        6 + 5 * self.definition.fractional_xyz.len() + 1
    }

    /// Return the exact worker budget owned by this prepared phase.
    #[must_use]
    pub fn execution_threads(&self) -> usize {
        self.execution.threads()
    }

    /// Borrow the validated owned structural definition.
    #[must_use]
    pub const fn definition(&self) -> &StructuralPhaseDefinition {
        &self.definition
    }

    /// Calculate values for the prepared phase.
    ///
    /// # Errors
    ///
    /// Returns [`StructuralPatternError`] for invalid dynamic or structural
    /// inputs.
    pub fn calculate(
        &self,
        input: &PreparedStructuralPatternInputView<'_>,
    ) -> Result<StructuralPatternResult, StructuralPatternError> {
        self.with_input(input, calculate_structural_pattern_with_context)
    }

    /// Calculate values and a dense structural-pattern linearization.
    ///
    /// # Errors
    ///
    /// Returns [`StructuralPatternError`] for invalid dynamic or structural
    /// inputs.
    pub fn linearize(
        &self,
        input: &PreparedStructuralPatternInputView<'_>,
    ) -> Result<StructuralPatternDenseResult, StructuralPatternError> {
        self.with_input(input, calculate_structural_pattern_dense_with_context)
    }

    /// Linearize selected native rows; omitted structural rows are zero.
    /// Axial derivatives follow the input's explicit calculation flag.
    /// # Errors
    /// Returns an error for invalid inputs or mask dimensions.
    pub fn linearize_selected(
        &self,
        input: &PreparedStructuralPatternInputView<'_>,
        selected: &[bool],
        cache: Option<&StructuralPreparationCache>,
    ) -> Result<StructuralPatternDenseResult, StructuralPatternError> {
        self.with_input(input, |cell, group, input, execution| {
            calculate_structural_pattern_selected_with_context(
                cell,
                group,
                input,
                execution,
                Some(selected),
                cache,
            )
        })
    }

    /// Calculate values and a structural forward derivative product.
    ///
    /// # Errors
    ///
    /// Returns [`StructuralPatternError`] for invalid inputs or tangent shape.
    pub fn jvp(
        &self,
        input: &PreparedStructuralPatternInputView<'_>,
        tangent: &[f64],
    ) -> Result<StructuralPatternJvpResult, StructuralPatternError> {
        self.with_input(input, |cell, group, structural_input, execution| {
            calculate_structural_pattern_jvp_with_context(
                cell,
                group,
                structural_input,
                tangent,
                execution,
            )
        })
    }

    /// Calculate values and a pattern-Jacobian transpose product.
    ///
    /// # Errors
    ///
    /// Returns [`StructuralPatternError`] for invalid inputs or sample weights.
    pub fn vjp(
        &self,
        input: &PreparedStructuralPatternInputView<'_>,
        sample_weights: &[f64],
    ) -> Result<StructuralPatternVjpResult, StructuralPatternError> {
        self.with_input(input, |cell, group, structural_input, execution| {
            calculate_structural_pattern_vjp_with_context(
                cell,
                group,
                structural_input,
                sample_weights,
                execution,
            )
        })
    }

    fn with_input<R>(
        &self,
        input: &PreparedStructuralPatternInputView<'_>,
        operation: impl FnOnce(
            UnitCell,
            &SpaceGroup,
            &StructuralPatternInputView<'_>,
            &ExecutionContext,
        ) -> Result<R, StructuralPatternError>,
    ) -> Result<R, StructuralPatternError> {
        let definition = &self.definition;
        let species = definition
            .scattering_species
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>();
        let structural_input = StructuralPatternInputView {
            x_deg: input.x_deg,
            hkl: &definition.hkl,
            multiplicity: &definition.multiplicity,
            fractional_xyz: &definition.fractional_xyz,
            occupancy: &definition.occupancy,
            u_iso_angstrom2: &definition.u_iso_angstrom2,
            anisotropic_mask: &definition.anisotropic_mask,
            u_aniso_cif_angstrom2: &definition.u_aniso_cif_angstrom2,
            scattering_species: &species,
            scattering_real_offset: &definition.scattering_real_offset,
            scattering_imag_offset: &definition.scattering_imag_offset,
            scale: definition.scale,
            coordinate_tolerance: definition.coordinate_tolerance,
            instrument: input.instrument,
            axial_geometry: input.axial_geometry,
            position_correction: input.position_correction,
            correction_model: correction_for_wavelength(
                definition.correction_model,
                input.instrument.wavelength_angstrom,
            ),
            scattering_model: definition.scattering_model,
            contributions: input.contributions,
            support: input.support,
            profile_accuracy: input.profile_accuracy,
            calculate_axial_derivatives: input.calculate_axial_derivatives,
        };
        operation(
            definition.cell,
            &definition.space_group,
            &structural_input,
            &self.execution,
        )
    }
}

fn validate_definition(
    definition: &StructuralPhaseDefinition,
) -> Result<(), StructuralPatternError> {
    definition
        .cell
        .geometry()
        .map(|_| ())
        .map_err(StructuralPatternError::InvalidCell)?;
    if definition.hkl.len() != definition.multiplicity.len() {
        return Err(StructuralPatternError::ReflectionLengthMismatch);
    }
    let site_count = definition.fractional_xyz.len();
    if site_count != definition.occupancy.len()
        || site_count != definition.u_iso_angstrom2.len()
        || site_count != definition.anisotropic_mask.len()
        || site_count != definition.u_aniso_cif_angstrom2.len()
        || site_count != definition.scattering_species.len()
        || (!definition.scattering_real_offset.is_empty()
            && site_count != definition.scattering_real_offset.len())
        || (!definition.scattering_imag_offset.is_empty()
            && site_count != definition.scattering_imag_offset.len())
        || definition.scattering_real_offset.is_empty()
            != definition.scattering_imag_offset.is_empty()
    {
        return Err(StructuralPatternError::SiteLengthMismatch);
    }
    if definition
        .scattering_real_offset
        .iter()
        .chain(&definition.scattering_imag_offset)
        .any(|value| !value.is_finite())
    {
        return Err(StructuralPatternError::NonFiniteScatteringOffset);
    }
    match definition.scattering_model {
        BuiltInScatteringModel::XrayNonResonant => {
            PreparedXrayScattering::new(definition.scattering_species.iter().map(String::as_str))
                .map(|_| ())
        }
        BuiltInScatteringModel::NeutronNuclear => {
            PreparedNeutronScattering::new(definition.scattering_species.iter().map(String::as_str))
                .map(|_| ())
        }
        BuiltInScatteringModel::ElectronElastic => PreparedElectronScattering::new(
            definition.scattering_species.iter().map(String::as_str),
        )
        .map(|_| ()),
    }
    .map_err(StructuralPatternError::Scattering)
}

fn correction_for_wavelength(
    correction: IntegratedIntensityCorrectionModel,
    wavelength_angstrom: f64,
) -> IntegratedIntensityCorrectionModel {
    match correction {
        IntegratedIntensityCorrectionModel::Neutral => IntegratedIntensityCorrectionModel::Neutral,
        IntegratedIntensityCorrectionModel::BraggBrentanoUnpolarizedLp { .. } => {
            IntegratedIntensityCorrectionModel::BraggBrentanoUnpolarizedLp {
                wavelength_angstrom,
            }
        }
        IntegratedIntensityCorrectionModel::BraggBrentanoPolarizedLp { polarization, .. } => {
            IntegratedIntensityCorrectionModel::BraggBrentanoPolarizedLp {
                wavelength_angstrom,
                polarization,
            }
        }
        IntegratedIntensityCorrectionModel::ConstantWavelengthNeutronLorentz { .. } => {
            IntegratedIntensityCorrectionModel::ConstantWavelengthNeutronLorentz {
                wavelength_angstrom,
            }
        }
        IntegratedIntensityCorrectionModel::TimeOfFlightNeutronLorentz { two_theta_deg } => {
            IntegratedIntensityCorrectionModel::TimeOfFlightNeutronLorentz { two_theta_deg }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use phasesmith_crystallography::SymmetryOperation;

    fn definition() -> StructuralPhaseDefinition {
        StructuralPhaseDefinition {
            cell: UnitCell {
                a_angstrom: 5.0,
                b_angstrom: 5.0,
                c_angstrom: 5.0,
                alpha_deg: 90.0,
                beta_deg: 90.0,
                gamma_deg: 90.0,
            },
            space_group: SpaceGroup::new(vec![SymmetryOperation::identity()]).expect("P1"),
            hkl: vec![[1, 0, 0]],
            multiplicity: vec![2],
            fractional_xyz: vec![[0.0, 0.0, 0.0]],
            occupancy: vec![1.0],
            u_iso_angstrom2: vec![0.01],
            anisotropic_mask: vec![false],
            u_aniso_cif_angstrom2: vec![[0.0; 6]],
            scattering_species: vec!["Si".to_owned()],
            scattering_real_offset: Vec::new(),
            scattering_imag_offset: Vec::new(),
            scale: 1.0,
            coordinate_tolerance: 1.0e-10,
            scattering_model: BuiltInScatteringModel::XrayNonResonant,
            correction_model: IntegratedIntensityCorrectionModel::Neutral,
        }
    }

    #[test]
    fn selected_rows_and_cached_tables_match_full_fused_values() {
        use phasesmith_core::OwnedCwContributions;
        let cache = StructuralPreparationCache::default();
        let x = (0..4001)
            .map(|i| 10.0 + f64::from(i) * 0.02)
            .collect::<Vec<_>>();
        let contributions = OwnedCwContributions::neutral(1);
        for variant in 0..8 {
            let mut definition = definition();
            definition.fractional_xyz.push([0.21, 0.17, 0.33]);
            definition.occupancy.push(0.6);
            definition.u_iso_angstrom2.push(0.02);
            definition.anisotropic_mask.push(false);
            definition.u_aniso_cif_angstrom2.push([0.0; 6]);
            definition.scattering_species.push("O".to_owned());
            // Exercise keys that must invalidate tables and changes that may reuse them.
            definition.cell.a_angstrom += 0.01 * f64::from(variant % 2);
            definition.fractional_xyz[0][0] = 0.013 * f64::from(variant);
            definition.u_iso_angstrom2[0] += 0.001 * f64::from(variant);
            definition.scale = 0.7 + 0.1 * f64::from(variant);
            definition.scattering_real_offset = vec![0.1 * f64::from(variant % 3), 0.04];
            definition.scattering_imag_offset = vec![0.03, 0.02];
            let phase = PreparedStructuralPhase::new(definition, ExecutionContext::serial())
                .expect("phase");
            let input = PreparedStructuralPatternInputView {
                x_deg: &x,
                instrument: ConstantWavelengthInstrument {
                    wavelength_angstrom: 1.5406 + 0.001 * f64::from(variant % 2),
                    u_deg2: 0.002,
                    v_deg2: 0.0,
                    w_deg2: 0.003,
                    x_deg: 0.002,
                    y_deg: 0.004,
                },
                axial_geometry: Some(FcjGeometry {
                    sample_over_radius: 0.002,
                    detector_over_radius: 0.001,
                }),
                position_correction: MonochromaticPositionCorrection {
                    zero_shift_deg: 0.001 * f64::from(variant),
                    bragg_brentano_mm: None,
                    debye_scherrer_micrometre: None,
                },
                contributions: contributions.as_view(),
                support: SupportPolicy::FwhmMultiple(30.0),
                profile_accuracy: phasesmith_core::ProfileAccuracy::default(),
                calculate_axial_derivatives: true,
            };
            let full = phase.linearize(&input).expect("full");
            let fixed_input = PreparedStructuralPatternInputView {
                calculate_axial_derivatives: false,
                ..input
            };
            let fixed = phase
                .linearize(&fixed_input)
                .expect("explicit axial opt-out");
            assert_ne!(full.result.accumulation, fixed.result.accumulation);
            for mask in [
                vec![false; 17],
                vec![true; 17],
                (0..17).map(|i| i % 2 == 0).collect(),
            ] {
                let selected = phase
                    .linearize_selected(&input, &mask, Some(&cache))
                    .expect("selected");
                let uncached = phase
                    .linearize_selected(&input, &mask, None)
                    .expect("uncached");
                assert_eq!(selected, uncached);
                assert_eq!(selected.result.accumulation, full.result.accumulation);
                let fixed_selected = phase
                    .linearize_selected(&fixed_input, &mask, Some(&cache))
                    .expect("selected axial opt-out");
                assert_eq!(
                    fixed_selected.result.accumulation,
                    fixed.result.accumulation
                );
                for (parameter, active) in mask.iter().enumerate() {
                    for sample in 0..x.len() {
                        let expected = if *active {
                            full.d_y[parameter * x.len() + sample]
                        } else {
                            0.0
                        };
                        assert_eq!(
                            selected.d_y[parameter * x.len() + sample].to_bits(),
                            expected.to_bits()
                        );
                    }
                }
            }
            assert!(
                phase
                    .linearize_selected(&input, &[true], Some(&cache))
                    .is_err()
            );
        }
    }

    #[test]
    fn prepared_phase_owns_validated_data_and_execution() {
        let phase = PreparedStructuralPhase::new(
            definition(),
            ExecutionContext::new(2).expect("execution context"),
        )
        .expect("prepared phase");
        assert_eq!(phase.reflection_count(), 1);
        assert_eq!(phase.structural_parameter_count(), 12);
        assert_eq!(phase.execution_threads(), 2);
    }

    #[test]
    fn prepared_phase_rejects_inconsistent_owned_shapes() {
        let mut invalid_reflections = definition();
        invalid_reflections.multiplicity.clear();
        assert!(matches!(
            PreparedStructuralPhase::new(invalid_reflections, ExecutionContext::serial()),
            Err(StructuralPatternError::ReflectionLengthMismatch)
        ));

        let mut invalid_sites = definition();
        invalid_sites.occupancy.clear();
        assert!(matches!(
            PreparedStructuralPhase::new(invalid_sites, ExecutionContext::serial()),
            Err(StructuralPatternError::SiteLengthMismatch)
        ));
    }

    #[test]
    fn prepared_phase_rejects_unknown_scattering_species() {
        let mut invalid = definition();
        invalid.scattering_species[0] = "not-an-element".to_owned();
        assert!(matches!(
            PreparedStructuralPhase::new(invalid, ExecutionContext::serial()),
            Err(StructuralPatternError::Scattering(_))
        ));
    }

    #[test]
    fn dynamic_wavelength_replaces_the_stored_correction_wavelength() {
        let correction = correction_for_wavelength(
            IntegratedIntensityCorrectionModel::BraggBrentanoPolarizedLp {
                wavelength_angstrom: 0.5,
                polarization: 0.7,
            },
            1.5406,
        );
        assert_eq!(
            correction,
            IntegratedIntensityCorrectionModel::BraggBrentanoPolarizedLp {
                wavelength_angstrom: 1.5406,
                polarization: 0.7,
            }
        );
    }

    #[test]
    fn electron_elastic_phase_evaluates_and_rejects_dispersion_offsets() {
        use phasesmith_core::{OwnedCwContributions, ProfileAccuracy};
        let mut electron_def = definition();
        electron_def.scattering_model = BuiltInScatteringModel::ElectronElastic;
        let phase =
            PreparedStructuralPhase::new(electron_def.clone(), ExecutionContext::serial()).unwrap();
        let x = vec![0.25, 0.28, 0.30, 0.32];
        let contributions = OwnedCwContributions::neutral(1);
        let input = PreparedStructuralPatternInputView {
            x_deg: &x,
            instrument: ConstantWavelengthInstrument {
                wavelength_angstrom: 0.0251,
                u_deg2: 1.0e-4,
                v_deg2: 0.0,
                w_deg2: 1.0e-4,
                x_deg: 0.0,
                y_deg: 1.0e-3,
            },
            axial_geometry: None,
            position_correction: MonochromaticPositionCorrection {
                zero_shift_deg: 0.0,
                bragg_brentano_mm: None,
                debye_scherrer_micrometre: None,
            },
            contributions: contributions.as_view(),
            support: SupportPolicy::FwhmMultiple(30.0),
            profile_accuracy: ProfileAccuracy::default(),
            calculate_axial_derivatives: false,
        };
        let dense = phase.linearize(&input).unwrap();
        assert!(dense.result.structure_factors.f_squared[0] > 0.0);

        let mut with_offsets = electron_def;
        with_offsets.scattering_real_offset = vec![0.1];
        with_offsets.scattering_imag_offset = vec![0.0];
        let phase_with_offsets =
            PreparedStructuralPhase::new(with_offsets, ExecutionContext::serial()).unwrap();
        assert!(matches!(
            phase_with_offsets.linearize(&input),
            Err(StructuralPatternError::UnsupportedScatteringOffset)
        ));
    }
}
