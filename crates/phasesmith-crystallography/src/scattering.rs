//! Prepared non-resonant X-ray, coherent neutron, and elastic electron scattering models.

use std::error::Error;
use std::fmt::{Display, Formatter};

#[path = "scattering_data.rs"]
mod scattering_data;

use scattering_data::{ELECTRON_ROWS, NEUTRON_ROWS, XRAY_ROWS};

/// Maximum `sin(theta) / wavelength` supported by the fitted X-ray table.
pub const XRAY_MAX_S_INVERSE_ANGSTROM: f64 = 6.0;

#[cfg(test)]
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
#[cfg(test)]
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

#[derive(Clone, Copy, Debug)]
struct XrayTableRow {
    key: &'static str,
    atomic_number: u8,
    a: [f64; 5],
    b: [f64; 5],
    c: f64,
}

#[derive(Clone, Copy, Debug)]
struct NeutronTableRow {
    key: &'static str,
    atomic_number: u8,
    isotope: Option<u16>,
    b_c_fm: f64,
    uncertainty_fm: Option<f64>,
    energy_dependent: bool,
    derived_alias_of: Option<&'static str>,
}

#[derive(Clone, Copy, Debug)]
struct ElectronTableRow {
    key: &'static str,
    atomic_number: u8,
    a: [f64; 5],
    b: [f64; 5],
}

/// Immutable provenance attached to one generated native table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScatteringTableProvenance {
    /// Human-readable model/table name.
    pub name: &'static str,
    /// Pinned upstream Git commit.
    pub upstream_commit: &'static str,
    /// SHA-256 of the exact parsed upstream source file.
    pub source_sha256: &'static str,
    /// Stable FNV-1a fingerprint over every generated native record.
    pub table_fnv64: u64,
    /// Number of generated records.
    pub row_count: usize,
}

/// Provenance for the Waasmaier--Kirfel X-ray coefficient table.
pub const XRAY_TABLE_PROVENANCE: ScatteringTableProvenance = ScatteringTableProvenance {
    name: "XrayDB Waasmaier-Kirfel",
    upstream_commit: scattering_data::XRAY_SOURCE_COMMIT,
    source_sha256: scattering_data::XRAY_SOURCE_SHA256,
    table_fnv64: scattering_data::XRAY_TABLE_FNV64,
    row_count: 211,
};

/// Provenance for the bound coherent neutron scattering-length table.
pub const NEUTRON_TABLE_PROVENANCE: ScatteringTableProvenance = ScatteringTableProvenance {
    name: "periodictable bound coherent neutron lengths",
    upstream_commit: scattering_data::NEUTRON_SOURCE_COMMIT,
    source_sha256: scattering_data::NEUTRON_SOURCE_SHA256,
    table_fnv64: scattering_data::NEUTRON_TABLE_FNV64,
    row_count: 367,
};

/// Provenance for the Lobato--Van Dyck neutral-atom electron scattering table.
pub const ELECTRON_TABLE_PROVENANCE: ScatteringTableProvenance = ScatteringTableProvenance {
    name: "diffBloch Lobato-Van Dyck",
    upstream_commit: scattering_data::ELECTRON_SOURCE_COMMIT,
    source_sha256: scattering_data::ELECTRON_SOURCE_SHA256,
    table_fnv64: scattering_data::ELECTRON_TABLE_FNV64,
    row_count: 103,
};

/// Amplitude units used by a scattering batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScatteringAmplitudeUnit {
    /// Electron units for non-resonant X-ray `f0`.
    Electrons,
    /// Femtometres for bound coherent neutron nuclear scattering.
    Femtometres,
    /// Ångströms for elastic electron scattering amplitudes `f_e`.
    Angstroms,
}

/// Reflection-major amplitudes and `s` derivatives.
#[derive(Clone, Debug, PartialEq)]
pub struct ScatteringBatch {
    /// Real amplitudes, shape `(reflection_count, site_count)` when flattened.
    pub real: Vec<f64>,
    /// Imaginary amplitudes, currently zero for built-in baseline models.
    pub imag: Vec<f64>,
    /// Derivative of the real amplitude with respect to `s`.
    pub d_real_d_s: Vec<f64>,
    /// Derivative of the imaginary amplitude with respect to `s`.
    pub d_imag_d_s: Vec<f64>,
    /// Number of reflection rows.
    pub reflection_count: usize,
    /// Number of site/species columns.
    pub site_count: usize,
    /// Physical amplitude unit.
    pub unit: ScatteringAmplitudeUnit,
}

/// Public metadata for one neutron table identity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NeutronSpeciesMetadata {
    /// Stable canonical key such as `Fe` or `H-2`.
    pub key: &'static str,
    /// Atomic number.
    pub atomic_number: u8,
    /// Isotope mass number, or `None` for an elemental identity.
    pub isotope: Option<u16>,
    /// Real bound coherent length in femtometres.
    pub b_c_fm: f64,
    /// Source standard uncertainty in femtometres, when supplied.
    pub uncertainty_fm: Option<f64>,
    /// Whether the source marks the identity as energy dependent.
    pub energy_dependent: bool,
    /// Isotope row inherited by an elemental alias, if applicable.
    pub derived_alias_of: Option<&'static str>,
}

/// Public metadata for one exact X-ray table state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct XraySpeciesMetadata {
    /// Exact Waasmaier--Kirfel source key such as `Fe` or `Fe3+`.
    pub key: &'static str,
    /// Atomic number associated with the electronic state.
    pub atomic_number: u8,
}

/// Public metadata for one neutral-atom Lobato--Van Dyck electron entry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ElectronSpeciesMetadata {
    /// Canonical neutral element symbol such as `Si` or `Au`.
    pub key: &'static str,
    /// Atomic number (`1..=103`).
    pub atomic_number: u8,
    /// Forward rest-mass scattering amplitude `f_e^(0)(0)` in ångströms.
    pub forward_amplitude_angstrom: f64,
}

/// Invalid scattering-model preparation or batch input.
#[derive(Clone, Debug, PartialEq)]
pub enum ScatteringError {
    /// Exact X-ray table state is unavailable.
    UnknownXraySpecies(String),
    /// Exact neutron element/isotope identity is unavailable.
    UnknownNeutronSpecies(String),
    /// Exact neutral-atom electron scattering species is unavailable.
    UnknownElectronSpecies(String),
    /// A constant neutron model was requested for an energy-dependent row.
    EnergyDependentNeutronSpecies(String),
    /// Relativistic mass factor `gamma` is non-finite or less than `1.0`.
    InvalidRelativisticGamma,
    /// An `s` value is non-finite, negative, or beyond the X-ray fit range.
    InvalidScatteringVector,
    /// A reflection-major output allocation would overflow.
    AllocationOverflow,
}

impl Display for ScatteringError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownXraySpecies(key) => {
                write!(formatter, "unknown X-ray scattering species {key:?}")
            }
            Self::UnknownNeutronSpecies(key) => {
                write!(formatter, "unknown neutron scattering species {key:?}")
            }
            Self::UnknownElectronSpecies(key) => {
                write!(formatter, "unknown electron scattering species {key:?}")
            }
            Self::EnergyDependentNeutronSpecies(key) => write!(
                formatter,
                "neutron species {key:?} requires an energy-dependent model"
            ),
            Self::InvalidRelativisticGamma => {
                formatter.write_str("electron relativistic mass factor gamma must be finite and >= 1")
            }
            Self::InvalidScatteringVector => formatter.write_str(
                "scattering vector s must be finite and non-negative, and X-ray s must not exceed 6 inverse angstrom",
            ),
            Self::AllocationOverflow => formatter.write_str("scattering batch allocation overflow"),
        }
    }
}

impl Error for ScatteringError {}

/// Prepared non-resonant Waasmaier--Kirfel species cache.
#[derive(Clone, Debug)]
pub struct PreparedXrayScattering {
    unique_rows: Vec<&'static XrayTableRow>,
    site_to_unique: Vec<usize>,
}

impl PreparedXrayScattering {
    /// Resolve exact source-table labels once for one site batch.
    ///
    /// # Errors
    ///
    /// Returns [`ScatteringError::UnknownXraySpecies`] without a neutral-state
    /// fallback when any requested label is absent.
    pub fn new<I, S>(species: I) -> Result<Self, ScatteringError>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let rows = species
            .into_iter()
            .map(|key| {
                let key = key.as_ref();
                xray_row(key).ok_or_else(|| ScatteringError::UnknownXraySpecies(key.to_owned()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let (unique_rows, site_to_unique) = unique_rows(rows);
        Ok(Self {
            unique_rows,
            site_to_unique,
        })
    }

    /// Number of site columns in every evaluated batch.
    #[must_use]
    pub fn site_count(&self) -> usize {
        self.site_to_unique.len()
    }

    /// Number of distinct table rows evaluated for every reflection.
    #[must_use]
    pub fn unique_species_count(&self) -> usize {
        self.unique_rows.len()
    }

    /// Evaluate amplitudes and analytical `df0/ds` in one reflection/species pass.
    ///
    /// # Errors
    ///
    /// Returns [`ScatteringError`] for invalid `s` or allocation overflow.
    pub fn evaluate(&self, s_inverse_angstrom: &[f64]) -> Result<ScatteringBatch, ScatteringError> {
        if s_inverse_angstrom
            .iter()
            .any(|&s| !s.is_finite() || !(0.0..=XRAY_MAX_S_INVERSE_ANGSTROM).contains(&s))
        {
            return Err(ScatteringError::InvalidScatteringVector);
        }
        let output_count = output_count(s_inverse_angstrom.len(), self.site_count())?;
        let mut result = empty_batch(
            output_count,
            s_inverse_angstrom.len(),
            self.site_count(),
            ScatteringAmplitudeUnit::Electrons,
        )?;
        let mut unique_values = vec![(0.0, 0.0); self.unique_species_count()];
        for (reflection, &s) in s_inverse_angstrom.iter().enumerate() {
            for (index, row) in self.unique_rows.iter().enumerate() {
                unique_values[index] = xray_value_and_derivative(row, s);
            }
            let start = reflection * self.site_count();
            for (site, &unique) in self.site_to_unique.iter().enumerate() {
                (result.real[start + site], result.d_real_d_s[start + site]) =
                    unique_values[unique];
            }
        }
        Ok(result)
    }
}

/// Prepared constant coherent neutron species cache.
#[derive(Clone, Debug)]
pub struct PreparedNeutronScattering {
    unique_rows: Vec<&'static NeutronTableRow>,
    site_to_unique: Vec<usize>,
}

impl PreparedNeutronScattering {
    /// Resolve exact natural/isotope keys and reject energy-dependent rows.
    ///
    /// # Errors
    ///
    /// Returns [`ScatteringError`] for missing or energy-dependent identities.
    pub fn new<I, S>(species: I) -> Result<Self, ScatteringError>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let rows = species
            .into_iter()
            .map(|key| {
                let key = key.as_ref();
                let row = neutron_row(key)
                    .ok_or_else(|| ScatteringError::UnknownNeutronSpecies(key.to_owned()))?;
                if row.energy_dependent {
                    return Err(ScatteringError::EnergyDependentNeutronSpecies(
                        key.to_owned(),
                    ));
                }
                Ok(row)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let (unique_rows, site_to_unique) = unique_rows(rows);
        Ok(Self {
            unique_rows,
            site_to_unique,
        })
    }

    /// Number of site columns in every evaluated batch.
    #[must_use]
    pub fn site_count(&self) -> usize {
        self.site_to_unique.len()
    }

    /// Number of distinct table rows copied for every reflection.
    #[must_use]
    pub fn unique_species_count(&self) -> usize {
        self.unique_rows.len()
    }

    /// Evaluate constant amplitudes and identically zero `df/ds`.
    ///
    /// # Errors
    ///
    /// Returns [`ScatteringError`] for invalid `s` or allocation overflow.
    pub fn evaluate(&self, s_inverse_angstrom: &[f64]) -> Result<ScatteringBatch, ScatteringError> {
        if s_inverse_angstrom
            .iter()
            .any(|&s| !s.is_finite() || s < 0.0)
        {
            return Err(ScatteringError::InvalidScatteringVector);
        }
        let output_count = output_count(s_inverse_angstrom.len(), self.site_count())?;
        let mut result = empty_batch(
            output_count,
            s_inverse_angstrom.len(),
            self.site_count(),
            ScatteringAmplitudeUnit::Femtometres,
        )?;
        for reflection in 0..s_inverse_angstrom.len() {
            let start = reflection * self.site_count();
            for (site, &unique) in self.site_to_unique.iter().enumerate() {
                result.real[start + site] = self.unique_rows[unique].b_c_fm;
            }
        }
        Ok(result)
    }
}

/// Prepared neutral-atom Lobato--Van Dyck elastic electron species cache.
#[derive(Clone, Debug)]
pub struct PreparedElectronScattering {
    unique_rows: Vec<&'static ElectronTableRow>,
    site_to_unique: Vec<usize>,
    relativistic_gamma: f64,
}

impl PreparedElectronScattering {
    /// Resolve canonical neutral element symbols (`H`..`Lr`) with rest-mass `gamma = 1`.
    ///
    /// # Errors
    ///
    /// Returns [`ScatteringError::UnknownElectronSpecies`] when any requested
    /// element symbol is absent.
    pub fn new<I, S>(species: I) -> Result<Self, ScatteringError>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let rows = species
            .into_iter()
            .map(|key| {
                let key = key.as_ref();
                electron_row(key)
                    .ok_or_else(|| ScatteringError::UnknownElectronSpecies(key.to_owned()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let (unique_rows, site_to_unique) = unique_rows(rows);
        Ok(Self {
            unique_rows,
            site_to_unique,
            relativistic_gamma: 1.0,
        })
    }

    /// Return a copy scaled by the Lorentz relativistic mass factor `gamma = 1 + eU / (m_e c²)`.
    ///
    /// # Errors
    ///
    /// Returns [`ScatteringError::InvalidRelativisticGamma`] if `gamma` is not finite or `< 1`.
    pub fn with_relativistic_gamma(mut self, gamma: f64) -> Result<Self, ScatteringError> {
        if !gamma.is_finite() || gamma < 1.0 {
            return Err(ScatteringError::InvalidRelativisticGamma);
        }
        self.relativistic_gamma = gamma;
        Ok(self)
    }

    /// Active relativistic mass factor `gamma` (`1.0` for rest-mass Born amplitudes).
    #[must_use]
    pub fn relativistic_gamma(&self) -> f64 {
        self.relativistic_gamma
    }

    /// Number of site columns in every evaluated batch.
    #[must_use]
    pub fn site_count(&self) -> usize {
        self.site_to_unique.len()
    }

    /// Number of distinct table rows evaluated for every reflection.
    #[must_use]
    pub fn unique_species_count(&self) -> usize {
        self.unique_rows.len()
    }

    /// Evaluate amplitudes `gamma * f_e^(0)(s)` (in Å) and analytical `df_e/ds` for any finite `s >= 0`.
    ///
    /// # Errors
    ///
    /// Returns [`ScatteringError`] for negative/non-finite `s` or allocation overflow.
    pub fn evaluate(&self, s_inverse_angstrom: &[f64]) -> Result<ScatteringBatch, ScatteringError> {
        if s_inverse_angstrom
            .iter()
            .any(|&s| !s.is_finite() || s < 0.0)
        {
            return Err(ScatteringError::InvalidScatteringVector);
        }
        let output_count = output_count(s_inverse_angstrom.len(), self.site_count())?;
        let mut result = empty_batch(
            output_count,
            s_inverse_angstrom.len(),
            self.site_count(),
            ScatteringAmplitudeUnit::Angstroms,
        )?;
        let gamma = self.relativistic_gamma;
        let mut unique_values = vec![(0.0, 0.0); self.unique_species_count()];
        for (reflection, &s) in s_inverse_angstrom.iter().enumerate() {
            for (index, row) in self.unique_rows.iter().enumerate() {
                let (val, deriv) = electron_value_and_derivative(row, s);
                unique_values[index] = (gamma * val, gamma * deriv);
            }
            let start = reflection * self.site_count();
            for (site, &unique) in self.site_to_unique.iter().enumerate() {
                (result.real[start + site], result.d_real_d_s[start + site]) =
                    unique_values[unique];
            }
        }
        Ok(result)
    }
}

/// Return metadata for one exact neutron key.
#[must_use]
pub fn neutron_species_metadata(key: &str) -> Option<NeutronSpeciesMetadata> {
    neutron_row(key).map(|row| NeutronSpeciesMetadata {
        key: row.key,
        atomic_number: row.atomic_number,
        isotope: row.isotope,
        b_c_fm: row.b_c_fm,
        uncertainty_fm: row.uncertainty_fm,
        energy_dependent: row.energy_dependent,
        derived_alias_of: row.derived_alias_of,
    })
}

/// Return metadata for one exact X-ray state key.
#[must_use]
pub fn xray_species_metadata(key: &str) -> Option<XraySpeciesMetadata> {
    xray_row(key).map(|row| XraySpeciesMetadata {
        key: row.key,
        atomic_number: row.atomic_number,
    })
}

/// Return metadata for one exact neutral-atom electron key.
#[must_use]
pub fn electron_species_metadata(key: &str) -> Option<ElectronSpeciesMetadata> {
    electron_row(key).map(|row| ElectronSpeciesMetadata {
        key: row.key,
        atomic_number: row.atomic_number,
        forward_amplitude_angstrom: 2.0 * row.a.iter().sum::<f64>(),
    })
}

fn xray_row(key: &str) -> Option<&'static XrayTableRow> {
    XRAY_ROWS
        .binary_search_by_key(&key, |row| row.key)
        .ok()
        .map(|index| &XRAY_ROWS[index])
}

fn neutron_row(key: &str) -> Option<&'static NeutronTableRow> {
    NEUTRON_ROWS
        .binary_search_by_key(&key, |row| row.key)
        .ok()
        .map(|index| &NEUTRON_ROWS[index])
}

fn electron_row(key: &str) -> Option<&'static ElectronTableRow> {
    ELECTRON_ROWS
        .binary_search_by_key(&key, |row| row.key)
        .ok()
        .map(|index| &ELECTRON_ROWS[index])
}

fn unique_rows<T>(rows: Vec<&'static T>) -> (Vec<&'static T>, Vec<usize>) {
    let mut unique: Vec<&'static T> = Vec::new();
    let mut indices = Vec::with_capacity(rows.len());
    for row in rows {
        let index = unique
            .iter()
            .position(|&candidate| std::ptr::eq(candidate, row))
            .unwrap_or_else(|| {
                unique.push(row);
                unique.len() - 1
            });
        indices.push(index);
    }
    (unique, indices)
}

fn xray_value_and_derivative(row: &XrayTableRow, s: f64) -> (f64, f64) {
    let s_squared = s * s;
    let mut value = row.c;
    let mut weighted = 0.0;
    for index in 0..5 {
        let gaussian = row.a[index] * (-row.b[index] * s_squared).exp();
        value += gaussian;
        weighted += row.b[index] * gaussian;
    }
    (value, -2.0 * s * weighted)
}

fn electron_value_and_derivative(row: &ElectronTableRow, s: f64) -> (f64, f64) {
    // Lobato & Van Dyck (2014) parameterize in spatial frequency g = 1/d = 2s, so g² = 4s².
    let g_squared = 4.0 * s * s;
    if !g_squared.is_finite() {
        return (0.0, 0.0);
    }
    let mut value = 0.0;
    let mut weighted = 0.0;
    for index in 0..5 {
        let u = row.b[index] * g_squared;
        let inv = 1.0 / (1.0 + u);
        let inv2 = inv * inv;
        value += row.a[index] * inv * (1.0 + inv);
        weighted += row.a[index] * row.b[index] * inv2 * (1.0 + 2.0 * inv);
    }
    (value, -8.0 * (s * weighted))
}

fn output_count(reflection_count: usize, site_count: usize) -> Result<usize, ScatteringError> {
    let count = reflection_count
        .checked_mul(site_count)
        .ok_or(ScatteringError::AllocationOverflow)?;
    let byte_len = count
        .checked_mul(std::mem::size_of::<f64>())
        .ok_or(ScatteringError::AllocationOverflow)?;
    if byte_len > isize::MAX as usize {
        return Err(ScatteringError::AllocationOverflow);
    }
    Ok(count)
}

fn zeroed_f64_vec(count: usize) -> Result<Vec<f64>, ScatteringError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| ScatteringError::AllocationOverflow)?;
    values.resize(count, 0.0);
    Ok(values)
}

fn empty_batch(
    output_count: usize,
    reflection_count: usize,
    site_count: usize,
    unit: ScatteringAmplitudeUnit,
) -> Result<ScatteringBatch, ScatteringError> {
    Ok(ScatteringBatch {
        real: zeroed_f64_vec(output_count)?,
        imag: zeroed_f64_vec(output_count)?,
        d_real_d_s: zeroed_f64_vec(output_count)?,
        d_imag_d_s: zeroed_f64_vec(output_count)?,
        reflection_count,
        site_count,
        unit,
    })
}

#[cfg(test)]
fn fnv_update(mut value: u64, bytes: &[u8]) -> u64 {
    for byte in bytes {
        value ^= u64::from(*byte);
        value = value.wrapping_mul(FNV_PRIME);
    }
    value
}

#[cfg(test)]
mod tests {
    use super::*;

    fn xray_table_fingerprint() -> u64 {
        let mut value = FNV_OFFSET;
        for row in XRAY_ROWS {
            value = fnv_update(value, row.key.as_bytes());
            value = fnv_update(value, &[0, row.atomic_number]);
            for number in row.a.into_iter().chain(row.b).chain([row.c]) {
                value = fnv_update(value, &number.to_le_bytes());
            }
        }
        value
    }

    fn neutron_table_fingerprint() -> u64 {
        let mut value = FNV_OFFSET;
        for row in NEUTRON_ROWS {
            value = fnv_update(value, row.key.as_bytes());
            value = fnv_update(value, &[0, row.atomic_number]);
            value = fnv_update(value, &row.isotope.unwrap_or(0).to_le_bytes());
            value = fnv_update(value, &row.b_c_fm.to_le_bytes());
            value = fnv_update(value, &[u8::from(row.uncertainty_fm.is_some())]);
            if let Some(uncertainty) = row.uncertainty_fm {
                value = fnv_update(value, &uncertainty.to_le_bytes());
            }
            value = fnv_update(value, &[u8::from(row.energy_dependent)]);
            value = fnv_update(value, row.derived_alias_of.unwrap_or("").as_bytes());
            value = fnv_update(value, &[0]);
        }
        value
    }

    fn electron_table_fingerprint() -> u64 {
        let mut value = FNV_OFFSET;
        for row in ELECTRON_ROWS {
            value = fnv_update(value, row.key.as_bytes());
            value = fnv_update(value, &[0, row.atomic_number]);
            for number in row.a.into_iter().chain(row.b) {
                value = fnv_update(value, &number.to_le_bytes());
            }
        }
        value
    }

    #[test]
    fn generated_tables_have_stable_fingerprints_and_sorted_keys() {
        assert_eq!(XRAY_ROWS.len(), XRAY_TABLE_PROVENANCE.row_count);
        assert_eq!(NEUTRON_ROWS.len(), NEUTRON_TABLE_PROVENANCE.row_count);
        assert_eq!(ELECTRON_ROWS.len(), ELECTRON_TABLE_PROVENANCE.row_count);
        assert!(XRAY_ROWS.windows(2).all(|rows| rows[0].key < rows[1].key));
        assert!(
            NEUTRON_ROWS
                .windows(2)
                .all(|rows| rows[0].key < rows[1].key)
        );
        assert!(
            ELECTRON_ROWS
                .windows(2)
                .all(|rows| rows[0].key < rows[1].key)
        );
        assert_eq!(xray_table_fingerprint(), XRAY_TABLE_PROVENANCE.table_fnv64);
        assert_eq!(
            neutron_table_fingerprint(),
            NEUTRON_TABLE_PROVENANCE.table_fnv64
        );
        assert_eq!(
            electron_table_fingerprint(),
            ELECTRON_TABLE_PROVENANCE.table_fnv64
        );
    }

    #[test]
    fn xray_values_and_derivatives_match_closed_forms() {
        let prepared = PreparedXrayScattering::new(["H", "Fe", "Fe"]).unwrap();
        assert_eq!(prepared.site_count(), 3);
        assert_eq!(prepared.unique_species_count(), 2);
        let result = prepared.evaluate(&[0.0, 0.7]).unwrap();
        assert_eq!(result.real[0].to_bits(), 0.999_978_f64.to_bits());
        assert_eq!(result.d_real_d_s[0].abs().to_bits(), 0.0_f64.to_bits());
        assert_eq!(result.real[1].to_bits(), result.real[2].to_bits());
        let step = 1.0e-6;
        let plus = prepared.evaluate(&[0.7 + step]).unwrap();
        let minus = prepared.evaluate(&[0.7 - step]).unwrap();
        let finite_difference = (plus.real[1] - minus.real[1]) / (2.0 * step);
        assert!((result.d_real_d_s[4] - finite_difference).abs() < 2.0e-9);
        assert!(result.imag.iter().all(|value| *value == 0.0));
    }

    #[test]
    fn xray_species_and_range_errors_are_explicit() {
        assert_eq!(
            PreparedXrayScattering::new(["DefinitelyMissing"]).unwrap_err(),
            ScatteringError::UnknownXraySpecies("DefinitelyMissing".to_owned())
        );
        let ionic = PreparedXrayScattering::new(["Fe3+"]).unwrap();
        assert!(ionic.evaluate(&[6.0]).is_ok());
        for invalid in [-0.1, 6.000_001, f64::NAN, f64::INFINITY] {
            assert_eq!(
                ionic.evaluate(&[invalid]).unwrap_err(),
                ScatteringError::InvalidScatteringVector
            );
        }
    }

    #[test]
    fn neutron_isotopes_aliases_and_energy_dependence_are_explicit() {
        let prepared = PreparedNeutronScattering::new(["H", "H-2", "H-2"]).unwrap();
        assert_eq!(prepared.unique_species_count(), 2);
        let result = prepared.evaluate(&[0.0, 4.0]).unwrap();
        assert_eq!(&result.real[..3], &[-3.7409, 6.6681, 6.6681]);
        assert_eq!(&result.real[3..], &[-3.7409, 6.6681, 6.6681]);
        assert!(result.d_real_d_s.iter().all(|value| *value == 0.0));
        let fluorine = neutron_species_metadata("F").unwrap();
        assert_eq!(fluorine.derived_alias_of, Some("F-19"));
        assert_eq!(fluorine.isotope, None);
        assert_eq!(
            PreparedNeutronScattering::new(["Cd"]).unwrap_err(),
            ScatteringError::EnergyDependentNeutronSpecies("Cd".to_owned())
        );
        assert_eq!(
            PreparedNeutronScattering::new(["H-999"]).unwrap_err(),
            ScatteringError::UnknownNeutronSpecies("H-999".to_owned())
        );
    }

    #[test]
    fn electron_lobato_values_derivatives_asymptotics_and_gamma_scaling() {
        let prepared = PreparedElectronScattering::new(["H", "Si", "Si", "Au"]).unwrap();
        assert_eq!(prepared.site_count(), 4);
        assert_eq!(prepared.unique_species_count(), 3);
        let s_grid = [0.0, 0.35, 2.5, 12.0];
        let batch = prepared.evaluate(&s_grid).unwrap();
        assert_eq!(batch.unit, ScatteringAmplitudeUnit::Angstroms);
        // Hydrogen forward amplitude matches Bohr radius a₀ ≈ 0.529177 Å.
        assert!((batch.real[0] - 0.529_177_21).abs() < 1.0e-7);
        assert_eq!(batch.d_real_d_s[0].abs().to_bits(), 0.0_f64.to_bits());
        assert_eq!(batch.real[1].to_bits(), batch.real[2].to_bits());
        // Centered finite-difference check on df_e / ds for Si at s = 0.35 Å⁻¹.
        let step = 1.0e-6;
        let plus = prepared.evaluate(&[0.35 + step]).unwrap();
        let minus = prepared.evaluate(&[0.35 - step]).unwrap();
        let fd = (plus.real[1] - minus.real[1]) / (2.0 * step);
        assert!((batch.d_real_d_s[5] - fd).abs() < 1.0e-9);
        // Large-s Rutherford / Mott-Bethe asymptote: f_e^(0)(s) ~ Z / (8π² a₀ s²), unrestricted above 6 Å⁻¹.
        let a0 = 0.529_177_210_544;
        let s_high = 150.0;
        let high = prepared.evaluate(&[s_high]).unwrap();
        for (col, z) in [(0, 1.0), (1, 14.0), (3, 79.0)] {
            let expected = z / (8.0 * std::f64::consts::PI.powi(2) * a0 * s_high * s_high);
            assert!(
                (high.real[col] - expected).abs() < 2.0e-3 * expected,
                "col {col}: got {}, expected {expected}",
                high.real[col]
            );
        }
        // Relativistic mass factor scales both values and derivatives identically.
        let gamma = 1.391_390_24;
        let rel = prepared
            .clone()
            .with_relativistic_gamma(gamma)
            .unwrap()
            .evaluate(&[0.35])
            .unwrap();
        assert!((rel.real[1] - gamma * batch.real[5]).abs() < 1.0e-14);
        assert!((rel.d_real_d_s[1] - gamma * batch.d_real_d_s[5]).abs() < 1.0e-14);
        assert_eq!(
            PreparedElectronScattering::new(["Fe3+"]).unwrap_err(),
            ScatteringError::UnknownElectronSpecies("Fe3+".to_owned())
        );
        assert_eq!(
            prepared.clone().with_relativistic_gamma(0.95).unwrap_err(),
            ScatteringError::InvalidRelativisticGamma
        );
        assert_eq!(electron_species_metadata("Si").unwrap().atomic_number, 14);
        let huge = prepared.evaluate(&[1.0e160]).unwrap();
        assert_eq!(huge.real, vec![0.0; 4]);
        assert_eq!(huge.d_real_d_s, vec![0.0; 4]);
    }
}
