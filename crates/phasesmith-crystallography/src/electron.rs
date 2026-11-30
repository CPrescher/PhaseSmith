//! Relativistic electron kinematics, Blackman two-beam powder corrections,
//! and WASM-safe thin-foil kinematical and many-beam Bloch-wave SAED kernels.

use std::collections::HashMap;
use std::error::Error;
use std::f64::consts::PI;
use std::fmt::{Display, Formatter};

use crate::cell::{CellError, CellGeometry, UnitCell};
use crate::hermitian::{C64, HermitianEigen, HermitianError, hermitian_eigen};
use crate::scattering::{PreparedElectronScattering, ScatteringError};
use crate::symmetry::{SpaceGroup, SymmetryError};

/// Electron rest-mass energy `m_e c²` in keV (CODATA 2022).
pub const ELECTRON_REST_MASS_KEV: f64 = 510.998_950_69;

/// Relativistic Planck-light constant `h c` in `keV · Å` (SI 2019 exact `h, c, e`).
pub const PLANCK_C_KEV_ANGSTROM: f64 = 12.398_419_843_320_026;

/// Bohr radius `a₀` in ångströms (CODATA 2022).
pub const BOHR_RADIUS_ANGSTROM: f64 = 0.529_177_210_544;

const PLANCK_J_S: f64 = 6.626_070_15e-34;
const ELEMENTARY_CHARGE_C: f64 = 1.602_176_634e-19;
const ELECTRON_MASS_KG: f64 = 9.109_383_713_9e-31;

const GL8_NODES: [f64; 4] = [
    0.183_434_642_495_649_8,
    0.525_532_409_916_329,
    0.796_666_477_413_626_7,
    0.960_289_856_497_536_3,
];
const GL8_WEIGHTS: [f64; 4] = [
    0.362_683_783_378_362,
    0.313_706_645_877_887_3,
    0.222_381_034_453_374_5,
    0.101_228_536_290_376_3,
];

/// Invalid input or solver failure in an electron diffraction calculation.
#[derive(Clone, Debug, PartialEq)]
pub enum ElectronError {
    /// Accelerating voltage must be finite and strictly positive.
    InvalidAcceleratingVoltage,
    /// Wavelength must be finite and strictly positive.
    InvalidWavelength,
    /// Foil or crystallite thickness must be finite and non-negative.
    InvalidThickness,
    /// Dimensionless Blackman argument must be finite and non-negative.
    InvalidBlackmanArgument,
    /// Reciprocal-space or excitation-error cutoff is non-finite or out of range.
    InvalidCutoff,
    /// Coupled beam limit in Bloch-wave mode must be at least `2`.
    InvalidBeamLimit,
    /// Orientation matrix is non-finite or not right-handed orthonormal.
    InvalidOrientationMatrix,
    /// Incident beam or foil normal vector is non-finite, zero, or grazing/inverted.
    InvalidBeamOrFoilDirection,
    /// Site arrays have mismatched lengths, empty sites, or invalid values.
    InvalidSiteData,
    /// Underlying cell metric error.
    Cell(CellError),
    /// Underlying symmetry expansion error.
    Symmetry(SymmetryError),
    /// Underlying atomic scattering error.
    Scattering(ScatteringError),
    /// Hermitian eigensolver failed to converge.
    EigenConvergenceFailure,
}

impl Display for ElectronError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidAcceleratingVoltage => {
                formatter.write_str("electron accelerating voltage (kV) must be finite and positive")
            }
            Self::InvalidWavelength => {
                formatter.write_str("electron wavelength (Å) must be finite and positive")
            }
            Self::InvalidThickness => {
                formatter.write_str("specimen thickness (Å) must be finite and non-negative")
            }
            Self::InvalidBlackmanArgument => {
                formatter.write_str("Blackman dynamical argument A must be finite and non-negative")
            }
            Self::InvalidCutoff => formatter.write_str(
                "SAED g_max must be finite and positive, and s_max must be finite and non-negative",
            ),
            Self::InvalidBeamLimit => {
                formatter.write_str("Bloch-wave max_beams must be at least 2")
            }
            Self::InvalidOrientationMatrix => formatter.write_str(
                "SAED orientation matrix must be finite and right-handed orthonormal",
            ),
            Self::InvalidBeamOrFoilDirection => formatter.write_str(
                "incident direction and foil normal must be finite unit vectors with k_hat · n_hat >= 0.05",
            ),
            Self::InvalidSiteData => formatter.write_str(
                "electron crystal requires non-empty finite site arrays of matching length",
            ),
            Self::Cell(err) => Display::fmt(err, formatter),
            Self::Symmetry(err) => Display::fmt(err, formatter),
            Self::Scattering(err) => Display::fmt(err, formatter),
            Self::EigenConvergenceFailure => {
                formatter.write_str("Bloch-wave Hermitian eigensolver did not converge")
            }
        }
    }
}

impl Error for ElectronError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Cell(err) => Some(err),
            Self::Symmetry(err) => Some(err),
            Self::Scattering(err) => Some(err),
            _ => None,
        }
    }
}

impl From<CellError> for ElectronError {
    fn from(value: CellError) -> Self {
        Self::Cell(value)
    }
}

impl From<SymmetryError> for ElectronError {
    fn from(value: SymmetryError) -> Self {
        Self::Symmetry(value)
    }
}

impl From<ScatteringError> for ElectronError {
    fn from(value: ScatteringError) -> Self {
        Self::Scattering(value)
    }
}

impl From<HermitianError> for ElectronError {
    fn from(_: HermitianError) -> Self {
        Self::EigenConvergenceFailure
    }
}

/// Relativistic monochromatic electron beam state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ElectronBeam {
    voltage_kv: f64,
    wavelength_angstrom: f64,
    relativistic_gamma: f64,
}

impl ElectronBeam {
    /// Construct a relativistic electron beam from accelerating potential in `kV`.
    ///
    /// # Errors
    ///
    /// Returns [`ElectronError::InvalidAcceleratingVoltage`] if `voltage_kv` is not finite and positive.
    pub fn from_voltage_kv(voltage_kv: f64) -> Result<Self, ElectronError> {
        if !voltage_kv.is_finite() || voltage_kv <= 0.0 {
            return Err(ElectronError::InvalidAcceleratingVoltage);
        }
        let radicand = voltage_kv * (2.0 * ELECTRON_REST_MASS_KEV + voltage_kv);
        let wavelength_angstrom = PLANCK_C_KEV_ANGSTROM / radicand.sqrt();
        let relativistic_gamma = 1.0 + voltage_kv / ELECTRON_REST_MASS_KEV;
        if !wavelength_angstrom.is_finite()
            || wavelength_angstrom <= 0.0
            || !relativistic_gamma.is_finite()
        {
            return Err(ElectronError::InvalidAcceleratingVoltage);
        }
        Ok(Self {
            voltage_kv,
            wavelength_angstrom,
            relativistic_gamma,
        })
    }

    /// Construct a relativistic electron beam from de Broglie wavelength in `Å`.
    ///
    /// # Errors
    ///
    /// Returns [`ElectronError::InvalidWavelength`] if `wavelength_angstrom` is not finite and positive.
    pub fn from_wavelength_angstrom(wavelength_angstrom: f64) -> Result<Self, ElectronError> {
        if !wavelength_angstrom.is_finite() || wavelength_angstrom <= 0.0 {
            return Err(ElectronError::InvalidWavelength);
        }
        let pc_kev = PLANCK_C_KEV_ANGSTROM / wavelength_angstrom;
        let total_kev = ELECTRON_REST_MASS_KEV.hypot(pc_kev);
        let voltage_kv = pc_kev * (pc_kev / (total_kev + ELECTRON_REST_MASS_KEV));
        if !voltage_kv.is_finite() || voltage_kv <= 0.0 {
            return Err(ElectronError::InvalidWavelength);
        }
        let relativistic_gamma = 1.0 + voltage_kv / ELECTRON_REST_MASS_KEV;
        Ok(Self {
            voltage_kv,
            wavelength_angstrom,
            relativistic_gamma,
        })
    }

    /// Accelerating voltage in kilovolts (`kV`).
    #[must_use]
    pub const fn voltage_kv(&self) -> f64 {
        self.voltage_kv
    }

    /// Relativistic de Broglie wavelength `λ` in ångströms (`Å`).
    #[must_use]
    pub const fn wavelength_angstrom(&self) -> f64 {
        self.wavelength_angstrom
    }

    /// Lorentz mass factor `γ = m / m_e = 1 + eU / (m_e c²)`.
    #[must_use]
    pub const fn relativistic_gamma(&self) -> f64 {
        self.relativistic_gamma
    }

    /// Vacuum wavevector magnitude `K = 1 / λ` in `Å⁻¹` (crystallographic convention without `2π`).
    #[must_use]
    pub fn wavevector_inv_angstrom(&self) -> f64 {
        1.0 / self.wavelength_angstrom
    }

    /// Relativistic electron interaction constant `σ = 2π γ m_e e λ / h²` in `rad / (V · Å)`.
    #[must_use]
    pub fn interaction_constant_sigma_per_volt_angstrom(&self) -> f64 {
        let mass = self.relativistic_gamma * ELECTRON_MASS_KG;
        let wavelength_m = self.wavelength_angstrom * 1.0e-10;
        let sigma_si =
            2.0 * PI * mass * ELEMENTARY_CHARGE_C * wavelength_m / (PLANCK_J_S * PLANCK_J_S);
        sigma_si * 1.0e-10
    }
}

/// Evaluate zeroth-order Bessel function `J₀(z)` to ~15 digits for any finite `z >= 0`.
fn bessel_j0(z: f64) -> f64 {
    let z = z.abs();
    if z <= 1.0e-8 {
        return 1.0 - 0.25 * z * z;
    }
    if z <= 20.0 {
        // Super-exponentially convergent midpoint rule on smooth, even, π-periodic cos(z sin θ).
        const STEPS: u32 = 32;
        let steps_f = f64::from(STEPS);
        let h = (0.5 * PI) / steps_f;
        let mut sum = 0.0;
        for k in 0..STEPS {
            let theta = (f64::from(k) + 0.5) * h;
            sum += (z * theta.sin()).cos();
        }
        return sum / steps_f;
    }
    // Hankel's asymptotic expansion for z > 20 (A&S 9.2.5 / 9.2.9-9.2.10, error < exp(-40) ≈ 4e-18):
    //   P₀(z) = 1 - t₂ + t₄ - ...
    //   Q₀(z) = -t₁ + t₃ - t₅ + ...
    //   J₀(z) = √(2/(π z)) [P₀(z) cos(z - π/4) - Q₀(z) sin(z - π/4)]
    let inv_8z = 1.0 / (8.0 * z);
    let mut p = 1.0;
    let mut q = 0.0;
    let mut mag = 1.0;
    for k in 1..=10_u32 {
        let odd = f64::from(2 * k - 1);
        mag *= (odd * odd) * inv_8z / f64::from(k);
        let sign = if (k / 2).is_multiple_of(2) { 1.0 } else { -1.0 };
        if k % 2 == 1 {
            q -= sign * mag;
        } else {
            p += sign * mag;
        }
    }
    let chi = z - 0.25 * PI;
    let (sin_chi, cos_chi) = chi.sin_cos();
    (2.0 / (PI * z)).sqrt() * (p * cos_chi - q * sin_chi)
}

/// Evaluate `∫₀ᴬ J₀(2x) dx` to machine precision across `[0, ∞)`.
fn integral_j0_2x(a: f64) -> f64 {
    if a <= 3.5 {
        let a2 = a * a;
        let mut sum = a;
        let mut power = a;
        for m in 1..=24_u32 {
            let mf = f64::from(m);
            power *= -a2 / (mf * mf);
            let contrib = power / f64::from(2 * m + 1);
            sum += contrib;
            if contrib.abs() <= f64::EPSILON * sum.abs() {
                break;
            }
        }
        return sum;
    }
    let cap = a.min(64.0);
    let mut total = integral_j0_2x(3.5);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let panels = (((cap - 3.5) / 0.6).ceil() as u32).max(1);
    let step = (cap - 3.5) / f64::from(panels);
    for p in 0..panels {
        let mid = 3.5 + (f64::from(p) + 0.5) * step;
        let half = 0.5 * step;
        let mut panel_sum = 0.0;
        for (&gx, &gw) in GL8_NODES.iter().zip(&GL8_WEIGHTS) {
            panel_sum +=
                gw * (bessel_j0(2.0 * (mid - half * gx)) + bessel_j0(2.0 * (mid + half * gx)));
        }
        total += half * panel_sum;
    }
    if a <= 64.0 {
        return total;
    }
    // For A > 64 (z = 2A > 128), ∫₀^∞ J₀(2x) dx = 1/2 and ∫_z^∞ J₀(t) dt = √(2/(π z)) [-U(z) sin χ + V(z) cos χ]
    // generated to O(z⁻¹²) via the exact A&S 11.1.20 asymptotic recurrence (error < 1e-16).
    let z = 2.0 * a;
    let inv_z = 1.0 / z;
    let eighth_inv_z = 0.125 * inv_z;
    let mut hankel_mag = 1.0;
    let mut u = 1.0;
    let mut v = 0.0;
    let mut c_even = 1.0;
    for m in 0..5_u32 {
        let k_odd = 2 * m + 1;
        let odd1 = f64::from(2 * k_odd - 1);
        hankel_mag *= (odd1 * odd1) * eighth_inv_z / f64::from(k_odd);
        let q_term = if m.is_multiple_of(2) {
            -hankel_mag
        } else {
            hankel_mag
        };
        let c_odd = (2.0 * f64::from(m) + 0.5) * c_even * inv_z - q_term;
        v += c_odd;

        let k_even = 2 * m + 2;
        let odd2 = f64::from(2 * k_even - 1);
        hankel_mag *= (odd2 * odd2) * eighth_inv_z / f64::from(k_even);
        let p_term = if m.is_multiple_of(2) {
            -hankel_mag
        } else {
            hankel_mag
        };
        c_even = p_term - (2.0 * f64::from(m) + 1.5) * c_odd * inv_z;
        u += c_even;
    }
    let chi = z - 0.25 * PI;
    let (sin_chi, cos_chi) = chi.sin_cos();
    let tail_j0_t = (2.0 / (PI * z)).sqrt() * (-u * sin_chi + v * cos_chi);
    0.5 - 0.5 * tail_j0_t
}

/// Evaluate Blackman's two-beam integrated intensity factor `C(A) = (1/A) ∫₀ᴬ J₀(2x) dx`
/// and its analytical derivative `dC/dA`.
///
/// Here `A = π λ γ t |F_e^(0)(g)| / V_cell = π t / ξ_g`. At `A = 0`, `(C, dC/dA) = (1, 0)`.
///
/// # Errors
///
/// Returns [`ElectronError::InvalidBlackmanArgument`] if `a` is negative or non-finite.
pub fn blackman_two_beam_factor(a: f64) -> Result<(f64, f64), ElectronError> {
    if !a.is_finite() || a < 0.0 {
        return Err(ElectronError::InvalidBlackmanArgument);
    }
    if a <= 3.5 {
        let a2 = a * a;
        let mut value = 1.0;
        let mut deriv = 0.0;
        let mut term = 1.0;
        for m in 1..=24_u32 {
            let mf = f64::from(m);
            let denom = f64::from(2 * m + 1);
            let prev_term = term;
            term *= -a2 / (mf * mf);
            let c_m = term / denom;
            let d_m = -prev_term * a * (2.0 * mf) / (mf * mf * denom);
            value += c_m;
            deriv += d_m;
            if c_m.abs() <= f64::EPSILON * value.abs() && d_m.abs() <= f64::EPSILON * deriv.abs() {
                break;
            }
        }
        return Ok((value, deriv));
    }
    if a > 1.0e8 {
        let inv_a = 1.0 / a;
        return Ok((0.5 * inv_a, -0.5 * inv_a * inv_a));
    }
    let integral = integral_j0_2x(a);
    let value = integral / a;
    let deriv = (bessel_j0(2.0 * a) - value) / a;
    Ok((value, deriv))
}

/// Apply relativistic `γ²` scaling and optional Blackman two-beam crystallite-thickness
/// attenuation (`thickness_angstrom > 0`) to rest-mass `|F_e^(0)(h)|²` (in `Å²`).
///
/// When `thickness_angstrom == 0`, returns pure relativistic kinematical `γ² |F_e^(0)|²`.
///
/// # Errors
///
/// Returns [`ElectronError`] for invalid cell volume, thickness, or non-finite intensities.
pub fn apply_blackman_powder_intensities(
    beam: ElectronBeam,
    cell_volume_angstrom3: f64,
    thickness_angstrom: f64,
    f_rest_squared_angstrom2: &[f64],
) -> Result<Vec<f64>, ElectronError> {
    if !cell_volume_angstrom3.is_finite() || cell_volume_angstrom3 <= 0.0 {
        return Err(ElectronError::Cell(CellError::DegenerateCell));
    }
    if !thickness_angstrom.is_finite() || thickness_angstrom < 0.0 {
        return Err(ElectronError::InvalidThickness);
    }
    if f_rest_squared_angstrom2
        .iter()
        .any(|&v| !v.is_finite() || v < 0.0)
    {
        return Err(ElectronError::InvalidSiteData);
    }
    let gamma = beam.relativistic_gamma();
    let gamma2 = gamma * gamma;
    if thickness_angstrom == 0.0 {
        return Ok(f_rest_squared_angstrom2
            .iter()
            .map(|&f2| gamma2 * f2)
            .collect());
    }
    let prefactor =
        PI * beam.wavelength_angstrom() * gamma * thickness_angstrom / cell_volume_angstrom3;
    let mut corrected = Vec::with_capacity(f_rest_squared_angstrom2.len());
    for &f2 in f_rest_squared_angstrom2 {
        if f2 == 0.0 {
            corrected.push(0.0);
            continue;
        }
        let a_g = prefactor * f2.sqrt();
        let (factor, _) = blackman_two_beam_factor(a_g)?;
        corrected.push(gamma2 * f2 * factor);
    }
    Ok(corrected)
}

/// Extract non-trivial fractional lattice-centering translations (`R = I`, `t != 0 mod 1`)
/// from a [`SpaceGroup`].
#[must_use]
pub fn centering_translations_from_space_group(space_group: &SpaceGroup) -> Vec<[f64; 3]> {
    const IDENTITY: [[i32; 3]; 3] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    let mut translations = Vec::new();
    for op in space_group.operations() {
        if op.rotation() != IDENTITY {
            continue;
        }
        let t = op.translation().map(|r| r.as_f64().rem_euclid(1.0));
        if t.iter()
            .all(|&x| x.abs() < 1.0e-9 || (1.0 - x).abs() < 1.0e-9)
        {
            continue;
        }
        if !translations
            .iter()
            .any(|existing: &[f64; 3]| existing.iter().zip(t).all(|(a, b)| (a - b).abs() < 1.0e-9))
        {
            translations.push(t);
        }
    }
    translations
}

/// Borrowed symmetry-expanded (`P1`) sites for electron structure-factor and SAED evaluation.
#[derive(Clone, Copy, Debug)]
pub struct ElectronP1SitesView<'a> {
    /// Fractional coordinates `(x, y, z)` for every expanded site in the unit cell.
    pub fractional_xyz: &'a [[f64; 3]],
    /// Canonical neutral element symbol (`H`..`Lr`) for every expanded site.
    pub species: &'a [&'a str],
    /// Site occupancy (`> 0`) for every expanded site.
    pub occupancy: &'a [f64],
    /// Isotropic displacement parameter `U_iso` in `Å²` (used when `u_star` is `None`).
    pub u_iso_angstrom2: &'a [f64],
    /// Optional per-site rotated reciprocal displacement tensor `[U*11, U*22, U*33, U*23, U*13, U*12]`.
    pub u_star: Option<&'a [Option<[f64; 6]>]>,
    /// Optional fractional lattice-centering translations (`t` with `R = I`) used to prune
    /// strictly Bravais-forbidden reflections while keeping glide/screw reflections for double diffraction.
    pub centering_translations: &'a [[f64; 3]],
}

/// SAED thin-foil calculation model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SaedMode {
    /// Kinematical thin-foil shape-transform approximation (`sinc²(π t s_g)`).
    KinematicalThinFoil,
    /// Coupled many-beam Hermitian Bloch-wave dynamical diffraction.
    DynamicalBlochWave {
        /// Target maximum number of beams (`>= 2`, including `000`) coupled in the Bloch matrix;
        /// may extend by up to 12 degenerate beams to keep symmetry-equivalent `(s_g, |g|)` shells intact.
        max_beams: usize,
    },
}

/// Orientation, cutoff, and beam specification for one SAED calculation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SaedGeometry {
    /// Relativistic electron beam state.
    pub beam: ElectronBeam,
    /// Right-handed orthonormal `3 × 3` matrix mapping crystal Cartesian vectors to lab Cartesian vectors.
    pub orientation_matrix: [[f64; 3]; 3],
    /// Unit incident wavevector direction `k̂₀` in lab Cartesian coordinates.
    pub incident_direction_lab: [f64; 3],
    /// Unit thin-foil normal `n̂` in lab Cartesian coordinates (`k̂₀ · n̂ >= 0.05`).
    pub foil_normal_lab: [f64; 3],
    /// Maximum reciprocal-lattice vector length `|g| = 1/d` in `Å⁻¹`.
    pub g_max_inv_angstrom: f64,
    /// Maximum absolute excitation error `|s_g|` in `Å⁻¹`.
    pub s_max_inv_angstrom: f64,
    /// Kinematical thin-foil vs. dynamical Bloch-wave calculation mode.
    pub mode: SaedMode,
}

/// One simulated reflection (or `(000)` direct beam) in a SAED pattern.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SaedBeamResult {
    /// Miller indices `[h, k, l]` (`[0, 0, 0]` for the transmitted direct beam).
    pub hkl: [i32; 3],
    /// Lab-frame Cartesian reciprocal vector `g` in `Å⁻¹` (crystallographic `1/d` scale).
    pub g_lab_inv_angstrom: [f64; 3],
    /// Interplanar spacing `d = 1 / |g|` in `Å` (`INFINITY` for `[0, 0, 0]`).
    pub d_angstrom: f64,
    /// Full scattering angle `2θ` in degrees (`0.0` for `[0, 0, 0]`).
    pub two_theta_deg: f64,
    /// Signed excitation error `s_g` in `Å⁻¹` (`> 0` inside Ewald sphere, `< 0` outside).
    pub excitation_error_inv_angstrom: f64,
    /// Relativistic kinematical `|γ F_e^(0)(hkl)|²` in `Å²`.
    pub f_kin_squared_angstrom2: f64,
    /// Two-beam extinction distance `ξ_g` in `Å` (`INFINITY` when `|F_kin| == 0` or `hkl == [0, 0, 0]`).
    pub extinction_distance_angstrom: f64,
    /// Exit-plane beam intensity `I_g(t)` as a fraction of the unit incident beam (`I_inc = 1`).
    pub intensity: f64,
    /// Exit-wave real amplitude component.
    pub psi_real: f64,
    /// Exit-wave imaginary amplitude component.
    pub psi_imag: f64,
    /// True when `|F_kin|²` vanishes by glide/screw symmetry yet dynamical multiple scattering excites the spot.
    pub is_dynamical_double_diffraction: bool,
}

/// Evaluated SAED pattern at one specimen foil thickness.
#[derive(Clone, Debug, PartialEq)]
pub struct SaedPattern {
    /// Foil thickness `t` in ångströms.
    pub thickness_angstrom: f64,
    /// Number of beams coupled in the Bloch-wave matrix (`0` in kinematical mode).
    pub coupled_beam_count: usize,
    /// Transmitted `(000)` + diffracted beams within the requested `(g_max, s_max)` window.
    pub beams: Vec<SaedBeamResult>,
}

/// Cached crystal structure and Lobato--Van Dyck structure-factor table for fast multi-tilt SAED.
#[derive(Clone, Debug)]
pub struct PreparedElectronCrystal {
    cell: UnitCell,
    geometry: CellGeometry,
    fractional_xyz: Vec<[f64; 3]>,
    occupancy: Vec<f64>,
    u_iso_angstrom2: Vec<f64>,
    u_star: Vec<Option<[f64; 6]>>,
    scattering: PreparedElectronScattering,
    centering_translations: Vec<[f64; 3]>,
    sf_cache: HashMap<[i32; 3], C64>,
}

#[derive(Clone, Copy, Debug)]
struct RawCandidateBeam {
    hkl: [i32; 3],
    g_lab: [f64; 3],
    g_len: f64,
    two_theta_deg: f64,
    sg: f64,
    mii: f64,
}

#[derive(Clone, Copy, Debug)]
struct CandidateBeam {
    hkl: [i32; 3],
    g_lab: [f64; 3],
    g_len: f64,
    two_theta_deg: f64,
    sg: f64,
    mii: f64,
    f_rest: C64,
    f_rest_sq: f64,
}

/// Orientation-prepared SAED system caching the Hermitian Bloch-wave eigendecomposition `(V, Λ)`
/// for microsecond thickness sweeps.
#[derive(Clone, Debug)]
pub struct PreparedSaedOrientation {
    beam: ElectronBeam,
    cell_volume_angstrom3: f64,
    k_normal_inv_angstrom: f64,
    mode: SaedMode,
    candidates: Vec<CandidateBeam>,
    coupled_count: usize,
    eigen: Option<HermitianEigen>,
}

impl PreparedElectronCrystal {
    /// Prepare an electron crystal from already-expanded `P1` unit-cell sites.
    ///
    /// # Errors
    ///
    /// Returns [`ElectronError`] for invalid cell parameters, unknown species, or mismatched arrays.
    pub fn from_p1_sites(
        cell: UnitCell,
        sites: ElectronP1SitesView<'_>,
    ) -> Result<Self, ElectronError> {
        let geometry = cell.geometry()?;
        let count = sites.fractional_xyz.len();
        if count == 0
            || sites.species.len() != count
            || sites.occupancy.len() != count
            || sites.u_iso_angstrom2.len() != count
        {
            return Err(ElectronError::InvalidSiteData);
        }
        if let Some(u_star) = sites.u_star
            && (u_star.len() != count
                || u_star
                    .iter()
                    .flatten()
                    .any(|tensor| tensor.iter().any(|v| !v.is_finite())))
        {
            return Err(ElectronError::InvalidSiteData);
        }
        if sites
            .fractional_xyz
            .iter()
            .any(|xyz| xyz.iter().any(|v| !v.is_finite()))
            || sites
                .occupancy
                .iter()
                .any(|&occ| !occ.is_finite() || occ <= 0.0)
            || sites
                .u_iso_angstrom2
                .iter()
                .any(|&u| !u.is_finite() || u < 0.0)
            || sites
                .centering_translations
                .iter()
                .any(|t| t.iter().any(|v| !v.is_finite()))
        {
            return Err(ElectronError::InvalidSiteData);
        }
        let scattering = PreparedElectronScattering::new(sites.species.iter().copied())?;
        let u_star = sites
            .u_star
            .map_or_else(|| vec![None; count], <[Option<[f64; 6]>]>::to_vec);
        let centering_translations = sites
            .centering_translations
            .iter()
            .map(|t| t.map(|v| v.rem_euclid(1.0)))
            .filter(|t| {
                !t.iter()
                    .all(|&x| x.abs() < 1.0e-9 || (1.0 - x).abs() < 1.0e-9)
            })
            .collect();

        Ok(Self {
            cell,
            geometry,
            fractional_xyz: sites.fractional_xyz.to_vec(),
            occupancy: sites.occupancy.to_vec(),
            u_iso_angstrom2: sites.u_iso_angstrom2.to_vec(),
            u_star,
            scattering,
            centering_translations,
            sf_cache: HashMap::new(),
        })
    }

    /// Prepare an electron crystal by expanding asymmetric-unit sites under `space_group`.
    ///
    /// # Errors
    ///
    /// Returns [`ElectronError`] for invalid cell, symmetry, ADP, or scattering inputs.
    #[allow(clippy::too_many_arguments)]
    pub fn from_space_group(
        cell: UnitCell,
        space_group: &SpaceGroup,
        asymmetric_xyz: &[[f64; 3]],
        species: &[&str],
        occupancy: &[f64],
        u_iso_angstrom2: &[f64],
        u_aniso_cif_angstrom2: Option<&[Option<[f64; 6]>]>,
        coordinate_tolerance: f64,
    ) -> Result<Self, ElectronError> {
        let count = asymmetric_xyz.len();
        if count == 0
            || species.len() != count
            || occupancy.len() != count
            || u_iso_angstrom2.len() != count
        {
            return Err(ElectronError::InvalidSiteData);
        }
        if let Some(aniso) = u_aniso_cif_angstrom2
            && aniso.len() != count
        {
            return Err(ElectronError::InvalidSiteData);
        }
        let geometry = cell.geometry()?;
        let expanded = space_group.expand_sites(asymmetric_xyz, coordinate_tolerance)?;
        let reciprocal_lengths: [f64; 3] = std::array::from_fn(|col| {
            geometry
                .reciprocal_basis
                .iter()
                .map(|row| row[col].powi(2))
                .sum::<f64>()
                .sqrt()
        });
        let exp_count = expanded.fractional_xyz.len();
        let mut exp_species = Vec::with_capacity(exp_count);
        let mut exp_occ = Vec::with_capacity(exp_count);
        let mut exp_u_iso = Vec::with_capacity(exp_count);
        let mut exp_u_star = Vec::with_capacity(exp_count);

        for (&src, rotation) in expanded
            .source_site
            .iter()
            .zip(&expanded.representative_rotation)
        {
            exp_species.push(species[src]);
            exp_occ.push(occupancy[src]);
            exp_u_iso.push(u_iso_angstrom2[src]);
            let rotated = u_aniso_cif_angstrom2
                .and_then(|slice| slice[src])
                .map(|cif| rotate_cif_to_u_star(cif, *rotation, reciprocal_lengths));
            exp_u_star.push(rotated);
        }
        let centering = centering_translations_from_space_group(space_group);
        Self::from_p1_sites(
            cell,
            ElectronP1SitesView {
                fractional_xyz: &expanded.fractional_xyz,
                species: &exp_species,
                occupancy: &exp_occ,
                u_iso_angstrom2: &exp_u_iso,
                u_star: Some(&exp_u_star),
                centering_translations: &centering,
            },
        )
    }

    /// Underlying unit cell.
    #[must_use]
    pub const fn cell(&self) -> UnitCell {
        self.cell
    }

    /// Unit-cell volume in `Å³`.
    #[must_use]
    pub const fn cell_volume_angstrom3(&self) -> f64 {
        self.geometry.volume_angstrom3
    }

    /// Number of cached unique Miller-index structure factors currently stored.
    #[must_use]
    pub fn cached_reflection_count(&self) -> usize {
        self.sf_cache.len()
    }

    fn is_centering_allowed(&self, hkl: [i32; 3]) -> bool {
        let [h, k, l] = hkl.map(f64::from);
        self.centering_translations.iter().all(|t| {
            let dot = h * t[0] + k * t[1] + l * t[2];
            (dot - dot.round()).abs() <= 1.0e-6
        })
    }

    fn ensure_structure_factors(&mut self, hkls: &[[i32; 3]]) -> Result<(), ElectronError> {
        let mut missing = Vec::new();
        for &raw in hkls {
            if raw == [0, 0, 0] || !self.is_centering_allowed(raw) {
                continue;
            }
            let canonical = canonical_halfspace_hkl(raw).0;
            if !self.sf_cache.contains_key(&canonical) {
                missing.push(canonical);
            }
        }
        if missing.is_empty() {
            return Ok(());
        }
        missing.sort_unstable();
        missing.dedup();

        let site_count = self.fractional_xyz.len();
        let chunk_len = (131_072 / site_count).max(1);
        for chunk in missing.chunks(chunk_len) {
            let q2: Vec<f64> = chunk.iter().map(|&h| self.geometry.q_squared(h)).collect();
            let s: Vec<f64> = q2.iter().map(|&q| 0.5 * q.sqrt()).collect();
            let batch = self.scattering.evaluate(&s)?;
            for (row, &hkl) in chunk.iter().enumerate() {
                let [h, k, l] = hkl.map(f64::from);
                let mut re = 0.0_f64;
                let mut im = 0.0_f64;
                let mut amp_scale = 0.0_f64;
                let row_offset = row * site_count;
                for site in 0..site_count {
                    let variance = match self.u_star[site] {
                        Some([xx, yy, zz, yz, xz, xy]) => {
                            h * h * xx
                                + k * k * yy
                                + l * l * zz
                                + 2.0 * (k * l * yz + h * l * xz + h * k * xy)
                        }
                        None => self.u_iso_angstrom2[site] * q2[row],
                    };
                    let dwf = (-2.0 * PI * PI * variance.max(0.0)).exp();
                    let amp = self.occupancy[site] * batch.real[row_offset + site] * dwf;
                    amp_scale += amp.abs();
                    let xyz = self.fractional_xyz[site];
                    let phase = 2.0 * PI * (h * xyz[0] + k * xyz[1] + l * xyz[2]);
                    let (sin_p, cos_p) = phase.sin_cos();
                    re += amp * cos_p;
                    im += amp * sin_p;
                }
                let tol = amp_scale * 1.0e-12;
                if re.abs() <= tol {
                    re = 0.0;
                }
                if im.abs() <= tol {
                    im = 0.0;
                }
                if re * re + im * im <= tol * tol {
                    re = 0.0;
                    im = 0.0;
                }
                self.sf_cache.insert(hkl, C64::new(re, im));
            }
        }
        Ok(())
    }

    fn lookup_rest_structure_factor(&self, hkl: [i32; 3]) -> C64 {
        if hkl == [0, 0, 0] || !self.is_centering_allowed(hkl) {
            return C64::default();
        }
        let (canonical, negated) = canonical_halfspace_hkl(hkl);
        let value = self.sf_cache.get(&canonical).copied().unwrap_or_default();
        if negated { value.conj() } else { value }
    }

    fn enumerate_candidates(
        &self,
        geometry: &SaedGeometry,
        k_hat: [f64; 3],
        n_hat: [f64; 3],
        k_normal: f64,
    ) -> Result<Vec<RawCandidateBeam>, ElectronError> {
        let k_mag = geometry.beam.wavevector_inv_angstrom();
        let k_vec = [k_hat[0] * k_mag, k_hat[1] * k_mag, k_hat[2] * k_mag];
        let lab_recip = mat_mul_3(geometry.orientation_matrix, self.geometry.reciprocal_basis);
        let direct = self.geometry.direct_basis;
        let mut max_indices = [0_i32; 3];
        let mut grid_volume = 1_u64;
        for (col, slot) in max_indices.iter_mut().enumerate() {
            let axis_len =
                (direct[0][col].powi(2) + direct[1][col].powi(2) + direct[2][col].powi(2)).sqrt();
            let bound_f = (geometry.g_max_inv_angstrom * axis_len + 1.0e-9).floor();
            if !bound_f.is_finite() || bound_f < 0.0 || bound_f > 32_767.0 {
                return Err(ElectronError::InvalidCutoff);
            }
            #[allow(clippy::cast_possible_truncation)]
            let bound = bound_f as i32;
            let span = 2 * u64::try_from(bound).unwrap_or(0) + 1;
            grid_volume = grid_volume
                .checked_mul(span)
                .ok_or(ElectronError::InvalidCutoff)?;
            if grid_volume > 10_000_000 {
                return Err(ElectronError::InvalidCutoff);
            }
            *slot = bound;
        }
        let g_max_sq = (geometry.g_max_inv_angstrom + 1.0e-10).powi(2);
        let exact_bragg_only = geometry.s_max_inv_angstrom == 0.0;

        let mut raw = vec![RawCandidateBeam {
            hkl: [0, 0, 0],
            g_lab: [0.0, 0.0, 0.0],
            g_len: 0.0,
            two_theta_deg: 0.0,
            sg: 0.0,
            mii: 1.0,
        }];
        for h in -max_indices[0]..=max_indices[0] {
            for k in -max_indices[1]..=max_indices[1] {
                for l in -max_indices[2]..=max_indices[2] {
                    if h == 0 && k == 0 && l == 0 {
                        continue;
                    }
                    let hkl = [h, k, l];
                    if !self.is_centering_allowed(hkl) {
                        continue;
                    }
                    let g_lab = mat_vec_3(lab_recip, hkl.map(f64::from));
                    let g_sq = dot3(g_lab, g_lab);
                    if g_sq > g_max_sq {
                        continue;
                    }
                    let g_len = g_sq.sqrt();
                    let sin_theta = 0.5 * geometry.beam.wavelength_angstrom() * g_len;
                    if sin_theta > 1.0 {
                        continue;
                    }
                    let k_plus_g = [
                        k_vec[0] + g_lab[0],
                        k_vec[1] + g_lab[1],
                        k_vec[2] + g_lab[2],
                    ];
                    let sg = (k_mag * k_mag - dot3(k_plus_g, k_plus_g)) / (2.0 * k_normal);
                    let within = if exact_bragg_only {
                        sg.abs() <= 0.5e-11 * g_len
                    } else {
                        sg.abs() <= geometry.s_max_inv_angstrom + 1.0e-12
                    };
                    if !within {
                        continue;
                    }
                    let ratio = 1.0 + dot3(g_lab, n_hat) / k_normal;
                    if ratio <= 0.02 {
                        continue;
                    }
                    let mii = 1.0 / ratio.sqrt();
                    let two_theta_deg = (2.0 * sin_theta.asin()).to_degrees();
                    raw.push(RawCandidateBeam {
                        hkl,
                        g_lab,
                        g_len,
                        two_theta_deg,
                        sg,
                        mii,
                    });
                }
            }
        }
        #[allow(clippy::cast_possible_truncation)]
        raw[1..].sort_by(|left, right| {
            let left_s = (left.sg.abs() * 1.0e8).round() as i64;
            let right_s = (right.sg.abs() * 1.0e8).round() as i64;
            let left_g = (left.g_len * 1.0e7).round() as i64;
            let right_g = (right.g_len * 1.0e7).round() as i64;
            left_s
                .cmp(&right_s)
                .then_with(|| left_g.cmp(&right_g))
                .then_with(|| left.hkl.cmp(&right.hkl))
        });
        Ok(raw)
    }

    fn assemble_and_solve_bloch(
        &mut self,
        candidates: &[CandidateBeam],
        max_beams: usize,
        gamma: f64,
        k_normal: f64,
    ) -> Result<(usize, HermitianEigen), ElectronError> {
        let total = candidates.len();
        let mut coupled_count = total.min(max_beams);
        while coupled_count < total && coupled_count < max_beams + 12 {
            let prev = &candidates[coupled_count - 1];
            let next = &candidates[coupled_count];
            let same_shell = (prev.sg.abs() - next.sg.abs()).abs() < 1.0e-8
                && (prev.g_len - next.g_len).abs() < 1.0e-7;
            if same_shell {
                coupled_count += 1;
            } else {
                break;
            }
        }

        let mut diff_hkls = Vec::with_capacity(coupled_count * coupled_count / 2);
        for p in 0..coupled_count {
            for q in (p + 1)..coupled_count {
                diff_hkls.push([
                    candidates[q].hkl[0] - candidates[p].hkl[0],
                    candidates[q].hkl[1] - candidates[p].hkl[1],
                    candidates[q].hkl[2] - candidates[p].hkl[2],
                ]);
            }
        }
        self.ensure_structure_factors(&diff_hkls)?;

        let prefactor = gamma / (PI * self.geometry.volume_angstrom3);
        let mut matrix = vec![C64::default(); coupled_count * coupled_count];
        for p in 0..coupled_count {
            let mp = candidates[p].mii;
            let diag = 2.0 * k_normal * candidates[p].sg * mp * mp;
            matrix[p * coupled_count + p] = C64::new(diag, 0.0);
            for q in (p + 1)..coupled_count {
                let diff = [
                    candidates[q].hkl[0] - candidates[p].hkl[0],
                    candidates[q].hkl[1] - candidates[p].hkl[1],
                    candidates[q].hkl[2] - candidates[p].hkl[2],
                ];
                let scale = prefactor * mp * candidates[q].mii;
                let off = self.lookup_rest_structure_factor(diff).scale(scale);
                matrix[p * coupled_count + q] = off;
                matrix[q * coupled_count + p] = off.conj();
            }
        }
        let eigen = hermitian_eigen(coupled_count, &matrix)?;
        Ok((coupled_count, eigen))
    }

    /// Prepare a SAED orientation (and solve the Bloch-wave eigensystem once in dynamical mode),
    /// allowing repeated evaluations across foil thicknesses in microseconds.
    ///
    /// # Errors
    ///
    /// Returns [`ElectronError`] for invalid geometry, cutoffs, or eigensolver non-convergence.
    pub fn prepare_saed(
        &mut self,
        geometry: SaedGeometry,
    ) -> Result<PreparedSaedOrientation, ElectronError> {
        if !geometry.g_max_inv_angstrom.is_finite()
            || geometry.g_max_inv_angstrom <= 0.0
            || !geometry.s_max_inv_angstrom.is_finite()
            || geometry.s_max_inv_angstrom < 0.0
        {
            return Err(ElectronError::InvalidCutoff);
        }
        if let SaedMode::DynamicalBlochWave { max_beams } = geometry.mode
            && max_beams < 2
        {
            return Err(ElectronError::InvalidBeamLimit);
        }
        validate_orthonormal_right_handed(geometry.orientation_matrix)?;
        let k_hat = normalize_unit(geometry.incident_direction_lab)
            .ok_or(ElectronError::InvalidBeamOrFoilDirection)?;
        let n_hat = normalize_unit(geometry.foil_normal_lab)
            .ok_or(ElectronError::InvalidBeamOrFoilDirection)?;
        let cos_beta0 = dot3(k_hat, n_hat);
        if !cos_beta0.is_finite() || cos_beta0 < 0.05 {
            return Err(ElectronError::InvalidBeamOrFoilDirection);
        }

        let k_normal = geometry.beam.wavevector_inv_angstrom() * cos_beta0;
        let raw_candidates = self.enumerate_candidates(&geometry, k_hat, n_hat, k_normal)?;
        let candidate_hkls: Vec<[i32; 3]> = raw_candidates.iter().map(|c| c.hkl).collect();
        self.ensure_structure_factors(&candidate_hkls)?;

        let candidates: Vec<CandidateBeam> = raw_candidates
            .into_iter()
            .map(|raw| {
                let f_rest = self.lookup_rest_structure_factor(raw.hkl);
                let f_rest_sq = if raw.hkl == [0, 0, 0] {
                    0.0
                } else {
                    f_rest.norm_sqr()
                };
                CandidateBeam {
                    hkl: raw.hkl,
                    g_lab: raw.g_lab,
                    g_len: raw.g_len,
                    two_theta_deg: raw.two_theta_deg,
                    sg: raw.sg,
                    mii: raw.mii,
                    f_rest,
                    f_rest_sq,
                }
            })
            .collect();

        match geometry.mode {
            SaedMode::KinematicalThinFoil => Ok(PreparedSaedOrientation {
                beam: geometry.beam,
                cell_volume_angstrom3: self.geometry.volume_angstrom3,
                k_normal_inv_angstrom: k_normal,
                mode: geometry.mode,
                candidates,
                coupled_count: 0,
                eigen: None,
            }),
            SaedMode::DynamicalBlochWave { max_beams } => {
                let (coupled_count, eigen) = self.assemble_and_solve_bloch(
                    &candidates,
                    max_beams,
                    geometry.beam.relativistic_gamma(),
                    k_normal,
                )?;
                Ok(PreparedSaedOrientation {
                    beam: geometry.beam,
                    cell_volume_angstrom3: self.geometry.volume_angstrom3,
                    k_normal_inv_angstrom: k_normal,
                    mode: geometry.mode,
                    candidates,
                    coupled_count,
                    eigen: Some(eigen),
                })
            }
        }
    }

    /// One-shot convenience helper preparing the orientation and evaluating at `thickness_angstrom`.
    ///
    /// # Errors
    ///
    /// Returns [`ElectronError`] for invalid geometry, thickness, or solver non-convergence.
    pub fn calculate_saed(
        &mut self,
        geometry: SaedGeometry,
        thickness_angstrom: f64,
    ) -> Result<SaedPattern, ElectronError> {
        self.prepare_saed(geometry)?
            .evaluate_at_thickness(thickness_angstrom)
    }
}

impl PreparedSaedOrientation {
    /// Active SAED calculation mode (kinematical thin-foil vs. dynamical Bloch-wave).
    #[must_use]
    pub const fn mode(&self) -> SaedMode {
        self.mode
    }

    /// Number of candidate beams (including `000`) within the `(g_max, s_max)` window.
    #[must_use]
    pub fn candidate_beam_count(&self) -> usize {
        self.candidates.len()
    }

    /// Number of beams coupled in the Bloch-wave matrix (`0` in kinematical mode).
    #[must_use]
    pub const fn coupled_beam_count(&self) -> usize {
        self.coupled_count
    }

    /// Evaluate the SAED exit wave and intensities at `thickness_angstrom` (`O(N²)` in Bloch mode).
    ///
    /// # Errors
    ///
    /// Returns [`ElectronError::InvalidThickness`] if `thickness_angstrom` is negative or non-finite.
    pub fn evaluate_at_thickness(
        &self,
        thickness_angstrom: f64,
    ) -> Result<SaedPattern, ElectronError> {
        if !thickness_angstrom.is_finite() || thickness_angstrom < 0.0 {
            return Err(ElectronError::InvalidThickness);
        }
        let beams = if let Some(eigen) = &self.eigen {
            self.evaluate_dynamical_beams(eigen, thickness_angstrom)
        } else {
            self.evaluate_kinematical_beams(thickness_angstrom)
        };
        Ok(SaedPattern {
            thickness_angstrom,
            coupled_beam_count: self.coupled_count,
            beams,
        })
    }

    fn evaluate_dynamical_beams(
        &self,
        eigen: &HermitianEigen,
        thickness_angstrom: f64,
    ) -> Vec<SaedBeamResult> {
        let gamma = self.beam.relativistic_gamma();
        let gamma2 = gamma * gamma;
        let u_prefactor = gamma / (PI * self.cell_volume_angstrom3);
        let k_normal = self.k_normal_inv_angstrom;
        let n = self.coupled_count;

        let phase_scale = PI * thickness_angstrom / k_normal;
        let weights: Vec<C64> = (0..n)
            .map(|j| {
                let v0j_conj = eigen.eigenvectors_col_major[j * n].conj();
                let (sin_a, cos_a) = (phase_scale * eigen.eigenvalues[j]).sin_cos();
                v0j_conj * C64::new(cos_a, sin_a)
            })
            .collect();

        let mut beams = Vec::with_capacity(self.candidates.len());
        for (idx, cand) in self.candidates.iter().enumerate() {
            let f_kin_sq = gamma2 * cand.f_rest_sq;
            let u_eff = cand.mii * u_prefactor * cand.f_rest_sq.sqrt();
            let xi_g = if idx == 0 || u_eff <= 1.0e-15 {
                f64::INFINITY
            } else {
                k_normal / u_eff
            };
            let d_angstrom = if idx == 0 {
                f64::INFINITY
            } else {
                1.0 / cand.g_len
            };
            let (psi, intensity) = if idx < n {
                let mut acc = C64::default();
                for (j, &weight) in weights.iter().enumerate() {
                    acc = acc + eigen.eigenvectors_col_major[j * n + idx] * weight;
                }
                (acc, acc.norm_sqr())
            } else if u_eff > 0.0 && thickness_angstrom > 0.0 {
                let inv_xi = u_eff / k_normal;
                let s_eff = cand.sg.hypot(inv_xi);
                let arg = PI * thickness_angstrom * s_eff;
                let sinc = if arg.abs() <= 1.0e-8 {
                    1.0
                } else {
                    arg.sin() / arg
                };
                let i_2b = (PI * thickness_angstrom * inv_xi * sinc).powi(2);
                (C64::new(i_2b.sqrt(), 0.0), i_2b)
            } else {
                (C64::default(), 0.0)
            };

            let is_dynamical_double_diffraction =
                idx > 0 && cand.f_rest_sq == 0.0 && intensity > 1.0e-6;

            beams.push(SaedBeamResult {
                hkl: cand.hkl,
                g_lab_inv_angstrom: cand.g_lab,
                d_angstrom,
                two_theta_deg: cand.two_theta_deg,
                excitation_error_inv_angstrom: cand.sg,
                f_kin_squared_angstrom2: f_kin_sq,
                extinction_distance_angstrom: xi_g,
                intensity,
                psi_real: psi.re,
                psi_imag: psi.im,
                is_dynamical_double_diffraction,
            });
        }
        beams
    }

    fn evaluate_kinematical_beams(&self, thickness_angstrom: f64) -> Vec<SaedBeamResult> {
        let gamma = self.beam.relativistic_gamma();
        let gamma2 = gamma * gamma;
        let u_prefactor = gamma / (PI * self.cell_volume_angstrom3);
        let k_normal = self.k_normal_inv_angstrom;

        let mut beams = Vec::with_capacity(self.candidates.len());
        for (idx, cand) in self.candidates.iter().enumerate() {
            let f_kin_sq = gamma2 * cand.f_rest_sq;
            let u_eff = cand.mii * u_prefactor * cand.f_rest_sq.sqrt();
            let xi_g = if idx == 0 || u_eff <= 1.0e-15 {
                f64::INFINITY
            } else {
                k_normal / u_eff
            };
            if idx == 0 {
                beams.push(SaedBeamResult {
                    hkl: [0, 0, 0],
                    g_lab_inv_angstrom: [0.0, 0.0, 0.0],
                    d_angstrom: f64::INFINITY,
                    two_theta_deg: 0.0,
                    excitation_error_inv_angstrom: 0.0,
                    f_kin_squared_angstrom2: 0.0,
                    extinction_distance_angstrom: f64::INFINITY,
                    intensity: 1.0,
                    psi_real: 1.0,
                    psi_imag: 0.0,
                    is_dynamical_double_diffraction: false,
                });
                continue;
            }
            if cand.f_rest_sq == 0.0 {
                continue;
            }
            let arg = PI * thickness_angstrom * cand.sg;
            let sinc = if arg.abs() <= 1.0e-8 {
                1.0 - (arg * arg) / 6.0
            } else {
                arg.sin() / arg
            };
            let scale = PI * thickness_angstrom * cand.mii / k_normal;
            let (sin_arg, cos_arg) = arg.sin_cos();
            let phase_factor = C64::new(-sin_arg, cos_arg); // i * exp(i * arg)
            let psi = phase_factor * cand.f_rest.conj().scale(scale * u_prefactor * sinc);
            beams.push(SaedBeamResult {
                hkl: cand.hkl,
                g_lab_inv_angstrom: cand.g_lab,
                d_angstrom: 1.0 / cand.g_len,
                two_theta_deg: cand.two_theta_deg,
                excitation_error_inv_angstrom: cand.sg,
                f_kin_squared_angstrom2: f_kin_sq,
                extinction_distance_angstrom: xi_g,
                intensity: psi.norm_sqr(),
                psi_real: psi.re,
                psi_imag: psi.im,
                is_dynamical_double_diffraction: false,
            });
        }
        beams
    }
}

fn canonical_halfspace_hkl(hkl: [i32; 3]) -> ([i32; 3], bool) {
    let [h, k, l] = hkl;
    let positive = h > 0 || (h == 0 && (k > 0 || (k == 0 && l >= 0)));
    if positive {
        (hkl, false)
    } else {
        ([-h, -k, -l], true)
    }
}

fn rotate_cif_to_u_star(
    u_cif: [f64; 6],
    rotation: [[i32; 3]; 3],
    reciprocal_lengths: [f64; 3],
) -> [f64; 6] {
    let [xx, yy, zz, yz, xz, xy] = u_cif;
    let cif = [[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]];
    let t: [[f64; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| f64::from(rotation[i][j]) * reciprocal_lengths[j])
    });
    let tc = mat_mul_3(t, cif);
    let tt: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| t[j][i]));
    let u = mat_mul_3(tc, tt);
    [u[0][0], u[1][1], u[2][2], u[1][2], u[0][2], u[0][1]]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn mat_vec_3(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [dot3(m[0], v), dot3(m[1], v), dot3(m[2], v)]
}

#[inline]
fn mat_mul_3(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    std::array::from_fn(|i| {
        std::array::from_fn(|j| a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j])
    })
}

fn normalize_unit(v: [f64; 3]) -> Option<[f64; 3]> {
    if v.iter().any(|x| !x.is_finite()) {
        return None;
    }
    let len = dot3(v, v).sqrt();
    if !len.is_finite() || len <= 1.0e-12 {
        return None;
    }
    Some([v[0] / len, v[1] / len, v[2] / len])
}

fn validate_orthonormal_right_handed(m: [[f64; 3]; 3]) -> Result<(), ElectronError> {
    if m.iter().flatten().any(|v| !v.is_finite()) {
        return Err(ElectronError::InvalidOrientationMatrix);
    }
    for i in 0..3 {
        for j in i..3 {
            let expected = if i == j { 1.0 } else { 0.0 };
            if (dot3(m[i], m[j]) - expected).abs() > 1.0e-5 {
                return Err(ElectronError::InvalidOrientationMatrix);
            }
        }
    }
    let det = dot3(m[0], cross3(m[1], m[2]));
    if (det - 1.0).abs() > 1.0e-5 {
        return Err(ElectronError::InvalidOrientationMatrix);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::symmetry::{Rational, SymmetryOperation};

    fn diamond_silicon_crystal(u_iso_val: f64) -> PreparedElectronCrystal {
        let cell = UnitCell {
            a_angstrom: 5.4309,
            b_angstrom: 5.4309,
            c_angstrom: 5.4309,
            alpha_deg: 90.0,
            beta_deg: 90.0,
            gamma_deg: 90.0,
        };
        let basis: [[f64; 3]; 2] = [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]];
        let shifts: [[f64; 3]; 4] = [
            [0.0, 0.0, 0.0],
            [0.0, 0.5, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 0.5, 0.0],
        ];
        let mut xyz = Vec::with_capacity(8);
        for s in shifts {
            for b in basis {
                xyz.push([
                    (b[0] + s[0]).rem_euclid(1.0),
                    (b[1] + s[1]).rem_euclid(1.0),
                    (b[2] + s[2]).rem_euclid(1.0),
                ]);
            }
        }
        let species = vec!["Si"; 8];
        let occ = vec![1.0; 8];
        let u_iso = vec![u_iso_val; 8];
        let centering = [[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]];
        PreparedElectronCrystal::from_p1_sites(
            cell,
            ElectronP1SitesView {
                fractional_xyz: &xyz,
                species: &species,
                occupancy: &occ,
                u_iso_angstrom2: &u_iso,
                u_star: None,
                centering_translations: &centering,
            },
        )
        .expect("valid Si crystal")
    }

    #[test]
    fn relativistic_electron_beam_matches_textbook_wavelengths_and_sigma() {
        for (kv, expected_lambda, expected_sigma) in [
            (100.0, 0.037_014_36, 9.2440e-4),
            (200.0, 0.025_079_34, 7.2884e-4),
            (300.0, 0.019_687_49, 6.5262e-4),
        ] {
            let beam = ElectronBeam::from_voltage_kv(kv).unwrap();
            assert!(
                (beam.wavelength_angstrom() - expected_lambda).abs() < 2.0e-7,
                "kV={kv}: got {}",
                beam.wavelength_angstrom()
            );
            assert!(
                (beam.interaction_constant_sigma_per_volt_angstrom() - expected_sigma).abs()
                    < 2.0e-7,
                "kV={kv}: sigma={}",
                beam.interaction_constant_sigma_per_volt_angstrom()
            );
            let roundtrip =
                ElectronBeam::from_wavelength_angstrom(beam.wavelength_angstrom()).unwrap();
            assert!((roundtrip.voltage_kv() - kv).abs() < 1.0e-9 * kv);
        }
    }

    #[test]
    fn blackman_factor_limits_continuity_and_derivatives_are_accurate() {
        assert_eq!(blackman_two_beam_factor(0.0).unwrap(), (1.0, 0.0));
        for a in [0.15, 1.2, 3.5, 12.5, 64.0, 85.0] {
            let (val, deriv) = blackman_two_beam_factor(a).unwrap();
            let step = 1.0e-6 * a;
            let (plus, _) = blackman_two_beam_factor(a + step).unwrap();
            let (minus, _) = blackman_two_beam_factor(a - step).unwrap();
            let fd = (plus - minus) / (2.0 * step);
            assert!((deriv - fd).abs() < 2.0e-7, "a={a}: deriv={deriv}, fd={fd}");
            assert!(val > 0.0 && val <= 1.0);
        }
        let a_large = 200.0;
        let (val_large, _) = blackman_two_beam_factor(a_large).unwrap();
        assert!((val_large - 1.0 / (2.0 * a_large)).abs() < 5.0e-5);
    }

    #[test]
    fn silicon_two_beam_extinction_distance_and_flux_conservation() {
        // Static lattice (U_iso = 0) Si {220} at 100 kV: Lobato Dirac-Fock ξ_220 ≈ 762 Å (76.2 nm).
        let mut si = diamond_silicon_crystal(0.0);
        let r_001 = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let beam_100kv = ElectronBeam::from_voltage_kv(100.0).unwrap();
        let prep = si
            .prepare_saed(SaedGeometry {
                beam: beam_100kv,
                orientation_matrix: r_001,
                incident_direction_lab: [1.0, 0.0, 0.0],
                foil_normal_lab: [1.0, 0.0, 0.0],
                g_max_inv_angstrom: 1.5,
                s_max_inv_angstrom: 0.03,
                mode: SaedMode::DynamicalBlochWave { max_beams: 64 },
            })
            .unwrap();
        assert_eq!(prep.mode(), SaedMode::DynamicalBlochWave { max_beams: 64 });
        let pat = prep.evaluate_at_thickness(300.0).unwrap();
        let spot_220 = pat.beams.iter().find(|b| b.hkl == [2, 2, 0]).unwrap();
        assert!(
            (spot_220.extinction_distance_angstrom - 762.0).abs() < 10.0,
            "Si 220 xi_g at 100 kV = {} Å",
            spot_220.extinction_distance_angstrom
        );
        let total_flux: f64 = pat
            .beams
            .iter()
            .take(pat.coupled_beam_count)
            .map(|b| b.intensity)
            .sum();
        assert!((total_flux - 1.0).abs() < 1.0e-12);
    }

    #[test]
    fn silicon_double_diffraction_002_appears_on_110_and_vanishes_on_001() {
        let mut si = diamond_silicon_crystal(0.0057);
        let beam_200kv = ElectronBeam::from_voltage_kv(200.0).unwrap();
        let s2 = std::f64::consts::FRAC_1_SQRT_2;
        let r_110 = [[s2, s2, 0.0], [-s2, s2, 0.0], [0.0, 0.0, 1.0]];
        let geom_dyn = SaedGeometry {
            beam: beam_200kv,
            orientation_matrix: r_110,
            incident_direction_lab: [1.0, 0.0, 0.0],
            foil_normal_lab: [1.0, 0.0, 0.0],
            g_max_inv_angstrom: 1.6,
            s_max_inv_angstrom: 0.03,
            mode: SaedMode::DynamicalBlochWave { max_beams: 80 },
        };
        let dyn_110 = si.calculate_saed(geom_dyn, 400.0).unwrap();
        let spot_002_110 = dyn_110.beams.iter().find(|b| b.hkl == [0, 0, 2]).unwrap();
        assert_eq!(spot_002_110.f_kin_squared_angstrom2, 0.0);
        assert!(spot_002_110.intensity > 1.0e-3);
        assert!(spot_002_110.is_dynamical_double_diffraction);

        let geom_kin = SaedGeometry {
            mode: SaedMode::KinematicalThinFoil,
            ..geom_dyn
        };
        let kin_tiny = si.calculate_saed(geom_kin, 1.0).unwrap();
        assert!(kin_tiny.beams.iter().all(|b| b.hkl != [0, 0, 2]));
        let dyn_tiny = si.calculate_saed(geom_dyn, 1.0).unwrap();
        let i_kin_111 = kin_tiny
            .beams
            .iter()
            .find(|b| b.hkl == [-1, 1, 1])
            .unwrap()
            .intensity;
        let i_dyn_111 = dyn_tiny
            .beams
            .iter()
            .find(|b| b.hkl == [-1, 1, 1])
            .unwrap()
            .intensity;
        assert!((i_kin_111 - i_dyn_111).abs() < 2.0e-3 * i_kin_111);

        let r_001 = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let dyn_001 = si
            .calculate_saed(
                SaedGeometry {
                    orientation_matrix: r_001,
                    s_max_inv_angstrom: 0.02,
                    ..geom_dyn
                },
                400.0,
            )
            .unwrap();
        let spot_200_001 = dyn_001.beams.iter().find(|b| b.hkl == [2, 0, 0]).unwrap();
        assert!(spot_200_001.intensity < 1.0e-24);

        let f_op = SymmetryOperation::new(
            [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            [
                Rational::new(0, 1).unwrap(),
                Rational::new(1, 2).unwrap(),
                Rational::new(1, 2).unwrap(),
            ],
        )
        .unwrap();
        let sg = SpaceGroup::new(vec![SymmetryOperation::identity(), f_op]).unwrap();
        assert_eq!(centering_translations_from_space_group(&sg).len(), 1);

        // Zero-thickness kinematical continuity + small-A Blackman derivative precision + high-g FCC absence guard.
        let kin_zero = si.calculate_saed(geom_kin, 0.0).unwrap();
        assert!(kin_zero.beams.iter().skip(1).all(|b| b.intensity == 0.0));
        let a_tiny = 2.0e-5_f64;
        let (c_small, dc_small) = blackman_two_beam_factor(a_tiny).unwrap();
        let exact_dc = -(2.0 / 3.0) * a_tiny + 0.2 * a_tiny.powi(3);
        assert!((c_small - (1.0 - a_tiny * a_tiny / 3.0)).abs() < 1.0e-15);
        assert!((dc_small - exact_dc).abs() <= 1.0e-15 * exact_dc.abs());
        assert!(
            si.calculate_saed(
                SaedGeometry {
                    g_max_inv_angstrom: 500.0,
                    ..geom_dyn
                },
                100.0
            )
            .is_err()
        );
    }
}
