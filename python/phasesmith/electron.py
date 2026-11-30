"""Relativistic electron diffraction, Blackman powder factors, and dynamical SAED."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _core
from .scattering import (
    ELECTRON_ELASTIC_DESCRIPTOR,
    ELECTRON_TABLE_PROVENANCE,
    ElectronElastic,
    ElectronSpeciesMetadata,
    PreparedElectronElastic,
    electron_species_metadata,
    species_from_structure,
)
from .structure import CrystalStructure


@dataclass(frozen=True, slots=True)
class ElectronBeam:
    """Relativistic monochromatic electron beam kinematics (CODATA 2022)."""

    voltage_kv: float
    wavelength_angstrom: float
    relativistic_gamma: float
    interaction_constant_sigma_per_volt_angstrom: float

    @classmethod
    def from_voltage_kv(cls, voltage_kv: float) -> ElectronBeam:
        """Compute relativistic beam parameters from accelerating voltage in kV."""

        record = _core.electron_beam_from_voltage_kv(float(voltage_kv))
        return cls(*record)

    @classmethod
    def from_wavelength_angstrom(cls, wavelength_angstrom: float) -> ElectronBeam:
        """Invert relativistic electron wavelength in ångströms to beam parameters."""

        record = _core.electron_beam_from_wavelength_angstrom(float(wavelength_angstrom))
        return cls(*record)


def blackman_two_beam_factors(
    a_parameters: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Evaluate Blackman two-beam dynamical powder factors ``C(A)`` and ``dC/dA``."""

    values = np.array(a_parameters, dtype=np.float64, copy=True, order="C")
    if values.ndim != 1:
        raise ValueError("a_parameters must be one-dimensional")
    factors, derivatives = _core.blackman_two_beam_factors(values)
    factors.flags.writeable = False
    derivatives.flags.writeable = False
    return factors, derivatives


@dataclass(frozen=True, slots=True)
class SaedPattern:
    """Simulated selected-area electron diffraction (SAED) pattern."""

    coupled_beam_count: int
    hkl: NDArray[np.int32]
    g_lab_inv_angstrom: NDArray[np.float64]
    d_spacing_angstrom: NDArray[np.float64]
    two_theta_deg: NDArray[np.float64]
    excitation_error_inv_angstrom: NDArray[np.float64]
    kinematical_f_squared_angstrom2: NDArray[np.float64]
    extinction_distance_angstrom: NDArray[np.float64]
    intensity: NDArray[np.float64]
    is_dynamical_double_diffraction: NDArray[np.bool_]


class PreparedElectronCrystal:
    """Cached crystal structure for repeated SAED calculations across tilts and thicknesses."""

    __slots__ = ("_native",)

    def __init__(self, _native: object) -> None:
        self._native = _native

    @classmethod
    def from_structure(
        cls,
        structure: CrystalStructure,
        *,
        coordinate_tolerance: float = 1e-10,
    ) -> PreparedElectronCrystal:
        """Expand asymmetric sites using exact space-group symmetry and cache P1 sites."""

        if not isinstance(structure, CrystalStructure):
            raise TypeError("structure must be a CrystalStructure")
        sites = structure.to_site_batch()
        species = [item.electron_key for item in species_from_structure(structure)]
        cell = structure.cell
        cell_params = [
            cell.a_angstrom,
            cell.b_angstrom,
            cell.c_angstrom,
            cell.alpha_deg,
            cell.beta_deg,
            cell.gamma_deg,
        ]
        native = _core._PreparedElectronCrystal.from_space_group(
            cell_params,
            structure.space_group._native,
            np.ascontiguousarray(sites.fractional_xyz, dtype=np.float64).reshape(-1),
            np.ascontiguousarray(sites.occupancy, dtype=np.float64),
            np.ascontiguousarray(sites.u_iso_angstrom2, dtype=np.float64),
            np.ascontiguousarray(sites.anisotropic_mask, dtype=np.bool_),
            np.ascontiguousarray(sites.u_aniso_cif_angstrom2, dtype=np.float64).reshape(-1),
            species,
            float(coordinate_tolerance),
        )
        return cls(native)

    def calculate_saed(
        self,
        *,
        beam: ElectronBeam,
        orientation_crystal_to_lab: ArrayLike,
        incident_direction_lab: ArrayLike,
        foil_normal_lab: ArrayLike,
        max_g_inv_angstrom: float,
        max_excitation_error_inv_angstrom: float,
        thickness_angstrom: float,
        dynamical: bool = True,
        max_beams: int = 96,
    ) -> SaedPattern:
        """Simulate kinematical thin-foil or many-beam Bloch-wave dynamical SAED."""

        if not isinstance(beam, ElectronBeam):
            raise TypeError("beam must be an ElectronBeam")
        orientation = np.asarray(orientation_crystal_to_lab, dtype=np.float64)
        if orientation.shape != (3, 3):
            raise ValueError("orientation_crystal_to_lab must have shape (3, 3)")
        incident = np.asarray(incident_direction_lab, dtype=np.float64)
        foil_normal = np.asarray(foil_normal_lab, dtype=np.float64)
        if incident.shape != (3,) or foil_normal.shape != (3,):
            raise ValueError("incident_direction_lab and foil_normal_lab must have shape (3,)")

        (
            coupled_beam_count,
            hkl,
            g_lab,
            d_spacing,
            two_theta,
            s_g,
            f_sq,
            xi_g,
            intensity,
            double_diff,
        ) = self._native.calculate_saed(
            beam.wavelength_angstrom,
            orientation.tolist(),
            incident.tolist(),
            foil_normal.tolist(),
            float(max_g_inv_angstrom),
            float(max_excitation_error_inv_angstrom),
            float(thickness_angstrom),
            bool(dynamical),
            int(max_beams),
        )
        for array in (
            hkl,
            g_lab,
            d_spacing,
            two_theta,
            s_g,
            f_sq,
            xi_g,
            intensity,
            double_diff,
        ):
            array.flags.writeable = False
        return SaedPattern(
            coupled_beam_count=int(coupled_beam_count),
            hkl=hkl,
            g_lab_inv_angstrom=g_lab,
            d_spacing_angstrom=d_spacing,
            two_theta_deg=two_theta,
            excitation_error_inv_angstrom=s_g,
            kinematical_f_squared_angstrom2=f_sq,
            extinction_distance_angstrom=xi_g,
            intensity=intensity,
            is_dynamical_double_diffraction=double_diff,
        )


__all__ = [
    "ELECTRON_ELASTIC_DESCRIPTOR",
    "ELECTRON_TABLE_PROVENANCE",
    "ElectronBeam",
    "ElectronElastic",
    "ElectronSpeciesMetadata",
    "PreparedElectronCrystal",
    "PreparedElectronElastic",
    "SaedPattern",
    "blackman_two_beam_factors",
    "electron_species_metadata",
]
