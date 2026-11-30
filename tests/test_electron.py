from __future__ import annotations

import numpy as np
import phasesmith
from phasesmith import electron


def _diamond_silicon() -> phasesmith.CrystalStructure:
    sg = phasesmith.io.space_groups.space_group_by_number(227).space_group
    # Origin choice 2 of Fd-3m places Si at Wyckoff 8a (1/8, 1/8, 1/8)
    return phasesmith.CrystalStructure(
        "si",
        "Silicon",
        phasesmith.UnitCell(5.4309, 5.4309, 5.4309, 90.0, 90.0, 90.0),
        sg,
        (
            phasesmith.AtomSite(
                "si1",
                "Si1",
                "Si",
                "Si",
                (0.125, 0.125, 0.125),
                u_iso_angstrom2=0.005,
            ),
        ),
    )


def test_electron_beam_round_trips_voltage_and_wavelength() -> None:
    beam = electron.ElectronBeam.from_voltage_kv(200.0)
    assert np.isclose(beam.wavelength_angstrom, 0.02507934, rtol=1e-6)
    assert np.isclose(beam.relativistic_gamma, 1.3913902, rtol=1e-6)
    inverted = electron.ElectronBeam.from_wavelength_angstrom(beam.wavelength_angstrom)
    assert np.isclose(inverted.voltage_kv, 200.0, rtol=1e-12)


def test_blackman_factors_obey_limits_and_finite_differences() -> None:
    a = np.array([0.0, 0.4, 2.5, 18.0, 80.0])
    c, dc = electron.blackman_two_beam_factors(a)
    assert c[0] == 1.0
    assert dc[0] == 0.0
    assert np.all(np.diff(c) < 0.0)
    step = 1e-5
    mid = np.array([0.4, 2.5, 18.0, 64.0])
    _, dc_mid = electron.blackman_two_beam_factors(mid)
    c_plus, _ = electron.blackman_two_beam_factors(mid + step)
    c_minus, _ = electron.blackman_two_beam_factors(mid - step)
    np.testing.assert_allclose(dc_mid, (c_plus - c_minus) / (2.0 * step), rtol=2e-6, atol=1e-8)


def test_diamond_silicon_saed_double_diffraction_and_gjonnes_moodie_extinction() -> None:
    structure = _diamond_silicon()
    crystal = electron.PreparedElectronCrystal.from_structure(structure)
    beam = electron.ElectronBeam.from_voltage_kv(200.0)

    # [110] zone axis along +x in lab coordinates
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    orient_110 = np.array(
        [
            [inv_sqrt2, inv_sqrt2, 0.0],
            [-inv_sqrt2, inv_sqrt2, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    kin_110 = crystal.calculate_saed(
        beam=beam,
        orientation_crystal_to_lab=orient_110,
        incident_direction_lab=[1.0, 0.0, 0.0],
        foil_normal_lab=[1.0, 0.0, 0.0],
        max_g_inv_angstrom=1.6,
        max_excitation_error_inv_angstrom=0.05,
        thickness_angstrom=500.0,
        dynamical=False,
    )
    dyn_110 = crystal.calculate_saed(
        beam=beam,
        orientation_crystal_to_lab=orient_110,
        incident_direction_lab=[1.0, 0.0, 0.0],
        foil_normal_lab=[1.0, 0.0, 0.0],
        max_g_inv_angstrom=1.6,
        max_excitation_error_inv_angstrom=0.05,
        thickness_angstrom=500.0,
        dynamical=True,
        max_beams=64,
    )
    assert not np.any((kin_110.hkl == [0, 0, 2]).all(axis=1))
    idx_002_dyn = int(np.where((dyn_110.hkl == [0, 0, 2]).all(axis=1))[0][0])
    assert dyn_110.intensity[idx_002_dyn] > 1e-3
    assert bool(dyn_110.is_dynamical_double_diffraction[idx_002_dyn])
    assert np.isclose(np.sum(dyn_110.intensity[: dyn_110.coupled_beam_count]), 1.0, atol=1e-10)

    # [001] zone axis along +x: (020) is Gjønnes-Moodie extinguished even dynamically
    orient_001 = np.array(
        [
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ]
    )
    dyn_001 = crystal.calculate_saed(
        beam=beam,
        orientation_crystal_to_lab=orient_001,
        incident_direction_lab=[1.0, 0.0, 0.0],
        foil_normal_lab=[1.0, 0.0, 0.0],
        max_g_inv_angstrom=1.6,
        max_excitation_error_inv_angstrom=0.05,
        thickness_angstrom=500.0,
        dynamical=True,
        max_beams=64,
    )
    idx_020 = int(np.where((dyn_001.hkl == [0, 2, 0]).all(axis=1))[0][0])
    assert dyn_001.intensity[idx_020] < 1e-20
    assert not bool(dyn_001.is_dynamical_double_diffraction[idx_020])
