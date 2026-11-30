# Scattering models and data provenance

This document is the source ledger for built-in atomic scattering data. GSAS-II
is not a source for equations, coefficients, species names, or table contents.
It is used only as an external black-box comparison oracle.

## Public model boundary

Scattering is a reflection-batch calculation with API version 1. A provider
receives:

- stable typed species identities, including element, optional isotope, and
  optional charge/state;
- a contiguous one-dimensional array of
  `s = sin(theta) / wavelength = 1 / (2 d) = Q / (4 pi)` in inverse ångströms;
- an explicit probe/model identity.

It returns reflection-major complex amplitudes with shape
`(reflection_count, site_count)`, the derivative `df/ds` with the same shape,
an amplitude-unit label, and immutable provider provenance. The derivative is
required even when it is identically zero so later cell-derivative chaining
does not branch by model.

Built-in providers resolve and cache each unique species in Rust. A third-party
Python provider may implement the same versioned batch contract, but it is
called once for the complete species/reflection batch and never once per atom,
reflection, or profile sample. Providers are passed explicitly; there is no
global registry. Complex output supports explicit fixed anomalous X-ray offsets
and reserves the same interface for later interpolated anomalous or magnetic
models.

## Non-resonant X-ray form factors

The first X-ray model uses the Waasmaier--Kirfel five-Gaussian fit:

```text
f0(s) = c + sum(i=1..5) a_i exp(-b_i s^2)
df0/ds = -2 s sum(i=1..5) a_i b_i exp(-b_i s^2)
```

`f0` is real and measured in electrons. The source declares the fit valid for
`0 <= s <= 6 inverse ångströms`; evaluation outside that interval is an error,
not an undocumented extrapolation. At `s = 0`, neutral-atom values are checked
against the atomic number within the serialization accuracy of the source fit.

The committed table is generated from:

- upstream: XrayDB, <https://github.com/xraypy/XrayDB>;
- pinned commit: `663d2171bd301dc51dbe048cae459934e60347c2`;
- source file: `data_sources/waasmaeir_kirfel.dat`;
- source SHA-256:
  `047208c2e0e48808cc8a01eaf1e79cd133ba448c583d922ef162000771339089`;
- upstream status: the source file and database are dedicated to the public
  domain under CC0 1.0 by the upstream `LICENSE`;
- scientific source: D. Waasmaier and A. Kirfel, *Acta Crystallographica A*
  **51**, 416--431 (1995), DOI `10.1107/S0108767394013292`.

All neutral and ionic rows in that pinned source are retained with their exact
source labels. Public typed species resolve an ionic row only when a matching
state exists; there is no silent ionic-to-neutral fallback. Callers may select
the neutral model explicitly when that approximation is intended. Anomalous
`f' + i f''` is not part of this baseline model.

## Fixed X-ray dispersion offsets

`XrayFixedDispersion` composes the native non-resonant model with one
wavelength-specific, element-wise complex correction supplied explicitly by the
caller:

```text
f(s, lambda_fixed) = f0(s) + f'(lambda_fixed) + i f''(lambda_fixed)
df/ds = df0/ds.
```

The model stores finite offsets in electrons and requires a correction for every
element present in the structure. It does not ship or interpolate an absorption-
edge database, infer photon energy, or silently fall back when an element is
missing. This keeps numerical provenance with the input dataset while allowing
Rust to add the fixed real and imaginary columns inside the fused structural
batch. The sign convention is the conventional crystallographic
`f = f0 + f' + i f''`; callers using a source with the conjugate convention must
convert it explicitly.

## Coherent neutron nuclear scattering

The first neutron model uses the real bound coherent nuclear scattering length
`b_c` in femtometres. For this baseline model,

```text
f(s) = b_c
df/ds = 0
```

Natural-abundance element rows and isotope rows are separate identities.
Deuterium and tritium are canonicalized as hydrogen isotopes 2 and 3. Missing
isotopes are errors; the resolver never substitutes a natural-abundance value.
Rows marked energy-dependent by the source are retained with a flag but are
rejected by the constant model. A future wavelength-dependent provider must
model them explicitly. Absorption, incoherent scattering, magnetic scattering,
and resonant interpolation are outside this slice.

The committed table is generated from:

- upstream: `periodictable`,
  <https://github.com/python-periodictable/periodictable>;
- pinned commit: `182ef63a9ec118ef725aae5bb81860f4ba0fb573`;
- source file: `periodictable/nsf.py`, embedded `nsftable`;
- source SHA-256:
  `47c5f841100c91fb1d063be9503d0a1bc35a80ae1e9d0791f387ad05e5589ed9`;
- upstream status: `nsf.py` explicitly declares itself public domain and the
  repository license declares `periodictable` public domain;
- source ledger: the upstream file records the selected Rauch/Sears tables and
  per-entry literature updates, including uncertainty and energy-dependence
  notes. Those notes remain upstream provenance; the generator does not infer
  replacement values.

The generated native record retains the source value, standard uncertainty
when present, natural/isotope identity, and energy-dependent flag. Only the
real `b_c` value participates in this baseline amplitude.

## Neutral-atom elastic electron scattering

The built-in elastic electron model uses the Lobato--Van Dyck five-term
hydrogenic rational fit for neutral atoms (`Z = 1..103`, `H`..`Lr`):

```text
q = 2 s = 1 / d
f_e^(0)(s) = sum(i=1..5) a_i (2 + b_i q^2) / (1 + b_i q^2)^2
df_e^(0)/ds = -8 s sum(i=1..5) a_i b_i (3 + b_i q^2) / (1 + b_i q^2)^3
```

`f_e^(0)(s)` is real and measured in ångströms (`Å`), obeying both finite
zero-angle atomic polarizability limits at `s = 0` and exact asymptotic
Rutherford/Mott--Bethe `1 / s^2` decay at large `s` without a `6 Å⁻¹` upper
cutoff. At accelerating voltage `U`, relativistic kinematics scales elastic
electron scattering amplitudes and `df_e/ds` by the Lorentz factor
`gamma = 1 + e U / (m_e c^2)` (`PreparedElectronScattering::with_relativistic_gamma`).

The committed table (`ELECTRON_TABLE_FNV64 = 0x1a2da3f3c05bfb18`, 103 rows) is
generated from:

- upstream: `diffBloch`,
  <https://github.com/Differentiable-Electron-Crystallography/diffBloch>;
- pinned commit: `745a7579c51ff3b39a02496c11de1ef177320ded`;
- source file: `src/diffBloch/core/data/lobato.json`;
- source SHA-256:
  `60bd24a19d4fb7eac18d22785895529e5c3e05249bff6a02433c323de850b7d9`;
- upstream status: MIT license;
- scientific source: I. Lobato and D. Van Dyck, *Acta Crystallographica A*
  **70**, 636--649 (2014), DOI `10.1107/S205327331401643X`.

In `phasesmith-crystallography::electron`, this elastic scattering kernel is
paired with CODATA 2022 relativistic electron kinematics (`ElectronBeam`),
exact thin-foil excitation-error `sinc^2(pi t s_g)` shape factors, many-beam
Hermitian Bloch-wave dynamical selected-area electron diffraction
(`PreparedElectronCrystal` / `PreparedSaedOrientation`), and Blackman two-beam
dynamical crystallite-thickness corrections (`blackman_two_beam_factor`).

## Deterministic generation

`tools/generate_scattering_tables.py` accepts three local upstream checkouts
(`--xraydb`, `--periodictable`, and `--diffbloch`). It verifies commit IDs and
source checksums, parses only the named source records, normalizes stable keys,
rejects duplicates or malformed numbers, and writes deterministic Rust tables.
Generated files carry their origin and must not be edited by hand. Regeneration
is an explicit maintainer action; normal builds and tests need neither upstream
project nor network access.

Tests independently parse compact authored coefficient cases and compare the
Rust equation and derivative against NumPy. Table-integrity tests check row
counts, unique keys, source metadata, known species, exact serialized values,
zero-angle limits, isotope separation, and rejection of missing or
energy-dependent species. The full-table checksum is local to the generated
file so accidental edits cannot be hidden by loosening numerical tolerances.

## Public provider and execution contract

`ScatteringSpecies` stores probe-independent element, isotope, and charge
identity plus an optional exact X-ray table key for specialist states such as
`Cval`. `species_from_structure()` preserves those fields from typed CIF atom
sites. There is no label-based chemical guessing in the numerical core.

`XrayNonResonant.prepare(species)` and `NeutronNuclear.prepare(species)` resolve
and deduplicate exact native rows once. Their `evaluate(s)` methods return
immutable complex matrices and analytical `df/ds`, both reflection-major with
shape `(reflection_count, site_count)`. The generic
`evaluate_scattering_provider(provider, context)` boundary validates provider
API version, probe/unit descriptor, result type, descriptor identity, and
matrix shape. A user provider receives the complete batch in one call; it is
never invoked once per atom or reflection by library orchestration.

## Validation and performance

The source/license decision, checksum-verifying generator, generated native
tables, Rust prepared kernels, PyO3 boundary, typed Python providers, compact
independent NumPy reference, and focused tests are implemented. The generated
tables contain 211 exact X-ray states, 367 neutron natural/isotope records, and
103 neutral-atom Lobato–Van Dyck electron rows (`H`..`Lr`).
Tests cover table fingerprints, exact ionic/isotope resolution, missing and
energy-dependent identities, fit limits, independently authored coefficient
comparisons, centered finite differences, immutable arrays, structure identity
mapping, and third-party provider compatibility checks.

The lookup and deduplication review confirms that exact label resolution occurs
only during preparation. A 20,000-reflection by eight-site release benchmark
evaluating values and derivatives together measured approximately 1.09 ms for
the X-ray model and 89 microseconds for the constant neutron model on the
development machine. These figures are baselines, not cross-machine promises.
The optimized public Python boundary measured approximately 1.61 ms and
0.65 ms respectively for the same shapes, including NumPy complex-array
construction and immutable result validation. The final quality gate passes 46
Rust tests and 317 normal Python tests; external-oracle tests remain opt-in so
the normal package has no GSAS-II dependency.
