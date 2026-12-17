# Changelog

All notable changes to PhaseSmith will be documented here. The project is
pre-release; compatibility may still change deliberately between minor
development versions.

## Unreleased

- Add merging and space-group residual-bias diagnostics (Henn, Macchi, Kuļikovs &
  Rekis, *J. Appl. Cryst.* 2026, **59**, 2060–2073) across
  `phasesmith-single-crystal` and `phasesmith-workflows`:
  - Added `ResidualBias`, `residual_bias`, `intensity_residual_bias`, and
    `null_signal_bias`, plus `negative` and `min_i_over_sigma` fields on
    `MergingBin` (`#[non_exhaustive]`) and `MergingOverall`.
  - Added `absence_bias: Option<ResidualBias>` to `space_group_search::Evidence`
    (note: adding a field to `Evidence` without `#[non_exhaustive]` is an API
    change for exhaustive struct literals/destructuring).
  - Updated `local_background` clipping, residual RMS, and `MODEL` flagging
    under the default `PixelVariance::CountsOrBackground` to use model-expected
    background variance instead of observed-count variance (eliminating asymmetric
    Poisson upper-tail clipping bias), and routed profile-path frame extraction
    (`profiles::extract_frame_with`) through `options.noise.variance.model()`.
- Add neutral-atom Lobato--Van Dyck (2014) elastic electron scattering factors
  (`PreparedElectronScattering`, `BuiltInScatteringModel::ElectronElastic`),
  CODATA 2022 relativistic electron beam kinematics (`ElectronBeam`), Blackman
  two-beam dynamical powder factors (`blackman_two_beam_factor`), and thin-foil
  kinematical and many-beam Hermitian Bloch-wave dynamical SAED simulation
  (`PreparedElectronCrystal`, `phasesmith.electron`).
- Improve Python typing and runtime robustness: add `TYPE_CHECKING` imports and
  `__dir__` to `phasesmith.single_crystal`, type `phasesmith.io.hdf5` and
  `phasesmith.io.numeric_archive`, stream SHA-256 hashing with explicit UTF-8
  metadata I/O in `ReductionCache`, and propagate `OperationCancelled` /
  `MemoryError` directly through `phasesmith.automation`.
- Polish Rust core and single-crystal rough edges: clamp `ShapeEstimate.box_size`
  to `5..=101` (matching `MeasureOptions::check`), validate `Options` before
  sample counts in `grains::find`, symmetrize `grains::misorientation` and
  `Candidate::better_than` cell-tie tolerance, re-export
  `accumulate_cw_contributions_with_accuracy` at the `phasesmith-core` root,
  skip scratch allocation in `smooth_bruckner` for zero-iteration/no-op calls,
  implement `Debug` on `ExecutionContext`, and deduplicate blocked-normal tests.
- Mark `PowderSticks.two_theta_deg` and `PowderSticks.integrated_intensity`
  arrays returned by `calculate_powder_sticks_batch` as read-only
  (`writeable = False`), matching other immutable PhaseSmith result arrays.
- Optimize hot numerical and Python batch paths while preserving exact bitwise
  determinism: avoid eager key/table cloning in `StructuralPreparationCache` /
  `PreparedNumerics`, flip parallel CW/TOF and dense structural-TOF Jacobian
  reduction loops to unit-stride row order, iterate unique point-group rotations
  in `SpaceGroup::reflection_orbit`, filter systematic absences and angular
  ranges before reflection-family allocation in `PreparedReflectionGenerator`,
  detach the GIL during `NativePreparedReflectionGenerator::new`, and cache
  generators per space group / strip unused metadata with chunked workers in
  `calculate_powder_sticks_batch`.
- Update `THIRD_PARTY_NOTICES.md` and `THIRD_PARTY.md` to match locked crate
  versions (`zip 9.5.1`, `flate2 1.1.9`) and current module paths, refresh 0.9
  documentation and `mkdocs.yml` navigation, bump `pyproject.toml` development
  status to `4 - Beta`, archive `IMPLEMENTATION_PLAN.md`, remove two committed
  crash tracebacks, and replace hardcoded developer home paths in benchmark
  scripts and active docs with portable env-var/CLI inputs.
- Centralize Rust workspace dependencies in `[workspace.dependencies]`, enable
  Cargo's MSRV-aware `resolver = "3"`, relax exact `=` pins on non-provenance
  external crates (`sha2`, `zip`, `rustfft`, `ndarray`, `hdf5-*`) while keeping
  `moyo = "=0.15.0"` pinned to `SPACE_GROUP_DATABASE_PROVENANCE`, re-export
  `lattice_symmetry` and `measurement` on the `phasesmith` facade, quiet library
  stdout/stderr side effects in `single_crystal_files` and
  `phasesmith-workflows`, and bound `single_crystal_files` PONI (1 MiB) and JSON
  (64 MiB) host reads.
- Move citrate benchmark scripts that import `phasesmith.validation` out of
  `oracle/scripts/` into `benchmarks/`, enforce oracle isolation across all
  `oracle/scripts/*.py`, align `CITATION.cff` with `scripts/release_version.py`,
  and tighten CI `--locked`, feature-matrix, and `cmake` setup.
- Isolate all remaining detached PyO3 numerical bindings from concurrent Python
  buffer mutations by copying NumPy inputs into owned Rust snapshots before
  releasing the GIL.
- Harden core, crystallographic, engine, and single-crystal numerical
  boundaries against integer overflows (`determinant_i32`, anisotropic HKL
  transforms, metric RREF), small-`tail_log` TOF normalization cancellation,
  subnormal/underflow `NaN`/`+inf` outputs, `row_search` and `physical_fields`
  panics, and unbounded pre-validation allocations.
- Make Python `save_bundle` overwrites and native `write_numeric_npz` writes
  atomic/rollback-safe, switch `phasesmith-io` file readers from `metadata`
  pre-checks to bounded `.take(...)` reads, cap upfront ZIP buffer allocation
  in `phasesmith-persistence`, and enforce streaming size limits on Python ZIP
  reads.

## 0.9.0

- Calculate ordered batches of monochromatic X-ray powder sticks with
  `calculate_powder_sticks_batch`. Each worker evaluates one structure at a time.
  The default uses up to four threads. [Usage and timings](docs/batch-powder-sticks.md)
- Powder reflection generation skips equivalent indices earlier and prepares
  systematic-absence checks once per generator.

- Strict CIF import resolves rounded riding-hydrogen geometry, preserves
  explicitly vacant duplicate site rows and verifies the abbreviated Fdd2
  name against independently declared symmetry.

- Strict CIF import resolves repeated atom labels when deposited bonds, angles
  and equivalent isotropic displacements uniquely identify the sites. It also
  recognizes exact redundant tensor rows on fully occupied disorder sites.

- Strict CIF import recognizes the C-centered, unique-c setting of space
  group 4 deposited in COD 1556109 and checks it against the listed operations.

- Strict CIF import preserves unreferenced repeated atom labels on distinct
  sites and mixed-occupancy positions, with collision-free IDs and a warning.

- Strict CIF import reads centered and shifted-origin settings, exact decimal
  symmetry translations, and fractional oxidation-state identifiers. It
  distinguishes empty atom tables from resolved structures and recognizes
  symmetry-equivalent cell parameters printed at different precisions.

- Preserve the axes and origin specified by CIF Hermann–Mauguin symbols,
  including short alternate settings such as `P b n m`. Resolve uppercase
  and lowercase atom types and label prefixes to canonical elements and
  scattering identities while preserving explicit source type strings.

- CIF import preserves a declared conventional setting when its International
  Tables number agrees. The reader also accepts explicit origin choices
  (`:1` and `:2`), historical double-glide names such as `Aba2`, and uppercase
  coordinates in symmetry operations.

## 0.8.5

Release date: 2026-11-16.

- Add `measurement` to `phasesmith-single-crystal` (feature `grains`):
  prediction and intensity measurement for refined lattices with no cell
  prior, space group or recipe. `predict` lists every centring-allowed
  reflection to a resolution limit crossing the Ewald sphere inside the scan
  on the detector, with its rocking window and `AXIAL`/`PARTIAL`/`HIDDEN`
  flags (optional visibility test); `crossings` is the underlying
  enumeration. `measure` streams the frames once through a `FrameReader`
  (parallel, at most `workers` frames held, progress and cancellation through
  a `Monitor`), sums a shoebox per reflection over its window with a local
  background plane and counting-statistics σ, flags edge, masked, saturated,
  overlap (any lattice), background, boundary, model, partial, hidden and
  no-data reflections, keeps weak and negative intensities, and attaches
  per-frame sums, the Lorentz–polarisation corrections and crystal-frame beam
  directions. Several lattices are measured in one pass. With
  `ProfileOptions` the same shoeboxes are profile fitted (a learned profile
  bank on a data-derived grid, teachers by I/σ, no space group); summation
  results do not change. `estimate_shape`, `estimate_shape_from_partials` and
  `estimate_rocking_from_tracks` derive the rocking width and spot size;
  `lorentz_polarization`, `polarization_factor` and `ray_geometry` expose the
  corrections with the polarisation fraction as a parameter;
  `merging_statistics` and `merge` give R_int, R_meas, redundancy and
  completeness overall, by resolution shell and by I/σ. See
  `docs/measurement.md`.
  `Noise::variance` (`PixelVariance`) chooses the pixel variance of the
  summation σ: `CountsOrBackground` (default, unbiased for photon counting)
  or `FlooredAtOne` (the one-count² floor of `local_background::extract`).
  `measure` applies the exclusions of its own scan (`PARTIAL`, `HIDDEN`);
  `MeasureOptions::max_pairs` sets the reflection–frame pair budget;
  `merging_statistics` leaves out observations beyond `d_min`
  (`MergingStatistics::beyond_d_min`) and starts the shells at the largest
  possible d when a lattice is given. `MeasureOptions::workers` defaults to 0:
  the caller's rayon pool. `error_kind` tells cancellations and frame-read
  failures from other errors; `PROFILE_FLAG_NAMES` names the profile flags;
  `ShapeEstimate::at_step_floor` marks a width at the step floor; `usable()`
  and `profile_usable()` require a finite Lorentz–polarisation correction.
- Add `LatticeSystem::holohedry`, `Bravais::holohedry`,
  `LatticeSystem::laue_symbol`, `transform_index` and
  `equivalent_representative` to `lattice_symmetry`: the point-group
  operations of each holohedry in the conventional setting.
- `spots::local_background::extract` no longer allocates two full-image
  coverage arrays per call; a box-local index gives bit-identical results.
- The native single-crystal workflow now calls the shared prediction, ray
  geometry and Lorentz–polarisation code (results bit-identical).
- `spots::profiles::Grid`, `Execution`, `LearningExecution` and
  `FitExecution` implement `Debug` and `PartialEq`.
- Add `lattice_symmetry` to `phasesmith-single-crystal` (feature `grains`):
  - `search` finds every one of the 14 Bravais types whose metric a lattice
    fits, from any primitive basis: Niggli reduction (Křivý & Gruber, with
    Grosse-Kunstleve et al. tolerances), conventional axes from small
    integer combinations of the Niggli basis, centring derived from the
    cosets of the lattice in the conventional cell (supercells with a
    higher metric are never reported), lengths, angles and Le Page
    obliquities within `SearchOptions` (defaults 1 % and 1°). Each result
    gives the integer transform, the conventional basis in a documented
    standard setting, the measured and constrained cells, an idealized basis
    and the deviations; highest symmetry first, aP always present. Settings
    of different (pseudo-)symmetry elements compete by deviation, settings of
    one element by length, so pseudo-symmetric lattices keep their exact
    setting.
  - `refine_cell` fits the orientation and the free cell parameters of a
    lattice system (1 to 6) to indexed reciprocal positions, with standard
    uncertainties of the cell and volume from the fit covariance; `index`
    assigns conventional indices that the centring allows. `refine_cell`
    rejects a left-handed start and indices the centring forbids.
  - Also public: `niggli`, `cell_parameters`, `cell_basis`, `constrain_cell`,
    `Bravais`, `Centring` and `LatticeSystem`. See
    `docs/lattice-symmetry.md`.

## 0.8.4

Release date: 2026-11-15.

- Add `grains::Options::merge_angle` (degrees, default 0: off),
  `grains::merge_domains` and `grains::misorientation`. Discovered lattices
  with the same cell (in any setting) whose orientations all differ by at most
  `merge_angle` are merged on the training positions: refined as one lattice,
  refit jointly, and kept merged when that lattice explains at least 85 % of
  the positions its parts explain. A crystal with a few tenths of a degree of
  mosaic spread could otherwise come out as two lattices, which the
  shared-support duplicate checks cannot see. The 85 % rule only requires one
  lattice to hold both within the reciprocal tolerance, so `merge_angle` is
  what separates mosaic domains from close grains of one phase. `discover` and
  `find` apply the merge when `merge_angle` is positive; `merge_domains` also
  reports how many lattices each result replaces and the largest
  misorientation between them. Defaults and the single-crystal workflow are
  unchanged.

## 0.8.3

Release date: 2026-11-15.

- Evaluate the second spot-detection pass locally when the first pass's sums
  are exact (integer values and variances, absolute totals below 2^53) and
  strong pixels are few. Each first-pass strong pixel removes its count, value
  and variance from the pixels in its annulus; only those pixels are
  reclassified. Results are bit-identical to the full rebuild.
  - The local pass runs while `strong × annulus` is at most an eighth of the
    pixels; otherwise the full rebuild runs, as it does for non-exact sums.
    So frames with many strong pixels or large radii are not slower: on a
    2068×2162 frame, 1 % or 5 % zingers or radius 64 cost the same as the
    rebuild (about 41–49 ms for both passes).
  - At 0.01 % strong pixels both passes take 26 ms instead of 41 ms. On the
    144 unmasked frames of a recorded Eiger scan, detection takes 4.6 s
    instead of 6.5 s, with identical spots.
  - A summed-area table of the strong pixels was measured as an alternative
    and was about 2.5× slower than the rebuild.
  - The rebuild stays available as `spots::detect_two_pass` (hidden from the
    docs, for verification and timing). The new `detect` benchmark covers
    sparse spots, dense zingers and a 64-pixel radius.
- Add `spots::detect_components` (both passes and every 8-connected component,
  with tight bounds and pixel count) and `spots::measure_components` (size
  rules, padding, extraction, LARGE flag, `max_spots`). `detect` is exactly
  the two in sequence, so a host can change `min_pixels` without detecting
  again; `Bounds::expanded` is now public. `detect`'s output is unchanged.
- Expose native multi-grain lattice discovery as
  `phasesmith_single_crystal::grains` (feature `grains`, in the default
  features and the facade). `discover`, `validate` and `find` need only
  reciprocal positions, a training partition and rotated controls; no cell
  prior, elements or structure search. The single-crystal workflow now calls
  them with `Options::default()`. Its results are bit-identical; the former
  literals (grid, maxima, directions, pairs, refinements, five rounds,
  tolerance, ambiguity, length/volume/condition bounds) are options with those
  defaults.
- `grains::Options` and `grains::Method` are `#[non_exhaustive]`; start from
  `Options::default()` and assign fields. `grains::Grain` stays exhaustive: it
  is the former `phasesmith_workflows::single_crystal::Grain`, re-exported
  there unchanged.
  With `Method::Both`, progress counts FFT rounds and then row groups in one
  range.
- Add opt-in grain discovery options, all off by default:
  - `max_grains` bounds the rounds, as in `find_grains`; five rounds cap a
    multi-grain cloud at five grains.
  - `round_controls` ranks each round's proposals by support beyond rotated
    controls and prefers a smaller cell on the same positions. The uniform
    expectation lets a supercell of a weaker grain win its round and hide
    that grain; in the new test, the defaults report two of three grains as
    supercells and the option finds all three.
  - `min_tight_fraction` requires withheld matches near the nodes. It rejects
    loose cells that pass the rotated-control rules on multi-grain DAC data.
  - `Method::Rows` follows `find_grains(method="rows")` (per-group inference,
    `_consolidate`); `Method::Both` pools FFT and row proposals.

## 0.8.2

- Upgrade the `zip` dependency of `phasesmith-persistence` and
  `phasesmith-validation` from 5.1.1 to 9.5.1 to address published zip
  security advisories. Public APIs and numerical kernels are unchanged.

## 0.8.1

- Refresh distributed example metadata and documentation. Public APIs and
  numerical kernels are unchanged.
- Preserve existing readiness diagnostics while updating one condition for
  current lint checks.

## 0.8.0

Release date: 2026-11-03.

- Remove the internal legacy Python facades: 67 top-level aliases, 85
  method-specific refinement aliases and 16 dataset-converter aliases. Use
  their owning modules; update internal benchmarks, tools and embedded Python
  in Rust differential tests. This deliberate
  0.8 cleanup supersedes the earlier 1.0 removal schedule, preserving current
  `__all__` exports, numerical behavior and portable data readers.

- Consolidate the three unpublished single-crystal implementation crates into
  `phasesmith-single-crystal`, with feature-selectable `spots`, `solution` and
  `row_search` modules. Preserve Rust facade paths and the Python API; HDF5 stays
  a separate adapter crate.
- Complete the NumPy-only single-crystal tutorial, native workflow configuration,
  result/error contracts, 0.8 migration guide and shared Rust/Python mathematical
  reference. Preserve historical validation and stated scientific limitations.
- Make legacy metric-coordinate scaling independent of BLAS buffer alignment.
  Use explicit matrix-axis Frobenius reductions in both the derivative chain and
  retraction, retaining the equation and exact training/held-out independence.
  Validate the Intel Accelerate trace, finite differences and a multi-reflection
  fit benchmark without widening tolerances.
- Make benchmark timeout cleanup and host-load metadata portable to Windows.
  Preserve frozen corpus/protocol JSON bytes across platform checkout line endings.
- Correct NumPy 1.26 serial/spawned positional-test startup: set numerical thread
  limits before NumPy loads in both parent and workers. Retain bitwise model and
  audit comparisons; no tolerance or numerical kernel changes.
- Verify public Rust package builds and strict documentation in the unpublished
  release workflow, and gate registry publishing on all distribution checks.
  Document first-publication requirements for the two new crate names. Include
  the canonical MIT license in every public crate archive and check its parity.
- Reconcile the detector research changes into the consolidated development
  baseline, retaining source identities, finite-support conventions and research
  qualifications in the integration audit.

- Expose the complete native HDF5-to-structure workflow to application hosts and
  the ordinary Python wheel. Share file protocols/output with the standalone
  example, release the GIL, report completed stages and use cooperative GUI
  cancellation. Preserve the numerical coordinator and search acceptance rules.
  Validate the Dioptas integration against fresh complete MgSiO3 runs.

- Add bounded native tensor/element recovery, known-centring phase maps and
  validated candidate-origin reuse. Respect the requested target for consensus
  stopping and use inversion evidence only to prefer plausible candidate models.
  Preserve acceptance criteria, rejected candidates and alternative groups;
  record staged recovery, performance and remaining failures on the same exposed
  matched-prior corpus, with SHELXT as a reference.

- Reuse initial candidate evaluations, identical reciprocal weights, fixed-site
  phases and unchanged orbit checks in native fitting. Defer redundant automatic
  phasing for numerically equivalent group descriptions while preserving the
  ambiguity and every acceptance gate. Retain direct thorough search and record
  paired fitting benchmarks and the same matched-prior corpus comparison.

- Add optional native Laue/centring priors for phase-map processing and candidate
  eligibility, retaining measured evidence and excluded settings. Guard automatic
  acceptance against unresolved symmetry and BIC-close alternatives. Preserve an
  existing approximation when a deeper pass remains unaccepted. Compare the fixed
  14-case corpus with identical symmetry priors for PhaseSmith and SHELXT; keep
  frozen inputs, outcomes and remaining failures explicit.

- Add explicit native fast/auto/thorough structure-search effort. Automatic effort
  tries the short coarse path first and spends full-resolution/broader work only
  after candidate rejection, preserving both passes and the remaining deadline.
  Cache phase transforms, prepare exact absence tests and buffer native archives.
  Measured MgSiO3 search is about 0.5 s with correct labelled recovery; general
  SHELXT speed/reliability parity is not implied.

- Add bounded native unknown-space-group assessment and search, preserving signed
  measurements, explicit Hall settings and untested alternatives. Reuse one P1
  map across model candidates and run independent starts in ordered workers.
  MgSiO3 recovers Pbca and Mg16 Si16 O48 with exact symmetry withheld;
  bounded coverage does not establish uniqueness.
- Add a typed Rust-only original-frame-to-structure-search coordinator and native
  HDF5/NPZ/CIF example. Preserve independent Python comparisons and explicit
  source, resource, callback and cancellation contracts. The MgSiO3 replay
  recovers the labelled structure; its final R1 differs beyond the frozen parity
  gate, retained and diagnosed in the native coordinator validation report.
- Clear repository-wide Ruff lint and formatting; preserve numerical golden data.
- Correct the Rust minimum to 1.89.0 to match the locked dependency graph and
  add an actual minimum-toolchain CI check. Freeze every named v1 search control
  literally, and reject silent SciPy fallback when native omega fitting is absent.
- Separate current documentation from historical evidence, add a single-crystal
  navigation section and development index, and archive the original long brief.


- Promote single-crystal diffraction to the normal package. Ordinary Python
  builds include native spot detection, masking, lattice/grain search, geometry,
  learned profile integration, empirical scaling and structure search. The
  canonical Python API is `phasesmith.single_crystal`, with explicit submodules
  and exports. Pre-release experimental import wrappers are removed after migrating Dioptas.
  Independent references live in `single_crystal.reference`; portable data
  schemas and explicit migrations remain supported.
- Enable the Rust facade's `single-crystal` capability by default. Keep focused
  `spots`, `solution`, `row-search` features, `--no-default-features`, optional
  bundled `hdf5`. Pre-release experimental Cargo feature names are removed. Prepare the implementation
  crates for publication alongside the facade.
- Add an explicit versioned element-search configuration. Preserve low-level
  algorithm defaults and record the named configuration's complete expansion.
  New solution summaries use `phasesmith.single-crystal-solution.v1`, with explicit
  v4/v5 migration and legacy summary output. Existing profile-case and reduction
  archive schemas remain readable and keep their historical identifiers.
- Include the measured external-data MgSiO3 raw-frame-to-search example with
  bounded native frame preparation and optional source-bound decoded caching.
  Large data remain external. The validated v23 workflow takes 18.56–18.65 s
  on the measured Apple M4 Pro and reproduces the v11 numerical results bitwise.

Structure search uses supplied cell/element priors and optional exact symmetry, and reports bounded
coverage and termination. Candidate polishing is internal to search and retains
its documented ADP-bound stagnation limitation. No standalone single-crystal
structure-refinement workflow or universal structure-recovery claim is added.

## 0.7.0

- Make the independent Python FCJ and wavelength-component reference use scalar
  angular math to avoid NumPy 1.26 AVX-512 rounding differences amplified by
  narrow peaks. Keep native kernels and all numerical tolerances unchanged.

This release includes the unreleased 0.6 namespace changes below; 0.5.0 was the
previous published release.

- Restore complete fixed FCJ axial derivatives in native Rietveld results by
  retaining them in the existing fused passes. Returning the accepted state
  does not add a profile evaluation after a runtime limit.
- Validate persisted profile-accuracy policies through refinement options and
  checkpoints. Reject oversized unsigned CW/TOF Pawley HKLs before signed
  conversion, and correct stale native-persistence documentation.
- Support validation integration on both NumPy 1.26 and 2.x, with a dedicated
  minimum-version CI job.
- Correct the FCJ geometric Jacobian and powder Friedel-family averaging.
  Include optional profile-accuracy and empirical Gaussian-width controls.

- Fix Pawley stagnation at tiny composed-width boundary steps using relative
  feasibility checks, retaining the existing convergence certificates. Cache
  constraint norms without changing numerical results. Resolve installed Pawley
  validation manifests and oracle fixtures from caller-provided paths.

- Verify CW Rietveld stopping independently of damping and share one bounded
  recovery trial allowance across coordinates. Preserve truthful stagnation,
  caller runtime guards, physical bounds and scientific acceptance gates.
  Cover the canonical native QARR entry point in real-data regression tests.

- Ship the PhaseSmith agent skill with the Python distribution, expose
  `phasesmith skill --path` and `--print`, and publish generated documentation
  from its canonical instructions. Add scientific references for experimental
  context, identifiable recipes, fit interpretation, and QPA; check resource
  parity, documentation drift, and the offline advisor example during testing.

- Add native CW and single-/multi-bank TOF Pawley refinement with bounded/tied
  family areas, analytical shared-cell and bank-local profile/background chains,
  dense and matrix-free solving, diagnostics, cancellation and exact accepted-state
  restart. CW supports fixed detected-area spectra. Add independent NumPy references,
  measured CW/spectrum/TOF gates and pinned external comparisons with explicit
  profile-model limits. Provide Python/Rust examples, standalone CW v2/TOF v1
  codecs, lossless mixed native format-7 bundles and backward migration.

- Harden explicit external-validation downloads with three bounded HTTPS
  attempts, short backoff, and a 120-second per-attempt timeout while retaining
  atomic writes and exact pinned-size and SHA-256 verification.

- Reconcile the 0.6 namespace cleanup with the integrated Pawley API. Keep all
  0.5 compatibility aliases until 1.0 and preserve earlier API snapshots.

Known limits remain: the frozen QARR 1h bounded-workflow gate fails; strict
GSAS-II Pawley profile equivalence remains false because of documented FCJ
quadrature and finite-cutoff differences. Matrix-free Pawley omits global
rank/covariance, and hard-support convergence claims are local. Restoring the
complete FCJ derivatives costs about 6–10% (up to 10.3%) in the measured complete
FCJ refinements; these shared-desktop measurements are not performance
guarantees. See the [0.7 release review](docs/release-candidate-0.7.md) for the
validation evidence and measurement conditions.

## 0.6.0

Unpublished development milestone, included in 0.7.0.

- Align aggregate Python namespaces with their documented ownership before
  1.0. `phasesmith.refinement` now exports shared refinement infrastructure and
  named method modules instead of flattening Le Bail, Rietveld, workflow, and
  TOF entry points into ambiguous names such as `refine`. `phasesmith.io` now
  exports general readers and named adapter modules rather than validation-
  dataset converters.
- Move automation, file-adapter, readiness, and reporting names out of the
  top-level `phasesmith` export set. Module-qualified replacements are the
  durable paths. Explicit old imports remain warning-backed compatibility
  aliases for the 0.6 release and are scheduled for removal in 1.0; see the
  0.6 migration guide.
- Record deterministic measured-pattern peak picking as a future public
  post-1.0 roadmap target. The detector is explicitly separate from
  known-structure reflection generation, HKL indexing, and database phase
  identification; no peak-picking implementation or private validation helper
  is exposed here.
- Add an opt-in, checksum-pinned opXRD robustness campaign with a fixed
  14-pattern stratified selection, explicit grid and negative-count boundaries,
  independent background diagnostics, five residual measures, three disclosed
  structural common models, position-first zero alignment, parameter-
  plausibility warnings, and an isolated exact-revision GSAS-II comparison.

## 0.5.0

- Declare and continuously test CPython 3.14 support while retaining the
  CPython 3.11 ABI3 wheel baseline and Python 3.11--3.13 compatibility.
- Add a provider-neutral AI automation boundary for persisted Rietveld
  projects: strict versioned workflow and recipe-proposal records, read-only
  byte-bound planning, deterministic scientific guidance, caller-authorized
  cumulative stages, explicit plan-ID approval, stale-input rejection, bounded
  execution, real checkpoint continuation, structured errors, and auditable
  outputs. The new `phasesmith` CLI exposes schema, raw-input inspection,
  plan, run, resume, and report commands without adding an AI runtime
  dependency.
- Add a sanitized, versioned scientific advisor context; deterministic recipe
  lint findings; digest-bound post-run diagnostics for stages, parameters,
  identifiability, and residual structure; and accepted-state replanning with
  explicit parent/result/review lineage and a fresh approval boundary. Expose
  the additions through Python and the `lint-recipe`, `review`, and `replan`
  CLI commands.
- Add path-free advisor and review packets, structured human/model/software
  proposal provenance bound to the exact advisor packet and retained through
  lint, run, review, and replanning, plus stored-plan input for run/lint/resume
  so lineage-bound replans are executable through the CLI.
  Publish every automation JSON Schema through the CLI and reviewed static
  files, add a reusable PhaseSmith AI workflow skill, provide a runnable
  two-cycle offline example, and gate deterministic lint behavior with five
  synthetic scientific-risk cases.
- Export recipe validation independently of numerical evaluation and validate
  all stages against the complete initial selection and constraint graph before
  a staged workflow starts.

- Preserve the complete caller-owned constraint graph and maximum parameter
  authorization across Python staged Rietveld workflows. Every stage is now
  validated before numerical work, constraints that first become active in a
  later stage are restored from the original request, and a rejected later
  stage cannot silently narrow the next intelligent proposal.
- Add a deterministic pre-refinement readiness report that aggregates CIF
  diagnostics and provenance, discloses the active radiation, scattering,
  intensity-correction, and specimen-geometry models, and warns about model
  mismatches or high-risk joint parameter selections without mutating the
  request.
- Resolve the pre-1.0 API direction: direct H/eta remains a documented
  low-level mathematical primitive, support-block Jacobians remain the Python
  default, physical units remain canonical, and oracle fixtures or scattering
  tables require explicit provenance and redistribution review.
- Add a deterministic, versioned snapshot of all explicitly exported Python
  names, implementation targets, and callable signatures. Release metadata and
  live-package tests now reject unreviewed public-surface drift.
- Complete the external Unit-29 profile-transferability gate on the
  checksum-pinned IUCr ceria size/strain round robin. The existing empirical
  profile plus isotropic size/microstrain model transfers to the broadened
  holdout, while incomplete optics metadata continues to reject specialized
  profile-term promotion.

## 0.4.1

- Expose conventional human-facing HKL representatives for generated
  reflection families while retaining the existing canonical indices for
  calculation and stable identity. Representatives are selected only from the
  exact reciprocal orbit, so familiar cubic labels such as `100`, `311`, and
  `800` are shown without inventing invalid lower-symmetry permutations.
- Add complete Rust guides for bounded CIF import, measured X-ray/neutron
  Rietveld refinement, parameter staging, runtime budgets, checkpoint
  continuation, and result acceptance. Expand the public CIF API documentation
  with supported syntax, diagnostics, provenance, resource limits, and
  strict/permissive behavior.

## 0.4.0

- Add orthorhombic Stephens anisotropic microstrain broadening with explicit
  angstrom^-4 coefficients, analytical profile/position/cell derivatives,
  refinement and persistence support, an independent Python reference, and a
  pinned GSAS-II convention fixture. Other Laue classes remain explicitly
  outside this slice.
- Parallelize value-only structure-factor accumulation through the reusable
  bounded execution policy while preserving bitwise identity across thread
  counts. Add a public XRD-Rust comparison over realistic small, medium, and
  large structures; positions agree within floating-point precision and
  normalized intensity correlation remains above 0.9997.
- Parse general non-magnetic CIF Hall expressions through the pinned Moyo
  grammar instead of requiring an exact canonical-table spelling. Permissive
  CIF import now retains valid higher-priority symmetry while warning about an
  invalid secondary identifier, without guessing repairs for malformed symbols.
- Add a machine-readable, checksum- and revision-gated GSAS-II benchmark
  campaign that composes the existing real-data drivers without importing the
  oracle into PhaseSmith or silently regenerating reviewed results.
- Add the checksum-pinned sodium-dihydrogen-citrate/Si holdout and its
  March--Dollase preferred-orientation common subset. PhaseSmith and pinned
  GSAS-II pass all seven comparison gates while the richer deposited model
  remains explicitly outside the matched contract.
- Add the checksum-pinned anhydrous tripotassium-citrate/Si holdout, including
  exact pdCIF conversion, an independent native workflow, and a pinned GSAS-II
  comparison. The shared fixed-geometry model passes parity, while the 1.44 wt%
  Si displacement anchor is explicitly rejected as non-transferable and the
  richer deposited refinement remains a qualified reference.
- Add the checksum-pinned anhydrous trirubidium-citrate/NIST-Si holdout with its
  exact beam-spillover mask and source-deposited radius. PhaseSmith and pinned
  GSAS-II pass the fixed-profile parity gates, while independently rejecting
  the 2.15 wt% Si displacement anchor as non-transferable.
- Correct citrate validation records so `legacy_curve_poisson_rwp` is actually
  recomputed with Poisson weights rather than echoing the deposited-weight Rwp;
  regenerate all affected checked-in oracle artifacts.
- Add controlled isotropic and orthorhombic-Stephens ablations plus low-angle
  factorial, component, source-reflection, and source-axial audits for the
  citrate cases. These clear the converted rubidium structure, intensities, and
  physical FCJ geometry, reject empirical retuning of the reduced GSAS-II
  one-parameter profile, and document why no further production broadening term
  is justified by the remaining legacy-curve discrepancy.

## 0.3.0

- Add facility-neutral TOF powder boundaries for center/density columns, packed
  constant-step data, GSAS SLOG FXYE, and bounded legacy profile-function 1/3
  calibration adapters. POWGEN LaB6 and LANL nickel provide checksum-pinned
  acceptance cases without facility-name-triggered numerical behavior.
- Add atomic multi-bank TOF Le Bail refinement with shared analytical lattice
  motion, selected bank-local analytical instrument motion, joint
  lattice/instrument systems, rank and correlation diagnostics, cooperative
  cancellation, and exact accepted-state checkpoint continuation.
- Add structural TOF Rietveld calculation and refinement with typed bank
  geometry, the neutron TOF Lorentz correction, fused dense/JVP/VJP products,
  shared structure and cell parameters, bank-local scale/instrument/background
  parameters, bounded solving, and exact special-position restart semantics.
- Expose fixed-instrument, joint-geometry, and structural TOF workflows through
  immutable Python facades and versioned native project persistence. Add
  single- and multi-bank file composition with explicit selected ranges,
  incident normalization, upstream/sample corrections, background domains,
  ordered bank identities, and checksum-bound provenance.
- Validate structural TOF on real POWGEN LaB6 and three-bank LANL nickel data.
  The isolated pinned GSAS-II comparisons reproduce peak positions and profile
  chains at floating-point scale, exceed 0.99999 same-intensity pattern
  correlation, and agree on the nickel structural cell and Uiso within
  0.00004414 A and 0.00005306 A^2.
- Add offline fundamental-profile, Soller axial-divergence, and Gaussian
  spectral-passband calibration utilities together with independent laboratory
  XRD benchmarks and expanded Rowles, QARR, NIST, PbSO4, sucrose, and Echidna
  validation/oracle coverage.
- Treat PbSO4 X-ray final-polish `repeated_rejections` as safe bounded
  stagnation only after an accepted, materially improved state, while
  preserving the termination reason, accepted-state checkpoint semantics, and
  all scientific tolerances.
- Document the complete TOF equations, supported contracts, ORNL/POWGEN request
  boundary, cross-implementation refinement results, and explicit unsupported
  profile/calibration/correction scope.

The TOF implementation is facility-neutral within its declared profile,
calibration, reduction, and correction contracts. This release does not claim
support for unimplemented beamline-specific profiles or implicit absorption,
extinction, or texture models.

## 0.2.0

- Standardize refinement background composition as a fixed supplied baseline
  plus an optional analytical residual. Add CW Le Bail background state,
  checkpoint persistence, analytical columns, and deterministic weighted
  linear elimination; make TOF Chebyshev explicitly additive rather than a
  replacement.
- Rebuild the sucrose GSAS-II oracle comparison around one matched recipe:
  identical bin centers, fixed Smooth Bruckner array, constant residual,
  reflection set, cycle count, and explicit symmetric instrument parameters.
- Add native and Python staged effective-profile estimation from a dominant
  single phase, with fixed wavelength, optional bounded lattice alignment,
  conservative W/UVW/UVWXY selection, and explicit sample-broadening warnings.
- Add a typed native fixed-instrument TOF Le Bail workflow and promote the
  checksum-pinned POWGEN LaB6 pattern to a passing acceptance validation.
- Propagate quantitative phase-fraction covariance, persist the new Le Bail
  background state in format 13, and retain readers for earlier formats.
- Expand checksum-pinned validation with Echidna, NIST SRM 660c, QARR 1h, and
  POWGEN cases plus deterministic suite comparison and scheduled CI coverage.
- Add a docs.rs-native Rust guide hierarchy with compiled examples and a
  complete mathematical reference for profile calculation, crystallography,
  scattering, pattern/sample composition, backgrounds, refinement, and
  application-host integration.
- Expand all published component-crate landing pages and validate rustdoc with
  warnings denied in CI.
- Publish the same complete mathematical reference in the Python-facing Read
  the Docs site, link public Python modules to it, and enforce automatic
  rustdoc/MkDocs synchronization in CI.

## 0.1.0

- Initial typed Python API, public Rust facade, and native numerical kernels.
- Harden CI, oracle configuration, persistence v7 documentation, and local
  development validation.
- Add derivative guardrails and remove correction, TOF, FCJ, reflection, and
  structure-factor performance cliffs.
- Preserve guarded lattice-domain state in Rietveld checkpoints and make the
  quadratic Le Bail rank diagnostic opt-in.
