# P03 reference projected-residue qualification — 8 December 2026

Candidate alpha7/a7, based on accepted/published P02 source5caeee1. This package
stops for scientific/API review; P04/P05 and acceleration remain unimplemented.

## Implementation and contracts

`FixedResidueProjection` owns distinct dimensionless `SourceBasis` and
`ObservationBasis` collections, explicit sesquilinear pairing and a declared
fixed-profile premise. Its `project` method nests independent quad-rs source and
observation integration of the full physical point residue. It never calls P01
factors. Interior equal-depth nodes use qualified P02 regular residues.

Python `GuidedBetaGreen.project_residue` reuses those existing basis types and
returns readonly complex128 M×N arrays, named quadrature evidence and retained
source/observation collections/provenance. No Gram inverse, orthogonality,
physical normalisation or shared reference scale is inferred. Rust optional
accepted-mode provenance remains optional; default Green has no mode dependency.

Signed betaSI, fixed real frequency and the existing local outgoing sheet remain
explicit. Projected electric residue has m²; current residue has ohm m; coherent
application to Fourier coefficients in A returns V m. The analytic contact has
zero residue and remains in the complete direct Green operator. Distinct source
and observation quadrature controls, material/profile splits and total per-pair
point budgets retain evidence and numerical failures. Error estimates and the
sampled inner-error indicator are not rigorous physical bounds.

## Scientific evidence

- Scalar TE/TM rectangular3×2 complex projections agree with independent analytic
  exponential-polynomial primitives, in Transfer4 and Scatter4. These primitives
  are independent of the central nested GK algorithm.
- Independently integrated scalar off-pole contours (vertical orders8/12,
  contour32/64) agree with the analytic primitives and projected residues.
- Rotated-tensor full-vector projection agrees with independently assembled
  off-pole Maxwell/Taylor resolvents projected with fixed Gauss rules6/8 and
  contours32/64, in both coupled backends.
- Nonorthogonal rectangular complex basis changes obey A† R B, with a wrong
  bilinear transformation negative control. Redundant sources retain coherent
  cancellation without a fit or implicit Gram inverse.
- Source and observation relative controls are independently refined through
  1e-5,1e-7,1e-9, holding the complementary controls fixed.
- Directed piecewise profiles spanning distinct finite material layers agree
  with a separate6/10-point Gauss rule. Both split sets include material and
  declared profile interfaces.
- Optical scale1e5 gives R/s² and current residue/s, with independently scaled
  physical support and fixed dimensionless profile values.
- Invalid fixed-profile premises, roles, unsupported exterior support, off-pole
  input, callback budgets, nonfinite values and invalid controls fail explicitly.
- Comparison budgets remain1e-7 scaled plus1e-10 times support-length product in
  m²; basis covariance1e-8 scaled; contour comparison at most1e-6 scaled. No
  tolerance was relaxed and no rounded pole centre substituted.

Public regeneration scripts: tests/reference/projected_residue.py (analytic
primitives; --contours for projected off-pole checks) and projected_tensor.py.
Cross-layer independent quadrature and scale/covariance checks are executable
Python tests. No proprietary solver, geometry or data is required.

## Engineering and performance

Candidate release-wheel full Python suite:92 passed in40.38s, including the
existing83 regressions. Default Rust all targets82 and optional modal83 passed. Supported remote
compiler/archive/wheel jobs are required and recorded separately in the durable
continuation checkpoint rather than presumed by this source file.

Local release-wheel example,1 observation ×2 source profiles: context/profile
construction0.000370s; direct integration1.706s; mean of1000 cached applications
6.44microseconds; dense matrix32bytes excluding profile/evidence/allocator
storage.3969 physical point evaluations per pair. The four3×2 Rust test-profile
projections took98.23s before final metadata changes. These are single-host
bounded measurements, not production-scale guarantees or native peak-memory
measurements. P04 must independently measure separated coupling construction and
compare against this direct reference. No modal-residue approximation replaces
D08.

## Scope and next gate

Finite-layer supported simple guided-beta poles only; no interface/exterior point
residue, general leaky/QNM sheet, full coincident Green distribution/LDOS,
frequency continuation, moving profiles, derivatives, Gram duals, pole subtraction,
modal sums, self-consistent solver or non-pole acceleration. Fixed profiles are an
explicit caller premise; no holomorphic claim is made for varying conjugated
observations. Python tabulation error remains separate from projection error.

Stop for P03 maintainer acceptance after required remote qualification. P04 may
then integrate common factors independently and compare with this reference;
P05 requires accepted P04. Do not automatically merge or publish this candidate.
