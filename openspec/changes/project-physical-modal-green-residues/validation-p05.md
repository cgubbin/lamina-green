# C05-P05 implementation checkpoint — 9 December 2026

Status: local implementation candidate, not accepted, merged or published.
Release base24608247fa81ac14f55afe430ebfcebe3d0a65c6 (alpha9/a9). Existing
P01–P04 and D08 remain independent accepted implementations. No core change or
mandatory mode dependency is needed.

## Mathematical contract

Current weak response K=i k0SI Z0 G has ohm m²; projected physical betaSI residue
R_G has m² and R_K=i k0SI Z0 R_G has ohm m. Subtract R_K/(betaSI-beta_nSI).
Observation pairing is fixed sesquilinear L2; source contraction is complex
linear. No Gram inverse, dual fit or normalisation is introduced. One real
signed simple guided pole, ky=0, supported finite-layer profiles, fixed frequency
and proper evanescent exterior sheet constitute the initial scope. Other poles
and material singularities must be excluded by the caller's local premise.

The constructor binds identical owned profiles to the existing P04 and D08 paths,
compares frequency, geometry and full lab-frame constitutive tensors, and
estimates centre resolution using the unsplit Transfer4 characteristic derivative
with the SI factor100. It rejects rounded/unresolved centres and finite-offset
cancellation windows. No silent pole refinement occurs. The reference path is
still a new independent direct quadrature at every coordinate.

Contact is beta-analytic and has zero residue; it remains in D08 and therefore in
the remainder exactly once. Continuum and other non-pole response are untouched.

## Validation

- Independent80-digit scalar TM Robin Green calculation and analytic reduction
  of double integration to a triangular single integral; no Lamina import.
- Absolute SI budget chosen before comparison: vacuum homogeneous transverse
  scale plus longitudinal contact scale, times1e-10. For the fixture it is
  approximately1.06e-12 ohm m²; reconstruction and independent remainder
  comparisons use1e-8 scaled plus this budget, without tolerance relaxation.
- Positive/negative offsets4,2,1,0.5 inverse metres on all four backends;
  signed negative pole, rotated full-tensor interior and Transfer4/Scatter4
  consistency; all supported complex vector components participate.
- Independent12-point Gauss triangular integration of analytic off-pole point
  responses on both imaginary rays compared against the Robin reference.
- Nonorthogonal rectangular source/observation covariance A† K B, coherent
  application/cancellation, separate source/observation quadrature refinements.
- Contact omission and double-count negative controls differ by the independently
  computed overlap contact. Exact centre, rounded centre, mismatched background,
  out-of-window coordinates, complex direct coordinates and unresolvably strict
  cancellation budget requests fail explicitly.
- Candidate wheel114Python tests passed, including all existing107 and7new
  tests. The latter include FTZ/DAZ bit identity and complete caller restore
  success/error. Default Rust89tests and optional-modal90tests passed; the subsequently added
  cross-layer regression also passes, bringing the test inventory to90/91. The
  final-head remote compiler/archive/wheel matrix remains a separate gate.

Synthetic scalar example: offsets4→0.5 increase the pole/direct response from
about0.03 to0.24 ohm m² while the remainder approaches−0.000634i ohm m².
Independent remainder absolute errors at those four positive offsets are
8.61e-16,1.56e-16,2.89e-14,9.86e-14 ohm m². Cancellation conditions increase from
about94 to755; resolution indicators remain inside the declared budgets.
Same-host candidate wheel example construction per direct matrix was about
0.65–0.68s on this run. This is measured reference cost, not an acceleration or
production performance guarantee. Dense storage remains M×N and direct nested
quadrature remains the construction bottleneck.

## Limits and continuation

Resolution estimates are indicators, not rigorous error bounds. D08 does not
expose a complete successful matching-condition bound. A declared local radius
is not a spectral completeness certificate. Arbitrary mutable callbacks violate
the fixed-profile premise. No exact-pole finite part, complex D08 extension,
general leaky/frequency-pole support, differentiation, modal sum, non-pole
acceleration or self-consistent solver is included. The transfer centre diagnostic
can fail explicitly even when a direct scattering evaluation is otherwise usable.

Rust/Python API and derivation: docs/POLE_SUBTRACTED_GREEN.md; executable example:
lamina-green-py/examples/pole_subtracted_green.py. Stop at scientific/API review;
no merge or publication is authorised for P05. Separate non-pole acceleration
stays in investigate-projected-green-acceleration.
