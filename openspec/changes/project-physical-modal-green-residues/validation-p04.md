# P04 factorised projected residues — 8 December 2026

Implemented candidate alpha8/a8 based on accepted P03 mergeccd7362. Stop for P04
scientific/API review; no P05 or non-pole acceleration implementation.

## Mathematical and API contract

Use the already qualified global physical pivot chart K(z,s)=u(z)v^T(s).
Integrate U_m=integral phi_m†u dz and V_n=integral v^T psi_n dz independently,
with fixed dimensionless source and observation roles and explicit sesquilinear
pairing. Both couplings have m; the optional dense residue U V has m². Current
response is i k0SI Z0 U(V q), in V m for Fourier coefficients q in A.

Rust adds FixedResidueProjection::project_factors, ResidueFactorQuadrature,
ResidueCouplingEvidence and ProjectedResidueFactors. Python adds
PhysicalResidueFactors.project and the corresponding settings/evidence/result
objects. Application stores only factor vectors and does not allocate a dense
matrix. Dense materialisation is explicit and checks nonfinite arithmetic.
Results retain exact pole/frequency/anchor, chart/pivot diagnostics, fixed-profile
premise, independent role metadata and optional accepted-mode provenance.
Collections are ordinary tuples/Vecs of individually qualified poles, not a
complete spectral expansion or an automatic pole sum.

No core change or new dependency; only an internal Green geometry/context
accessor is added. P03's pointwise/nested algorithm remains intact. Test helpers
share only the input profile definitions; central full-point/nested and physical
chart/separate integrands remain distinct, with the generic1D quad-rs adapter
shared. Independent analytic and projected Maxwell contour fixtures qualify both.

## Validation

- Local all targets:83 default Rust,84 optional modal Rust. Full candidate
  release-wheel Python:103 tests. Additional final focused run11 tests passed.
- Scalar TE/TM and reciprocal rotated-tensor hybrid modes, Transfer4/Scatter4,
  full-vector complex rectangular profiles: separated factors agree with direct
  P03 and independent scalar analytic/tensor projected-contour references.
- Changed physical chart anchors and synthetic complex u/v gauge changes retain
  the same matrix. Complex rectangular A† R B transformations, redundant-source
  coherent cancellation and a wrong bilinear-transform control pass.
- Two individually qualified poles retain distinct metadata; source and
  observation controls independently refine through1e-5,1e-7,1e-9.
- Cross-layer directed piecewise profiles, overlapping support and declared
  profile/material splits agree with the direct reference. Uniform optical
  scaling and a symmetry-zero overlap satisfy SI and absolute-floor checks.
- Source contraction and coefficient application remain complex-linear. Bad
  roles, fixed-profile premises, incompatible direct settings, exhausted budgets,
  nonfinite coefficients and arithmetic overflow fail explicitly.
- Original tolerances remain:1e-7 scaled plus1e-10 times source/observation support
  product in m²; basis/chart covariance1e-8 scaled. No tolerance relaxation,
  replacement pole centre, Gram inverse, power norm or silent zero was used.

## Bounded performance evidence

Local release-wheel example; chart preparation 0.000750s, recorded separately.
Construction integrates physical factors, each still costing one core pole
operation. The 3×2 Rust comparison uses23814 point evaluations in the direct
reference versus315 factor samples per pole, excluding chart preparation.

| Shape | Couplings s | Direct s | Factor apply µs | Direct apply µs | Factor samples | Coupling /dense array bytes |
|---|---:|---:|---:|---:|---:|---:|
|1×1|0.0277|0.8375|5.16|6.16|126|32 /16|
|2×2|0.0533|3.7243|5.22|17.69|252|64 /64|
|4×4|0.1599|not measured|6.49|not measured|504|128 /256|
|8×8|0.2750|not measured|5.81|not measured|1008|256 /1024|
|16×16|0.5271|not measured|5.74|not measured|2016|512 /4096|

Direct timing is measured only for1×1 and2×2; larger dense array sizes are the
explicit16MN storage formula, not constructed timing measurements. At1×1 factors
use more array storage, at2×2 the same. Figures exclude profiles, numerical
provenance, context, allocator overhead and native peak memory. Timings are a
single host/run under ordinary concurrent development load, not production-scale
guarantees or a universal speed target. Construction, profile preparation,
application and storage are reported separately by the executable public example.

## Limitations and gate

Only the inherited finite-layer, fixed-real-frequency local guided-beta sheet
and isolated simple-pole envelope is qualified. No interface/exterior pole
points, general leaky/QNM sheet, variable-beta conjugated observations, physical
parameter derivatives, full coincident Green/LDOS, modal completeness or solver
implementation. Contact, radiation continuum and non-pole response remain in the
independent direct Green path; this does not accelerate their construction.

Independent GK estimates and conditioning indicators are not rigorous physical
error bounds. Existing profile tabulation/model error remains separate. Default
Rust1.87 and optional modal/binding1.94 remain. Supported remote compiler/archive
and clean Python3.10/3.13 wheel gates are still required; results are recorded in
the durable checkpoint for the exact review head. No merge or publication without
P04 maintainer acceptance. P05 requires accepted P04 and independent D08.
