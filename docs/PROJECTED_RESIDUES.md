# Direct projection of modal Green residues

Introduced in alpha7/a7; unavailable in earlier releases.

For fixed dimensionless source shapes \(\psi_n(z')\) and observation weights
\(\phi_m(z)\), the reference weak residue is

\[
\mathsf R_{mn}=\int dz\int dz'\,
\phi_m(z)^\dagger K(z,z')\psi_n(z'),\qquad
K=\mathop{\mathrm{Res}}_{\beta=\beta_n}\widetilde G.
\]

The observation is conjugated and the source is complex-linear. There is no
Gram inverse, implicit dual basis, orthogonality requirement or power
normalisation. Rectangular and redundant collections are allowed. Under source
change B and observation change A, the matrix becomes \(A^\dagger\mathsf R B\).
The pairing is explicit in both APIs.

## Physical units

Beta is signed kx in inverse metres, ky=0, at fixed real frequency. Point K is
dimensionless; dz and dz' are metres, so R is m². Its current-response residue is
\(i k_{0,\mathrm{SI}}Z_0\mathsf R\), in ohm m. Application to Fourier source
coefficients in amperes returns a weak electric residue in V m. Divide by the
same signed SI beta offset only when constructing a separately qualified local
pole term; this API does not implement pole subtraction.

Source and observation physical profiles must have their independent explicit
reference scales applied before projection, as in the existing continuous
profile conversion APIs. They need not share a reference stack or scale. Rust
receives dimensionless shapes; Python retains both supplied collections and
their provenance, tabulation and scale metadata. The quadrature estimates
concern the represented shapes, not their tabulation or physical-model error.

## Fixed profiles and analytic domain

Both profile collections must be held fixed in beta. The required
`FixedProfileAssumption` is a caller premise, not an automatic numerical proof.
An arbitrary beta-dependent conjugated observation is not holomorphic; such a
function is outside this contract. Freeze a physical snapshot explicitly rather
than silently treating a varying Hermitian observation as analytic.

The existing local analytic assumption, fixed-frequency branch, isolated simple
pole/nullity/transversality checks remain. Only finite-layer support is allowed.
Global z starts at the lower interface of the first finite layer; `LayerPoint`
continues to use local layer depths. Material and profile interfaces split both
integrations. Integration nodes must be strictly inside a supported host; no
interface point residue, exterior source or interface-sheet source is inferred.
At equal interior coordinates, the independently qualified regular P02 residue
is used. No averaging of full off-pole traces occurs.

The longitudinal contact distribution is analytic in beta and has zero residue.
It is absent from this isolated pole numerator and remains present in the full
direct projected Green operator. Radiation continua and all other non-pole
response remain outside the numerator; this is not a complete modal expansion.

## Rust

```rust,ignore
let profiles = FixedResidueProjection::new(
    sources, observations, Pairing::SesquilinearL2,
    FixedProfileAssumption::DeclaredSpectrallyFixed,
);
let residue = profiles.project(
    &context, beta_si, CoupledPoleOrder::Count(1),
    ResidueProjectionQuadrature::default(),
)?;
let matrix_m2 = residue.green_residue_m2(); // row-major M by N
let weak_residue_v_m = residue.apply_current(&q_fourier_a)?;
```

## Python

```python
residue = context.project_residue(
    beta_per_m,
    source_basis=sources,
    observation_basis=observations,
    pairing="sesquilinear_l2",
    fixed_profiles=green.FixedProfileAssumption.DECLARED_SPECTRALLY_FIXED,
    local_count=1,
    settings=green.ResidueProjectionSettings(),
)
R = residue.green_residue_m2  # readonly complex128, shape (M, N)
response = residue.apply_current(q_fourier_a)  # shape (M,), V m
```

`ResidueIntegralSettings` controls source and observation independently. Absolute
tolerances are m for the inner integral and m² for the outer. Both have their
own callback budgets and minimum intervals. A separate total physical-point
budget limits each pair. Nonconvergence, exhausted budgets, invalid profiles,
nonfinite arithmetic and ineligible poles fail explicitly; no zero or penalty
is substituted.

Per-pair evidence records outer GK error, the largest sampled inner error,
source/observation split positions, point and observation call counts, maximum
sampled boundary defect and minimum sampled transversality. Support length times
the largest inner error is an indicator, not a rigorous total error bound.
Independent refinement of both controls remains necessary.

## Reference character and validation

Construction evaluates full physical point dyads by nested adaptive quadrature.
It never calls the separated common physical factors. Cost is proportional to pairs times
nested sampling; dense matrix storage is 16 M N bytes, excluding profiles and
numerical evidence. Cached matrix application is O(M N). No production-scale
speed claim is made. Separate coupling integrals can be compared with this reference without
replacing its independent pointwise construction.

Independent checks include closed-form TE/TM polynomial–trigonometric integrals,
separately projected scalar/tensor off-pole contours, complex rectangular basis
covariance, coherent cancellation, independent inner/outer refinements, optical
scaling and cross-layer directed piecewise profiles with another Gauss rule.
The public reference scripts use only the standard library/NumPy. Existing
radiation and direct Green APIs retain their own conventions and support.
