# Factorised projection of physical modal residues

Introduced in the alpha8/a8 candidate. The direct nested construction is
retained as an independent numerical reference; this addition does not replace
it or the direct projected Green operator.

## Mathematical representation

For each independently qualified isolated simple pole, the common physical chart
uses

\[
p=K(z_{o0},z_{s0})_{ij},\quad
u(z)=K(z,z_{s0})_{:j}/p,\quad
v^T(z')=K(z_{o0},z')_{i:},\quad K(z,z')=u(z)v^T(z').
\]

The factors are dimensionless; the source row is analytic and complex-linear,
not Hermitian. No independently computed SVD gauges are aligned. The physical pivot,
full-state/source margin, rank and pole eligibility checks remain in force.
This chart is not a power, L2 or resolvent normalisation.

For the same fixed dimensionless profiles and explicit sesquilinear pairing as
the direct reference, construct two sets of *independent one-dimensional* integrals:

\[
U_m=\int dz\,\phi_m(z)^\dagger u(z),\qquad
V_n=\int dz'\,v^T(z')\psi_n(z'),\qquad
\mathsf R_{mn}=U_mV_n.
\]

Beta is signed kx in inverse metres, ky=0, at fixed real frequency.
Both couplings have metres, so R has m². Source contraction does not conjugate
psi or its coefficients. For Fourier source coefficients q in amperes, the weak
current-response residue is

\[
e^{\mathrm{res}}=i k_{0,\mathrm{SI}}Z_0\,U(Vq),
\]

in V m. This is an electromagnetic response coefficient, not a radiated-power
operator. The Laurent contact contribution is zero at fixed frequency; contact,
continuum and non-pole response remain in the full direct Green operator.

Changes of profile basis obey U'=A†U and V'=VB, so R'=A†RB. A complex chart
rescaling u'=gamma u, v'=v/gamma cancels between couplings. Source/observation
scales, provenance and nonorthogonal or redundant profiles remain independent;
no Gram inverse, dual fit or orthogonality is inferred.

## Rust

```rust,ignore
let profiles = FixedResidueProjection::new(
    sources, observations, Pairing::SesquilinearL2,
    FixedProfileAssumption::DeclaredSpectrallyFixed,
);
let projected = profiles.project_factors(&physical_chart, ResidueFactorQuadrature::default())?;
let u_m = projected.observation_couplings_m();
let v_m = projected.source_couplings_m();
let result_v_m = projected.apply_current(&q_fourier_a)?;
let optional_dense_m2 = projected.dense_green_residue_m2()?;
```

This interface adds no core API and no mandatory mode dependency. An internal Green
context accessor supplies geometry; public source/reconstruction operators and
direct point/nested integration remain unchanged. Rust retains optional accepted
mode provenance when present.

## Python

```python
result = chart.project(
    source_basis=sources,
    observation_basis=observations,
    pairing="sesquilinear_l2",
    fixed_profiles=green.FixedProfileAssumption.DECLARED_SPECTRALLY_FIXED,
    settings=green.ResidueFactorSettings(),
)
u = result.observation_couplings_m  # readonly complex128, shape (M,)
v = result.source_couplings_m       # readonly complex128, shape (N,)
response = result.apply_current(q_fourier_a)  # shape (M,), V m
R = result.dense_green_residue_m2()          # explicit optional (M,N) allocation
```

The result retains the actual physical chart and supplied source/observation
collections, including their profile representation and reference-scale
metadata. The chart records its exact signed SI beta, frequency, reference
points/components and conditioning. The result also exposes the real analytic
anchor. Both profiles are held fixed in beta: the explicit premise does not
prove spectral independence of an arbitrary captured callback, and a varying
conjugated observation is outside the supported analytic contract.

Multiple poles are an ordinary tuple/Vec of individually qualified objects:

```python
results = tuple(chart.project(
    source_basis=sources, observation_basis=observations,
    pairing="sesquilinear_l2",
    fixed_profiles=green.FixedProfileAssumption.DECLARED_SPECTRALLY_FIXED,
) for chart in charts)
```

This does not certify discovery or physical spectral completeness, impose a
common chart across different poles, or construct a complete modal sum.

## Integration and numerical evidence

Both source and observation coupling absolute tolerances are **metres**. This
is distinct from the direct reference's outer integral in m², so a separate
`ResidueFactorSettings`/`ResidueFactorQuadrature` type is required. Source and
observation callbacks, budgets, relative tolerances and minimum intervals are
independently controlled. Material/profile boundaries split each integral;
interface or exterior *point* residues remain unsupported.

The nested direct physical point integrand is not called. Only the generic
one-dimensional quad-rs adapter is shared; full dyad/nested and chart-factor/
separate integrands are distinct. Independent analytic and fixed-Gauss/Maxwell
contour references qualify the underlying projection rather than relying on
agreement of the two implementations alone.

Per-profile evidence reports the GK estimate in m, evaluation count, split
positions, maximum sampled boundary defect and minimum sampled transversality.
Chart margins remain available. These are numerical diagnostics, not physical
error bounds. Near-zero couplings use absolute budgets. Exhausted budgets,
nonconvergence, invalid profiles, unresolved charts and nonfinite arithmetic
fail explicitly; no silent zero, penalty or tolerance relaxation is used.

## Cost and limitations

Separate construction uses O(N Qsource + M Qobservation) factor samples, versus
pairwise nested point integration. Every factor sample still incurs a core pole
operation. Chart preparation, profiles, construction, repeated application and
array storage must be measured separately. Application uses O(M+N) arithmetic
without a dense matrix; optional materialisation costs O(MN).

Coupling arrays use16(M+N)bytes versus16MNbytes for a dense complex128 matrix.
At1×1, factors use more array storage; at2×2, the amounts are equal. These
figures exclude profiles, evidence, context and allocator/peak native memory.
The executable factorised_projected_residue.py measures several basis sizes;
direct comparisons are limited to the explicitly measured small cases.

No point-kernel or non-pole acceleration is claimed. Supported domains remain
finite-layer interiors, fixed real frequency/local guided-beta sheets and
isolated simple poles. No general leaky/QNM sheet, interface/exterior pole
extension, derivatives, full coincident Green/LDOS, complete expansion or
self-consistent solver is introduced. Pole subtraction and non-pole construction
acceleration require their own packages and validation.
