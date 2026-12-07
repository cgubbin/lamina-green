# Design

## Active C05 checkpoint — 6 December 2026

D08 is accepted/published alpha3. Core prerequisite PR41 is accepted and released
as core0.2.4 (27b2e28); publication/archive provenance is verified. The user
explicitly authorised bounded physical C05 implementation. Candidate source
4417728 in an isolated Green clone contains the physical maps, point residues,
optional mode provenance and Python bridge; no Green release or source patch.
Initial scalar/tensor tests pass, but optical-scale/ULP validation reproduced a
core0.2.4 coupled left-null-row defect. Focused OpenSpec
`validate-coupled-left-nullspace` and core PR43 address this demonstrated blocker.
Do not mark physical C05 accepted or bypass its published-dependency gate.
Earlier proposal-only language below is historical, superseded by user approval.


## Context

This is a proposed implementation checkpoint, not authorisation to implement. See proposal.md for motivation. T05 is accepted and released at Green `fc34a06f47f3b64e627a643c94cb3b2315819442` (Rust0.1.0-alpha.2/Python0.1.0a2). Both publisher workflows passed; public-index-only installation passes446 combined tests and both new examples. No production source is changed by this proposal.

### Pinned source inventory

| Package / revision | Actual reusable API or implementation | Eligibility and missing connection |
|---|---|---|
| core0.2.3, `2f12f5fa2a6b52d1a5d4e2067d3c23ec7d5577aa` | `ComplexPlaneState::coupled_pole_residue`, public `CoupledPolePoint/Order/Residue/Error` | Already returns source-jump4×4 residues, right tangential field, analytic left source row, derivative denominator, nullity/transversality evidence. Strictly interior finite-layer source/observer, open retained coupled workspace, declared physical coordinate seed and Count(1). |
| same core, `src/backend/coupled/pole.rs` | Analytic outgoing basis propagation, matching matrix and SVD factors | `basis_at`, `matching`, `factors` are private; no public arbitrary matching-matrix view. Do not expose internals or reimplement them merely for inspection. Forward/backward analytic propagation may lose rank earlier than driven Scatter4. |
| same core, `src/backend/coupled/pole_tests.rs` | Independent source-jump residue fixtures, split-layer and Transfer4/Scatter4 comparisons, dispersive/rate checks | Accepted scientific evidence, not missing functionality. Reuse fixtures without reopening their normalisation. Physical electric Green/source-moment adapter remains to be supplied. |
| same core, `src/evaluate/complex_plane/{normalization,derivatives,unscaled}.rs` | `PoleVariable`, scalar `ModalNormalizationBackend`, `PoleNormalizationData`; modal first jets, fields and constitutive-rate machinery | Scalar TE/TM complete pole norm includes exterior/dispersion terms; is not a generic coupled normaliser. Spectral material/exterior jets must be complete, not frozen value snapshots. |
| mode0.3.1, `8ca55b8a91fcabade065a33ea32592aff719bf56` | `ModePoint::normalize_with`, `NormalizedMode::fields`, `recover_fields_with`; guided/hybrid fields, registration, overlap/projection | Scalar normalise_with explicitly refuses a coupled channel. Existing guided field projection is a different operation from projecting a resolvent. T05 ModeProfile adapts GuidedBasis, not all modal objects. |
| same mode, `src/api/qnm_scattering.rs`, `qnm_poles.rs` | `NormalizedMode::scattering_residue`, pole selection/tracking and regular-background scattering reconstruction | These are scalar two-port scattering residues, not arbitrary-source volume Green tensors. Reuse evidence/provenance but do not relabel port residues as dyads. |
| same mode, `src/problem/{frequency,radiation,orchestration}.rs`, `analytic.rs` | Frequency charts, anchored exterior continuation, `BranchSignature`, explicit analytic/radiation assumptions and search counts | Signature k0/beta/kappa are canonical cm^-1. Anchor is local analytic continuation, not a global causal-sheet proof; finite-region counts are not field-space completeness. |
| Green alpha2, `src/adapter.rs` | `DrivenProblem::prepare`, `PreparedBackground::compile`, all-four-backend `CompiledBackground`, driven point/field reconstruction | Real f64 kx,ky,positive real frequency and frozen constitutive values. It is NOT a complex analytic resolvent evaluator. Private loaded-port matching is a driven chart, not automatically a holomorphic modal chart. |
| same Green, `src/source.rs` | Public electric jump, four-state solve and full E/H reconstruction | State `(Ex,Z0Hy,Ey,-Z0Hx)`, explicit longitudinal contact; current functions accept real coordinates. C05 needs a narrowly scoped analytic complex adapter, not a blanket replacement of direct APIs. |
| same Green, `src/green.rs`, `profile.rs` | `CompiledBackground::spectral_green`, dyad regular/contact pieces, profile application with local contact added once, fallible interface-aware quad-rs integration | Core D08 prerequisites already exist in Rust. Python currently exposes radiation batches, not the general spectral Green operator or its projection. |
| same Green, T05 `vertical.py`, `projection.rs` | Distinct E/H/current quantities and basis roles, provenance, piecewise representations, explicit scaling, source collections and quadrature evidence | Rust has dimensionless SourceBasis; initial D08 needs an independently named observation collection plus explicit pairing. No new shared modal crate is justified. |

Source reference roots: [core](https://github.com/cgubbin/lamina-core/tree/2f12f5fa2a6b52d1a5d4e2067d3c23ec7d5577aa/src), [mode](https://github.com/cgubbin/lamina-mode/tree/8ca55b8a91fcabade065a33ea32592aff719bf56/src), [Green](https://github.com/cgubbin/lamina-green/tree/fc34a06f47f3b64e627a643c94cb3b2315819442/src). Table paths identify inspected files, not aspirational exports. Original mode checkout is clean but older532e881; it was not overwritten. In-flight exterior work is not assumed delivered or made a prerequisite.

## Goals / Non-Goals

Goals: retain accepted conventions; deliver independently reviewable D08 value projection and C05 physical simple-pole adapters, with honest numerical evidence. Source and observation representations remain independent.

Non-goals: new modal search/normalisation algorithm; total modal completeness; degenerate/defective residues; general spatial Sommerfeld integration; compression/dual-basis automation; comprehensive parameter derivatives; modal-field adjoints; self-consistent VIE/FFT/FDTD/EME/RCWA solvers; grids or proprietary adapters. No implementation starts until a new user approval.

## Decisions

### 1. Dependency separation and implementation order

Default Rust graph remains Green -> core/units/quad; no mandatory mode dependency. D08 uses direct Green response and can be implemented first without C05. Proposed optional `modal` feature adds Green -> mode -> core for ModePoint provenance/coordinate adaptation; no reverse mode -> Green dependency. Python already depends on lamina-py for Stack; retain that existing dependency, while direct APIs never require enumeration, pole selection or a modal solve.

An alternative is a separate bridge crate, but there is only one concrete bridge consumer: defer that packaging. A complete modal expansion is not needed for either direct radiation or D08.

Dependency graph:

```
Published T05 + C01/C02 -> D08 real-spectral projection -> D08 review
core coupled/scalar residue + mode sheet/order evidence
    -> C05 analytic coordinate/source/field adapter
    -> independent contour/near-pole validation -> C05 review
C05 and D08 -> optional later projected residue cross-check
```

D08-first recommendation: it offers useful downstream operators without complex continuation changes. C05 preparation can follow independently; do not make all-mode API generalisation a prerequisite. Planning estimates: D08 roughly1–2 weeks of8–12h/week oversight, medium uncertainty; bounded C05 roughly2–3 weeks, higher analytic-eligibility uncertainty. These are review-capacity estimates with contingency, not delivery commitments.

### 2. D08 mathematical contract

Use existing exp(-i omega t) and forward Fourier exp(-ik.rho), inverse d²k/(2pi)². Electric dyad satisfies

\[
(\nabla_k\times\mu_r^{-1}\nabla_k\times-k_0^2\epsilon_r)\widetilde G=I\delta(z-z'),\qquad
\widehat E=i\omega\mu_0\int\widetilde G\widehat J\,dz'.
\]

For dimensionless observation weights phi_m and dimensionless source shapes psi_n, initially define the explicitly requested componentwise sesquilinear pairing

\[
G_{mn}=\int dz\,\phi_m(z)^\dagger\int dz'\,\widetilde G(k;z,z')\psi_n(z'),\quad
K_{mn}=i\omega\mu_0G_{mn}.
\]

G has m³, K has ohm m², and paired physical response u=K qhat has V m² when qhat has A. It is a paired coefficient, not a point E value. Different physical profile units require explicit reference scales and returned metadata; initially require normalised dimensionless observation weights and use T05 current conversion for sources. An electric observation field can supply its shape only after division by its declared reference field in V/m. Do not silently divide by a power/L2 norm. H observations and reciprocal bilinear pairing are future separately justified extensions, not implicit overloads.

There is no automatic Gram inverse: this is a weak matrix, not expansion coefficients in a dual basis. Under source change psi'=psi B and observation change phi'=phi A, G'=A†GB, including rectangular changes. G is generally not Hermitian/PSD; radiation power R remains a separate object. Physical reciprocity is G(k;z,z')=G(-k;z',z)^T for reciprocal materials, not a Hermitian identity.

Split the dyad as regular plus D(z)delta(z-z'). Integrate contact as the single integral int phi†D psi dz, once. First implementation reuses `apply_current_profile_limit`, which already adds local contact, then integrates observations; it must NOT add contact again. A separate two-integral analytic/point-dyad test includes contact explicitly as an independent check. Split both quadratures at material/profile interfaces and directed observation limits. Point sheets on interfaces remain unsupported; interface quadrature limits are not source sheets.

### 3. C05 mathematical contract and existing sign

For a holomorphic matching representation M(s), Mv=0, ell M=0, ell=w† is a complex left row at the pole. With one-dimensional nullity, reconciled order1 and ell M_s v !=0,

\[
\operatorname{Res}_{s_n}M^{-1}=\frac{v\ell}{\ell M_s v}.
\]

For physical response H=C M^-1 B+D, Res H=C_n v ell B_n/(ell M_s v), provided B,C,D are analytic locally; Res G=Res H/(i omega_n mu0). Analytic contact D has no modal pole, but material-pole neighbourhoods must be excluded rather than assuming analyticity there. The derivative is with respect to the declared physical variable, not a raw chart parameter. If s=f(t), Res_t H=Res_s H/f'(t_n).

Core's existing N=[left_outgoing | -right_outgoing] uses coefficients solving N a=-jump. Its returned state residue is already `-right_field * left_source / denominator`. Apply electric jump B and full field reconstruction C with that existing sign; do not apply a second minus or substitute a scalar characteristic derivative for the matching derivative. The left source row acts linearly on the source without additional conjugation. SVD adjoints construct null vectors at one point; they do not make conjugated holomorphic field factors an analytic function of s.

Initial C05: simple guided beta poles at fixed positive real omega, fixed propagation direction/ky=0, source and observer strictly inside finite layers. Reuse core's CoupledPoleResidue for coupled states, and existing scalar pole-normalisation benchmarks for TE/TM reductions. Separate support branches can cover scalar/coupled cases; do not force a degenerate isotropic two-polarisation root through a rank-one coupled contract. Leaky frequency poles and arbitrary complex transverse directions are later support increments, not prerequisites. An optional mode adapter supplies accepted-point provenance, branch anchors and reconciled local order without rediscovery.

Real-spectral Green snapshots cannot be analytically continued by casting f64 to complex or freezing material values. Add a separate bounded analytic adapter using core ComplexPlaneEvaluator/ModeJet1 and the accepted exterior/constitutive branch jets. Validate the full complex direct response for contour tests. Implement complex jump and longitudinal reconstruction using the same derived formulae with analytic constitutive values, without changing existing real direct conventions. Expose a new core matching view only if a concrete missing access blocks this adapter; existing public residue output is sufficient for the residue prediction itself. Any such core extension requires its own focused OpenSpec/review, not a speculative refactor.

Canonical source/observer depths are cm; external depth is m. s_SI=100 s_cm for beta or k0, hence Res_SI=100 Res_cm. For k0, Res_omega=c_cm/s Res_cm=c_m/s Res_k0SI. Test these factors independently. Away from material/branch singularities left/right rescalings cancel between numerator/denominator. Geometric nullity alone does not establish algebraic order; core already refuses Count!=1 and failed transversality.

### 4. Proposed interfaces (not released APIs)

Rust, conceptual signatures; exact type ergonomics remain for implementation review:

```rust
// Core remains unchanged initially. Green default features:
compiled.project_electric_green(
    &sources, &observations, Pairing::SesquilinearL2, quadrature
) -> Result<ProjectedElectricGreen, ProjectionError>;
// source/observation collections have independent finite supports and scales.
projected.apply(&q_fourier_a) -> Result<PairedElectricResponse, DrivenError>;
projected.green_matrix_m3();
projected.current_response_ohm_m2();
// Evidence includes both quadratures, contact accounting, source representation,
// matching margins and explicit backend/coordinate failure.

// Optional modal feature; exact pole variable/branches are explicit:
ModalGreenContext::from_accepted_point(&point, analytic_assumption, settings)?;
context.electric_residue(source, observer, pole_variable, simple_order)?;
// Owned record: physical dyad residue, coordinate/units, provenance,
// source/field maps and existing nullity/transversality evidence.
```

Python proposal, separate from the existing radiation object:

```python
operator = green.SpectralGreenStack(stack, wavelength_m, backend="scatter4")
# Observations are explicitly dimensionless; role OBSERVATION is required.
projected = operator.project_electric(
    source_basis=conversion.basis, observation_basis=observation_shapes,
    pairing="sesquilinear_l2", settings=controls)
batch = projected.evaluate(k_parallel_per_m)   # real (K,2)
u = batch.apply(q_hat)                       # complex (K,M), V m²
G = batch.green_matrix_m3                    # complex (K,M,N), optional
K = batch.current_response_ohm_m2            # same shape, optional
```

Cache source/observation representations separately from coordinate-dependent compiled operators. First implementation may compute columns; avoid storing sampled 3D fields or unnecessary observation grids. Matrix-free apply and bounded column buffers keep peak memory controlled; the full requested M-by-N weak matrix cannot generally use radiation's four-channel low-rank factorisation. Do not promise T05's O(N) power-factor storage for general Green matrices.

### 5. Numerical acceptance and performance

D08 value gate:
- Homogeneous analytic electric dyad/contact projected independently over simple polynomial/piecewise profiles, including normal currents and overlapping support: scaled error <=1e-7 with explicit SI absolute floors.
- Coherent direct-profile versus projected application, distinct/nonorthogonal basis transformations and registered jumps/gaps: <=1e-8 scaled; both quadratures refined independently (e.g. tolerances and sampled representations must not be conflated).
- Reciprocal kernel transpose at reversed k; no PSD/Hermiticity requirement on G. Negative control omitting the contact term must fail a longitudinal fixture.
- Existing backend eligibility, thick/evanescent refusals and all-four-backend reductions retained. No artificial absorption at poles or zero substitution for failed coordinates.
- Benchmark M,N in{1,4,16}, K in{1,8}; report preparation, source/observation integration, application and optional dense allocation separately. Peak working storage should scale with K M N for a requested dense result, not a hidden planar/vertical simulation grid. Cached apply must perform no new Maxwell solve; relative runtime regression >20% for retained direct/radiation workloads requires explanation on the same runner (no universal cross-machine threshold).

C05 simple-pole gate:
- Existing scalar TE/TM analytic/Green benchmarks plus one nondegenerate coupled guided fixture. Independently integrated full-vector reference, not another use of the same denominator formula.
- Rescaling and compatible matching gauge covariance <=1e-8 scaled; SI/canonical/omega transforms independently checked.
- Near-pole (s-s_n)G(s) convergence over shrinking offsets and two shrinking contour radii with refined quadrature: <=1e-6 scaled, before roundoff/conditioning dominates. Separate absolute floors and null channels; no relative-error criterion at zeros.
- Negative controls for wrong source sign, extra left conjugation, missing source/reconstruction factors, wrong coordinate conversion and incomplete derivative terms. Degenerate/double-zero, cutoff and unusable analytic basis cases must be explicit refusals, not finite outputs.
- Time retained analytic preparation, residue prediction and direct contour validation separately. No claim of stable thick-stack analytic propagation beyond the existing core envelope; direct radiation must retain its independent stable path.

## Risks / Trade-offs

- Analytic retained bases can lose rank in evanescent stacks -> retain explicit UnusableBasis failure and restrict the first fixture; do not weaken direct scattering capability or promise a new analytic stable chart.
- Mixing scalar power, L2 and pole normalisation -> keep records and source/observation scales explicit; no automatic norm conversion.
- Contact double counting or wrong current sign -> independent homogeneous normal-current projection and source-jump negative controls.
- Material dispersion or exterior updates in flight -> pin delivered revisions and only claim the validated analytic envelope; coordinate with the exterior checkpoint before extending support.
- General complex matching access may be insufficient -> implement the bounded value D08 independently; raise a focused upstream proposal only upon demonstrated C05 blocker.

## Migration Plan

No alpha2 API changes for this assessment. Proposed implementations are additive and separately gated: D08 value review, C05 simple-pole review, optional cross-check. Keep default Rust feature resolution mode-free and Python direct calls usable without modal computation. Each implementation must have packaged/wheel gates before release. Reverting an unaccepted additive experiment must not change the accepted alpha2 release.

## Decisions requested at the next review

Approve or amend: D08-first sequencing; dimensionless explicit-scale initial projection with sesquilinear L2 pairing and no dual fitting; optional modal feature rather than mandatory mode dependency; initial C05 finite-layer simple guided beta-pole support and separate analytic adapter. These are proposed choices, not unresolved assumptions silently delegated to implementation. Exact public names can be refined without changing these mathematical contracts. No production solver or IP-scope approval is requested.


### C05 compiler qualification detail

Default source and packaged archive retain Rust1.87. Optional modal provenance and its archive run on Rust1.94, matching published mode0.3.1. Package checker accepts explicit feature arguments rather than enabling the optional dependency on an unsupported default compiler. This changes qualification selection only, not numerical scope.
