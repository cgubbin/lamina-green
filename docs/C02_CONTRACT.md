# C02 — electric spectral Green contract

## Mathematical object and dimensions

At the real frequency and transverse wavevector of a compiled background,

    Ehat(z) = i omega mu0 integral Gtilde(kx,ky;z,z';omega) Jhat(z') dz'.

The operator satisfies `(curl_k mu^-1 curl_k - k0^2 epsilon) Gtilde = I delta`.
`electric_prefactor()` is `i*k0*Z0`, using exactly the constants of C01. The
regular dyad has units m; its separate delta coefficient has units m². Electric
Fourier fields have V m units. Profile currents have A units; point moments A m.
Rows index observation electric components; columns index source-current axes.
Application is complex linear, without a conjugation. Reciprocity uses transpose
at exchanged coordinates and reversed transverse wavevector, not Hermitian adjoint.

The full distribution is a regular piece plus a contact coefficient times
delta(z-z_source). Returning that coefficient away from the source does not add
it to the regular field at the observation. Its nonzero entry is
`G_contact[2][2] = -1/(k0² epsilon_zz)` in the source layer. The regular coincident
limits can differ, while the contact distribution remains the same.

## Rust candidate

```rust
let compiled = DrivenProblem::new(stack, omega, [kx, ky])?
    .compile(PlanarBackend::Scatter4)?;
let green = compiled.spectral_green();
let dyad = green.at(source_z, observation_z)?;
let regular = dyad.regular_m;                 // [[Complex64; 3]; 3], m
let contact = dyad.contact_coefficient_m2;    // [[Complex64; 3]; 3], m²
let electric = dyad.regular_electric_from_moment(moment_a_m)?; // V m

// Coincident or material-interface observation: require a directed limit.
let limit = green.at_limit(source_z, source_z, LimitSide::Above)?;

// Finite volume currents reuse C01's quadrature and analytic contact application.
let fields = green.apply_current_profile(&current, observation_z, settings)?;
let sided = green.apply_current_profile_limit(
    &current, observation_z, LimitSide::Below, settings,
)?;
```

This is borrowed from CompiledBackground, accepts the same existing scalar/tensor
stack representations and does not resample or change materials. Three electric
unit-moment solves produce the dyad. The existing profile solve applies the
operator without building a dyad at every quadrature node. Physical H fields are
available from driven/profile responses; C02 does not define a magnetic Green dyad.

`SpectralDyad` also retains its source coordinate, smallest unit-solve matching
margin and attenuation-underflow flag. Those diagnostics are numerical evidence,
not a proof of physical pole classification or physical error bounds.

## Prospective Python contract — not implemented

The eventual binding should preserve the existing stack and units representations,
the same argument order/names and SI quantities. Illustrative usage:

```python
green = compiled.spectral_green()
dyad = green.at(source_z=source_z, observation_z=observation_z)
G = dyad.regular_m                  # complex128 array, shape (3, 3)
C = dyad.contact_coefficient_m2     # complex128 array, shape (3, 3)
E = dyad.regular_electric_from_moment(moment_a_m)
```

Matrix-axis meanings, separate distributions and explicit side/error semantics
must match Rust. No Python class or signature is stable or currently shipped by
this candidate. Batched arrays, memory layout/ownership and vectorised profile
callbacks require C07/M2 binding review; they are not silently promised here.
No numerical grid, FFT origin or proprietary consumer schema is part of the API.

## Singularities, interfaces and support

- `at` refuses coincident coordinates; `at_limit` returns a regular directed limit
  together with the distribution coefficient, never a finite spatial dipole value.
- Material-interface observation requires a side. A point source exactly on a
  material interface remains refused because its distribution needs a separately
  derived host/interface convention. Profiles can cross interfaces with C01 splits.
- Threshold/branch and unresolved matching failures propagate from C01/core. No
  artificial loss, clipping or numerical regularisation is inserted by C02.
- The exact independently located slab pole is refused; resolved near-pole values
  are returned with conditioning evidence. Not every small matching margin is a
  physical pole. Complex sheets, defective/degenerate poles and modal completeness
  remain separate investigations; a pole expansion does not replace continua.
- Relative field accuracy can degrade in exponentially underflowed tails or when
  profile regular and contact terms cancel; retain the C01 diagnostics/tolerances.
- Scalar adapters require structurally isotropic regions. Coupled adapters reuse
  C01's qualified tensor support. There is no hidden fallback or stronger material
  claim merely because the electric dyad can be formed.

## Validation and review

Analytic homogeneous dyads independently check every matrix component and contact
coefficient. Complex moment action is compared with driven solutions, and full
tensor action with the independent Cartesian Maxwell resolvent. Scalar and tensor
layered reciprocity, interface normal/tangential continuity, directed coincident
jumps, profile delegation and near/exact pole failure behaviour are tested.
Performance evidence separately measures the explicit dyad and direct point solve.
The C01 accepted source archive and source tuple are preserved. C02 returns for
review before C03 implementation or stable API/release promotion.
