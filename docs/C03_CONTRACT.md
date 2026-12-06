# C03 — outgoing source-to-channel operators

## Physical convention

The operator maps electric moments or finite continuous vertical current profiles
to lower/upper outgoing complex amplitudes at fixed physical reference planes.
It borrows the accepted CompiledBackground and supports every eligible backend.
Full-tensor interiors remain supported on coupled backends. This initial TE/TM
channel contract requires structurally isotropic, positive, lossless exterior
epsilon and mu; unsupported anisotropic/absorbing exteriors are explicitly refused.

Use C01's exp(-i omega t), Fourier conventions and SI units. For q = |k_parallel|,
let p = k_parallel/q and s = zhat cross p. At q = 0 choose p = xhat, s = yhat;
TE/TM then label a reproducible basis of the degenerate transverse plane.

The primary amplitude is E_s for TE and h_s = Z0 H_s for TM, both in V m.
These are physical primary fields, not core's half-primary coefficients and not
unit-power amplitudes. The ordering is lower TE, lower TM, upper TE, upper TM.

## Outgoing wave and full-vector basis

For exterior epsilon, mu, k0 = omega/c, and sigma = -1 below or +1 above:

```text
kappa = sqrt(epsilon mu k0² - q²), outgoing/decaying branch
kz = sigma kappa
k = (kx, ky, kz)

TE: E_basis = s;         h_basis = (k cross s)/(k0 mu)
TM: h_basis = s;         E_basis = -(k cross s)/(k0 epsilon)
```

Lab-frame basis vectors are dimensionless per primary amplitude. Multiplying by
the amplitudes reconstructs Ehat and hhat = Z0 Hhat at the reference plane.
The wave away from that plane is exp(i kz (z-z_ref)); evanescent waves decay in
the outward direction. At q = 0 the basis definition is conventional, while the
reconstructed physical fields are coordinate independent.

Channel metadata includes side, polarisation, reference plane, transverse and
signed normal wavevector, epsilon/mu, E/h basis vectors and regime. Each exterior
has its own light cone. Positive radicand means propagating; negative means
evanescent. Exact/unresolved thresholds are explicit failures, not smoothed states.
For a structurally isotropic exterior the radicand uncertainty guard remains
64 machine eps times (epsilon mu k0² + q²), inherited from C01 semantics.

Evanescent amplitudes can be nonzero and are retained. They are not labelled as
outgoing radiated power. No Poynting-flux or channel power operator is delivered
by C03; that is C04.

## Source-enclosing reference planes

The lower plane lies at or below the bottom interface; the upper plane lies at
or above the top interface. All point/profile support must lie between them.
Sources can occupy any supported region, including exterior regions enclosed by
the planes. No exponential backward extrapolation is used to force a source
outside this enclosure into the operator.

Point response uses C01's field limits at the common planes: Below at the lower
plane and Above at the upper plane. Physical E_s and h_s projection removes the
internal directional gauge. Profile action reuses the same C01 quadrature at
both planes and projects the resulting fields. The planes are fixed for the
whole profile, so contributions can be summed coherently.

Point-source interface deltas remain refused. Profiles can cross interfaces,
using automatic material splits plus declared source discontinuities. Contact
fields contribute no extra exterior delta: the directed planes are outside the
source support interior. All C01 source/solver/quadrature failures remain explicit.

## Rust consumer code

```rust
let compiled = DrivenProblem::new(stack, omega, [kx, ky])?
    .compile(PlanarBackend::Scatter4)?;
let operator = compiled.outgoing_channels(lower_plane, upper_plane)?;
let point = operator.electric_point(source_z, moment_a_m)?;
let profile = operator.apply_current_profile(&current, quadrature_settings)?;

// Point and profile responses use the same channel ordering and reference planes.
let b = profile.amplitudes_v_m;
let metadata = profile.channels;
let quadrature = profile.quadrature;
```

ChannelAmplitudes includes underflow evidence, optional point matching margin
and optional profile quadrature evidence. Profile settings.max_evaluations is a
shared total quadrature budget across both planes. Relative and absolute field
tolerances are applied at each plane under the existing C01 contract. Reported
plane error estimates describe the C01 Cartesian six-field norm; they are not
rigorous independent TE/TM amplitude bounds or device-level physical error bounds.
The profile callback should describe the same deterministic physical source at
each evaluation.

## Prospective Python contract — not implemented

```python
operator = compiled.outgoing_channels(lower_plane, upper_plane)
response = operator.apply_current_profile(current, settings)
b = response.amplitudes_v_m  # complex128, shape (4,), V m
channels = response.channels # lower TE/TM then upper TE/TM
```

This illustrates semantics, not a shipped Python signature. Batch layouts,
ownership, vectorised callbacks and stable Rust/Python promotion remain C07/M2.
There is no assumption that spectral coordinates belong to an FFT grid.

## Limitations and next gate

No absorbing/anisotropic exterior decomposition, magnetic source, angular-to-
spatial integral, channel power, physical derivative or self-consistent reduced
solver is included. Full-tensor interior support retains C01's bounded envelope;
generally active, highly nonnormal, indefinite or defective regimes have no broad
qualification. Underflow flags do not guarantee relative accuracy of tiny tails.
Acceptance of amplitudes does not establish energy balance or device radiation
accuracy. C04 must add physical flux metrics and independent power accounting.
