# C04 — channel-resolved exterior radiation power

## Mathematical convention

Use the accepted C03 physical primary amplitudes: TE is E_s, TM is h_s = Z0 H_s,
both in V m, at fixed source-enclosing exterior reference planes. Positive,
lossless, structurally isotropic exteriors are required. Interior regions retain
the qualified isotropic/full-tensor support of C01–C03; no backend fallback occurs.

For one outgoing exterior wave, sigma = -1 below and +1 above; kappa = sigma*kz
has positive real part for propagating waves, or positive imaginary part for
decaying waves. Starting from outward time-averaged Poynting flux gives:

```text
S_out = sigma Re(Ehat cross Hhat*)_z / 2

W_TE = Re(kappa/mu)      / (2 k0 Z0)
W_TM = Re(kappa/epsilon) / (2 k0 Z0)

P_c = conj(b_c) W_c b_c
P_exterior = sum_c P_c
```

The diagonal weights have inverse-ohm units. Each spectral power has W m² units,
not W. Physical power is obtained by the caller's continuous spectral integral
with measure d²k/(2pi)². No planar numerical grid or discrete integration rule is
assumed by the API. Cross-polarisation flux terms vanish for the qualified TE/TM
bases; powers on the two disjoint exterior surfaces are added.

Propagating weights are positive. Lossless evanescent weights are exactly zero:
the evanescent amplitudes remain available in the response and are not called
propagating radiation. The exact/unresolved thresholds remain explicit failures;
there is no arbitrary added loss, clipping, penalty or denominator regularisation.

## Rust API

```rust
let channels = compiled.outgoing_channels(lower_plane, upper_plane)?;
let power = channels.power_operator()?;
let weights = power.flux_weights_per_ohm(); // lower TE/TM, upper TE/TM

let result = power.electric_point(source_z, moment_a_m)?;
let spectral = result.exterior_power;
let lower = spectral.lower_w_m2();
let upper = spectral.upper_w_m2();
let exterior_total = spectral.total_w_m2();

let profile = power.apply_current_profile(&current, settings)?;
let evidence = profile.response.quadrature;
let evanescent_and_propagating_amplitudes = profile.response.amplitudes_v_m;

// For amplitudes already expressed in this operator's bases and reference planes:
let spectral = power.evaluate_amplitudes(amplitudes_v_m)?;
```

ChannelPowerOperator borrows the immutable C03 operator; its metric cannot be
redefined by editing a returned metadata record. Explicit amplitudes must already
use this operator's physical primary gauge and reference planes. Arbitrary raw
core coefficients cannot be substituted without conversion.

RadiationResult retains ChannelAmplitudes, including evanescent coefficients,
reference planes, basis metadata, underflow diagnostics, point conditioning or
profile quadrature evidence. Profile action delegates to C03 without forming a
large source Jacobian or projected matrix. Source, support, spectral and callback
failures propagate unchanged. Nonfinite amplitudes and overflowing powers are
explicit errors. No unavailable absorption or derivative is replaced by zero.

## Explicit accounting boundary

ExteriorPower.accounting is LowerUpperPropagatingExteriorsOnly. The returned
numbers do not include material absorption, guided excitation, reactive response
or total source work. The name total_w_m2 means total exterior power only.
Their absence does not mean they vanish. A lossy interior is permitted within
the accepted envelope, while absorbing exterior decomposition remains unsupported.

For supported test fixtures, energy balance can independently be checked using:

```text
P_supplied = -Re integral Ehat dot conj(Jhat) dz / 2
P_abs = k0/(2 Z0) integral [Ehat† Im(epsilon) Ehat
                           + hhat† Im(mu) hhat] dz
P_supplied = P_exterior + P_abs       (when these exhaust the channels)
```

For tensor media the loss matrices are the anti-Hermitian constitutive parts,
(epsilon-epsilon†)/(2i) and similarly for mu. The scalar absorber validation uses
ordinary Im(epsilon). Production C04 does not compute these absorption/work
integrals. A tangential point-sheet source has an unambiguous continuous
tangential electric field for its work calculation; a normal delta source has
distributional self-products and is not assigned an arbitrary finite work value.

## Projected controls, not a production basis API

For source profiles psi_n with channel columns B_cn, the test-only projected
operator is R = B† W B. It is Hermitian positive semidefinite because W is real
nonnegative. Under a complex source-coordinate change q = A q_new, R_new = A† R A.
Tests use nonorthogonal profiles, a known exact dependence/null vector, direct
quadratic application and an independent NumPy eigensolver. These are validation
controls, not delivery of REDUCE.D05's production projected radiation kernels.

## Python and release state

Prospective Python semantics mirror Rust, with complex128 amplitudes of shape
(4,) and float64 channel spectral powers of shape (4,), explicit W m² naming and
the same accounting/evidence. There is no implemented or stable Python binding
in this candidate. Array batching, physical derivatives, packaging and compatibility
validation remain C06/C07/M2 work.

Quadrature estimates remain numerical field estimates, not rigorous propagated
power or device-model error bounds. Underflowed tails retain their existing
limitations. A correct exterior power operator does not validate externally
reconstructed source fields or make a reduced solution self-consistent.
