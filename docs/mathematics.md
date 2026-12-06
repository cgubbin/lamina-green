# Driven layered Maxwell formulation

5 December 2026. Backend-independent C01 foundation; no modal-completeness claim.

## Conventions and physical units

Use exp(-i omega t), z increasing from lower to upper, h=Z0 H and k0=omega/c.
The planar forward transform is
`fhat(k,z)=integral d2rho exp(-i k.rho) f(rho,z)`; the inverse measure is
`d2k/(2pi)^2`. Thus Fourier current Jhat has units A, its point-current moment
`K=integral dz Jhat` has A m, and regular Ehat/Hhat have V m / A m.
For a physical dipole p at rho=0, K=-i omega p. A lateral displacement contributes
exp(-i k.rho_source). These conventions are not an unspecified plane-wave sheet
amplitude convention. Multipole, magnetic-current and magnetoelectric sources
are outside this first kernel.

`Length` and `AngularFrequency` come from lamina-units. Conversion to core's
canonical cm and cm^-1 occurs internally; input moments and output fields retain
the declared SI Fourier units. Scalar primary amplitudes are TE E_s and TM h_s;
both therefore have the same V m units. They are not unit-power amplitudes.

## Structure and numerical backend independence

The physical input is an existing `Stack<M,f64>`, including MaterialStack,
TensorStack and the AnalyticalTensorStack used by mode's ModeStack. There is no
Green-specific epsilon/thickness schema. Core retains material sampling, tensor
rotation, branch/subspace selection, propagation and scattering/transfer algebra.

Core's state is t=(Ex,h_y,Ey,-h_x). Source insertion and six-field reconstruction
are independent of Transfer2, Scatter2, Transfer4 and Scatter4. An adapter supplies
directional tangential bases and reflection/transmission maps in those bases.
Scalar TE/TM separation is a reference adapter detail, not the physical problem's
representation. Coupled adapters must be validated on scalar reductions and full
rotated epsilon/mu fixtures before C01 is complete.

## Full-tensor Maxwell source jump

The equations are curl E=i k0 mu h and curl h=-i k0 epsilon E+Z0 Jhat.
All tensors below are the existing core Tensor3 values in the stack frame.
For an electric current K delta(z-zs), source inside a homogeneous region,
the normal Ampere row gives a distributional electric term

```text
E_contact = A delta(z-zs)
A = (0,0,-i Z0 Kz/(k0 epsilon_zz)).
```

This is a coefficient of a distribution, with units V m2, not a finite value
of Ez at the source. Integrating both curl equations gives

```text
Delta Ex = Z0 kx Kz/(k0 epsilon_zz)
Delta Ey = Z0 ky Kz/(k0 epsilon_zz)
Delta h_y = -Z0 (Kx - epsilon_xz Kz/epsilon_zz)
Delta (-h_x) = -Z0 (Ky - epsilon_yz Kz/epsilon_zz).
```

Off-diagonal epsilon terms are essential: omitting them treats a normal current
incorrectly in a full tensor medium. `source::electric_jump` implements this
four-state jump; its test independently substitutes it and A into the
distributional curl equations. Removing A is a negative control and fails.
Interface-supported point currents require a separate convention and are
explicitly refused in the current reference adapter, rather than assigning an
arbitrary host epsilon. Singular longitudinal components are explicitly refused.

## Source-plane matching

Let U,D be the 4x2 upward/downward directional bases of the source region;
R_lower maps downward coefficients to upward reflected coefficients, and R_upper
maps upward coefficients to downward reflected coefficients. Then

```text
t(zs+) = (U + D R_upper) a_up
t(zs-) = (D + U R_lower) a_down
[U + D R_upper | -(D + U R_lower)] [a_up; a_down] = Delta t.
```

Solve this four-dimensional system directly with conditioning evidence. This
does not rely on diagonal TE/TM loads and is unchanged when an anisotropic
adapter supplies dense 2x2 reflection maps. Independent changes of basis in U
and D must transform the reflection maps and amplitudes covariantly; the physical
states remain invariant. This is covered by a non-diagonal basis-change test.
An unresolved matching matrix is not automatically a physical pole or exceptional
point: basis rank and chart conditioning can also fail.

In the scalar reference, substack reflection/transmission comes from public core
RealAxisEvaluator calls using Transfer2 or Scatter2. It does not duplicate core's
private cascade. Intermediate propagation to observation cuts is another bounded
loaded two-port solve; no backwards-growing evanescent propagation is introduced.
Attenuation exponents exceeding 700 are flagged as possible IEEE underflow.
No claim of relative accuracy is made for underflowed exterior tails.

## Full-vector regular reconstruction

Away from a point source, the normal curl rows determine

```text
Ez = [-(kx h_y-ky h_x)/k0 - epsilon_zx Ex - epsilon_zy Ey]/epsilon_zz
hz = [(kx Ey-ky Ex)/k0 - mu_zx h_x - mu_zy h_y]/mu_zz.
```

Together with the tangential state these give all six physical components.
`source::reconstruct` uses the full epsilon and mu tensors. Tests check the normal
Maxwell rows for rotated anisotropic epsilon and mu. Regular source limits are
one-sided; no coincident value is silently averaged and A is returned separately.
Core/current point reconstruction does not assert a finite three-dimensional
Green value at a dipole's own position.

## Scalar analytic reference and future dyad contract

For homogeneous isotropic epsilon and mu=1, let
`kappa=sqrt(epsilon k0^2-|k_parallel|^2)` on the outgoing branch and
`v_sigma=(kx,ky,sigma kappa)`. For z!=zs,

```text
Ehat = -k0 Z0 exp(i kappa |z-zs|)/(2 kappa)
       * [I - v_sigma v_sigma^T/(epsilon k0^2)] K
hhat = (v_sigma cross Ehat)/k0.
```

This independent dyadic expression validates every electric-current orientation,
both observation directions, normal/rotated incidence and evanescent spectra.
It includes exact zero-radiation orientations: comparisons use a declared source
scale rather than a relative error on a vanishing expected field.

The future C02 electric Green contract is
`Ehat = i omega mu0 Gtilde Jhat`, with
`(curl_k mu^-1 curl_k-k0^2 epsilon) Gtilde = I delta(z-zprime)`.
For isotropic media its contact coefficient is `-zz/(epsilon k0^2)`.
This is a spectral distribution, not the full spatial Green tensor. Physical
reciprocity compares `Gtilde(k,z,zprime)` with transpose
`Gtilde(-k,zprime,z)` for reciprocal constitutive media.

Real-axis outgoing/decaying branches use limiting absorption. No artificial loss
is added numerically. Near a cancellation-dominated scalar threshold, the
reference adapter refuses when `|epsilon k0^2-q^2| <= 64 eps_machine
(|epsilon| k0^2+q^2)`. This is a support refusal based on radicand uncertainty,
not smoothing of the threshold. Complex continuation and modal residues require
their own sheet and pairing evidence under C05.

## Next continuous operators

C03 defines exterior amplitude maps with common reference planes for an entire
source profile/basis; point-source amplitudes with different reference planes
cannot simply be added. C04 uses the appropriate Hermitian outward flux metric.
For lossless isotropic exteriors and current primary amplitudes,
`W_TE=Re(kappa)/(2 k0 Z0)` and `W_TM=Re(kappa/epsilon)/(2 k0 Z0)`.
The resulting spectral power has W m2 units and becomes W after planar spectral
integration. Coupled channels require the state flux metric in their actual
basis. Exterior radiation is not material absorption or total source work.

## Continuous current profiles

For a finite-support Fourier volume current Jhat(z') [A], linearity gives

```text
Ehat(z) = integral K_E(z,z') Jhat(z') dz' + A_epsilon Jhat(z)
Hhat(z) = integral K_H(z,z') Jhat(z') dz'.
A_epsilon Jhat = (0,0,-i Z0 Jhat_z/(k0 epsilon_zz)).
```

Here K is the regular point-response kernel per unit electric moment. The local
term is the analytic application of the delta distribution, not an extra sampled
point moment. It vanishes outside source support. At material/profile/support
boundaries the caller selects a directed limit. The profile callback receives
that limit for the local term; ordinary interior integration nodes use Above.
Interface-supported delta moments are not inferred from discontinuous profiles.

quad-rs integrates the six components (Ehat,Z0 Hhat) together over physical metres,
split at all material interfaces, declared profile discontinuities and z'=z.
Absolute tolerance has V m units; relative error uses the maximum component of
the integrated six-vector. The local contact term is exact and excluded from that
quadrature norm. Its cancellation with the regular integral can reduce relative
accuracy of the total field; use an absolute tolerance appropriate to the task.

quad-rs 0.4.0 scales its own relative diagnostic by max(mean_component,1), which
is unsuitable as a field-relative SI criterion. The wrapper uses its absolute
controller, tightens the absolute target to the requested six-vector scale, and
checks the returned error explicitly. Repeated passes share one callback budget;
diagnostics include pilot work. Estimates are not rigorous physical error bounds.
Failure of the callback, matching system, evaluation budget or convergence remains
explicit. No integration algorithm is reimplemented.

Tensor profile fixtures independently integrate Cartesian Maxwell-symbol pole
residues analytically in z'; their agreement does not imply completeness of a
discrete modal expansion in layered media. Projected kernels and profile exterior
amplitude maps with common reference planes remain C03/reduce work.
