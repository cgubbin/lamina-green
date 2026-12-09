# A local pole-subtracted Green reference

Available in Rust0.1.0-alpha.10 and Python0.1.0a10.

A guided pole is useful structure in the Green operator, but it is not the
whole operator. This interface separates one qualified simple pole from the
independent direct weak projection. It retains the contact term, continuum and
other non-pole response. It does not accelerate their construction.

## Definition and units

Use the established time dependence `exp(-i omega t)` and planar forward Fourier
transform `exp(-i k.rho)`. The spectral variable is **signed** beta=kx in inverse
metres, with ky=0 and fixed positive real frequency. For fixed dimensionless
source shapes psi and observation shapes phi, let

\[
 K_{mn}(\beta)=\int dz\,dz'\,\phi_m(z)^\dagger
       [i k_0 Z_0\widetilde G(\beta;z,z')]\psi_n(z').
\]

K has units ohm m². The existing physical projected residue R_G has units m²;
its current-response residue R_K=i k0 Z0 R_G has units ohm m. The new result is

\[
 K_{\rm rem}(\beta)=K_{\rm direct}(\beta)-
           \frac{R_K}{\beta-\beta_n}.
\]

The observation pairing is sesquilinear; source coefficients and the analytic
source factor are **not** additionally conjugated. No Gram inverse, dual fit,
power normalisation or change of reference scale is implicit. Applying K to
Fourier source coefficients in amperes produces paired electric response in
volt metre². Electric Green weak matrices follow by dividing by i k0 Z0.

## Matched context

`FixedResidueProjection::pole_subtracted` receives a prepared direct background
and a qualified physical factor chart. It checks full laboratory-frame epsilon
and mu tensors in every region, frequency and all layer interfaces. Matching
only refractive indices or matrix shapes would be insufficient. The same owned
source and observation profiles are used to construct the P04 factors and the
fresh D08 direct matrix. Existing precomputed matrices cannot be attached to an
unrelated chart. Shape callbacks remain caller-owned mathematical premises:
they must be deterministic and spectrally fixed throughout this operation.

Positive real isotropic exteriors and a real isolated guided beta pole are
required. Both signs of beta are supported; residues are always taken in the
same signed SI coordinate. The entire declared window must stay on the proper
evanescent exterior sheet. The caller must establish that it contains no other
poles or operator/material singularities. The check does not certify global
analyticity or spectral completeness. Complex pointwise analytic references
remain independently available; D08 is not silently promoted to complex beta.

## Pole-centre and cancellation checks

The constructor evaluates the unsplit Transfer4 characteristic and its existing
canonical beta derivative at the supplied centre. The SI Newton displacement
is `100*f/f'_canonical`. It does **not** silently refine the centre. A correction
exceeding the caller's declared uncertainty or a 64-epsilon spectral roundoff
floor is refused. Transfer diagnostic failure is explicit even if the direct
path selected a scattering backend.

Evaluation refuses the centre, offsets below 32 times the effective uncertainty,
and coordinates outside the window. It reports `(abs(K)+abs(pole))/abs(remainder)`
with an absolute floor. A per-entry resolution indicator combines independent
inner/outer direct quadrature estimates, factor quadrature estimates, pole-centre
displacement sensitivity and arithmetic cancellation. An indicator above the
chosen absolute-plus-relative budget fails explicitly. These estimates are
numerical diagnostics, **not rigorous bounds**; they do not bound every source
of operator error. In particular D08 does not expose a successful global matching
condition bound. Independent references remain essential.

## Contact and interfaces

At fixed-frequency beta poles the longitudinal contact coefficient is analytic
and has zero residue. It nevertheless remains in the complete direct operator,
and therefore in this remainder, exactly once. It is neither included in nor
subtracted with the modal term. The regular residue's coincident interior limit
is distinct from directed off-pole traces and the complete Green distribution.
Existing interface-split quadrature and directed profile semantics are preserved.
Sources and observations retain the qualified finite-layer support envelope.

## Interfaces

Rust additions: `PoleSubtractionControls`, `PoleSubtractionError`,
`PoleSubtractedProjection`, `PoleSubtractedResponse`, `PoleSubtractionEvidence`.
Construct through `FixedResidueProjection::pole_subtracted`; evaluate a real
coordinate using independent `GreenProjectionQuadrature` controls. The result
retains the unmodified `ProjectedElectricGreen`, pole and remainder matrices,
resolution evidence, and coherent `apply_remainder`.

Python additions: `PoleSubtractionSettings`, `PoleSubtractedProjection`,
`PoleSubtractedResponse`. The constructor takes a `SpectralGreenStack`, a
`PhysicalResidueFactors` chart, distinct source/observation bases, explicit
`sesquilinear_l2` pairing and `DECLARED_SPECTRALLY_FIXED` premise. Evaluation
returns readonly `(M,N)` complex128 arrays in ohm m², real diagnostic arrays of
the same shape and per-pair direct quadrature evidence. `apply_remainder(q)`
accepts complex128 `(N,)` Fourier coefficients. See
`lamina-green-py/examples/pole_subtracted_green.py` for executable usage.

## Validation scope

The independent scalar reference solves a TM Robin boundary problem with
80-digit arithmetic. It analytically reduces the double integral to a triangular
single integral, integrates longitudinal contact separately, and establishes a
homogeneous SI absolute budget before comparing results. Tests cover positive
and negative offsets, all four backends, scalar signed poles, supported rotated
tensor interiors, fixed-profile covariance and independent quadrature refinement.
An independently integrated complex off-pole point response is compared with the
analytic Robin remainder on both imaginary rays. This is a local reference,
not a production performance or global meromorphic-completeness claim.

The direct D08 and nested point-residue P03 implementations remain independent.
No modal sum, finite part at the exact pole, general leaky/frequency-pole support,
profile derivatives, non-pole acceleration or self-consistent solver is added.
