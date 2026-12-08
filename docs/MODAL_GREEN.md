# Physical modal Green residues

Introduced in Rust0.1.0-alpha.4 / Python0.1.0a4. This functionality is absent
from alpha3. Direct and projected Green evaluation remain independent references.

## Conventions and physical source

Use exp(-i omega t), forward planar transform integral exp(-i k.rho) d²rho,
and inverse measure d²k/(2pi)². SI wave numbers are angular inverse metres.
The electric dyad satisfies

    (curl_k mu_r^-1 curl_k - k0² epsilon_r) G = I delta(z-z'),
    Ehat = i omega mu0 integral G Jhat dz'.

Jhat has units A for a physical volume-current density A/m²; a point vertical
source is Jhat(z)=p delta(z-zs), with p in A m. Ehat has V m. For t=(Ex,h_y,Ey,-h_x),
h=Z0 H, integration of the distributional Maxwell equations gives

    nu = pz / epsilon_zz,
    B p = Z0 (kx nu/k0, -(px-epsilon_xz nu),
               ky nu/k0, -(py-epsilon_yz nu)),
    E_contact = -i Z0 nu/k0 e_z delta(z-zs).

The current is complex-linear; no conjugation is applied. This is exactly the
existing Green electric source map. It includes the longitudinal current in
both tangential jumps and the separate normal electric distribution.

## Regular field reconstruction

Given the tangential state, hx=-t3,hy=t1,Ex=t0,Ey=t2. Off the source,

    Ez = [-(kx hy-ky hx)/k0-epsilon_zx Ex-epsilon_zy Ey]/epsilon_zz,
    hz = [(kx Ey-ky Ex)/k0-mu_zx hx-mu_zy hy]/mu_zz.

Physical H=h/Z0. Use the observation material for reconstruction and source
material for B. Full tensor values/rotations and analytic constitutive jets
remain owned by core. No separate Maxwell generator is introduced.

## Analytic resolvent and residue

Core uses outgoing analytic bases N=[L(zs)|-R(zs)], with N a=-B p.
Its source-jump response is Gamma=-C_t N^-1, while its existing residue already
contains the minus sign. If Q_s=Res_s Gamma is the core4x4 tangential residue,

    Res_s H = C_E Q_s B,
    Res_s G = (C_E Q_s B)/(i omega_n mu0).

Here H maps current moment p to regular electric Ehat. B and C_E are evaluated
at the pole; their derivatives are not extra residue terms when analytic there.
Do not change the core denominator or add another minus sign. Core retains its
one-dimensional-nullity, declared simple order, derivative seed and nonzero
transversality checks. A geometric null space alone does not prove simple order.

The initial supported physical poles are isolated simple guided beta poles,
fixed positive real k0 and ky=0. Core constitutive evaluation retains the original scalar/tensor analytical
Stack; the initial exteriors must be positive real and structurally isotropic.
The context fixes frequency and derives both exterior values and beta jets from
one anchored expression, with kappa_a=i sqrt(beta_a²-epsilon*mu*k0²),

    kappa(beta)=kappa_a sqrt[(epsilon*mu*k0²-beta²)/kappa_a²].

The relative squared-root argument must stay in the open right half-plane
(Re>64eps); otherwise the context refuses the requested coordinate. No sign
switch is selected adaptively. The caller's explicit local premise excludes
unhandled operator/material singularities in the validation neighborhood. Finite numerical samples do not prove that premise.
No global causal-sheet inference or automatic modal search is supplied.

## SI and spectral-coordinate conversion

Core depths are centimetres; public physical depths are Length values, converted
independently. k_SI=100 k_cm, so tangential propagation phases are identical.
B depends on kx/k0, while its contact term and physical prefactor use SI k0.
The core residue is with respect to the declared inverse-centimetre coordinate:

    Res_betaSI G = 100 C_E Q_betaCM B/(i k0SI Z0).

G itself has metres; its betaSI residue is dimensionless. H has ohms and its
betaSI residue has ohms/metre. More generally, if t=f(s),
Res_t G=f'(s_n) Res_s G. For n_eff=betaSI/k0SI at fixed k0,
Res_neff G=Res_betaSI G/k0SI. A frequency residue would require its own
validated frequency/material/exterior derivative support; it is not implied by
this fixed-frequency beta contract.

## Contact term and coincidence

The dyad contact coefficient is

    D = -e_z e_z^T/(k0SI² epsilon_zz), in m².

It is analytic in beta in the declared fixed-frequency neighborhood, so has
zero modal residue. The off-pole reference returns it separately: it is required
for the complete Green distribution and weak/profile projection, not added to
the isolated pole numerator. Material singularities are excluded. The legacy point-residue and off-pole calls require distinct finite-layer
interiors. Candidate P02 adds `coincident_residue` for the unique regular
interior modal coefficient; see [its derivation and qualification](COINCIDENT_RESIDUES.md).
No coincident full-Green trace or interface host assignment is introduced.

## Reciprocity and gauge

Here beta is the **signed** kx coordinate at ky=0, not the nonnegative
magnitude of the in-plane wavevector. z is the out-of-plane coordinate.
For reciprocal epsilon=epsilon^T and mu=mu^T, real-space source/observer
exchange reverses rho-rho' and swaps z,z'. Fourier transformation therefore
gives G(beta;z,z')=G(-beta;z',z)^T. It does not reflect either depth about z=0. Consequently residues with respect to beta obey
R_+(z,z')=-R_-(z',z)^T: the minus sign is the derivative of spectral reversal.
This is a transpose, not a Hermitian adjoint. Complex source superposition and
nonzero complex left/right modal gauge rescaling must leave the result invariant.

## Subsequent bounded developments

1. Integrate physical residue source/observation factors against distinct
   continuous profiles, retaining independently controlled quadratures.
2. Construct projected modal residues; distinguish weak pairing from dual-basis
   coefficient extraction and power or resolvent normalisation.
3. Subtract validated physical pole terms from the independent direct projected
   Green operator and validate the analytic remainder before acceleration.
4. Qualify coincident regular traces/contact distributions separately.
5. Compare layer-local separation, analytic integration, reusable couplings and
   adaptive remainder evaluation under the independent acceleration work package.

No complete modal sum, radiation-continuum replacement, Sommerfeld acceleration,
FFT-VIE, GF-SIEM, self-consistent solver or planar discretisation is introduced.

## Rust consumer API

```rust
use lamina_core::{Stack, CoupledPoleOrder, material::Constant};
use lamina_green::{AngularFrequency, Complex, GuidedBetaGreen, LayerPoint,
    Length, LocalAnalyticAssumption, PlanarBackend};
let stack = Stack::from_analytical_materials(Constant::vacuum(), Constant::vacuum())
    .analytical_layer(Constant::dielectric(4.0), Length::centimetres(0.6)).finalise();
let beta = Complex::new(390.8154005915595, 0.0); // signed inverse metres
let operator = GuidedBetaGreen::compile(&stack,
    AngularFrequency::radians_per_second(240.0 * 299_792_458.0), beta.re,
    PlanarBackend::Scatter4, LocalAnalyticAssumption::DeclaredLocallyAnalytic)?;
let source = LayerPoint::new(0, Length::centimetres(0.39));
let observer = LayerPoint::new(0, Length::centimetres(0.17));
let residue = operator.residue(beta, CoupledPoleOrder::Count(1), source, observer)?;
let direct = operator.at(beta + Complex::new(1e-3, 2e-3), source, observer)?;
```

`at` returns the existing owned `SpectralDyad`, including `regular_m`, separate
`contact_coefficient_m2` and minimum matching margin. No source conjugation is
applied by `regular_electric_from_moment`. `residue` returns
`ElectricGreenResidue` with `green_residue`,
`current_response_residue_ohm_per_m`, original `core_evidence`, coordinates and
local assumption. `effective_index_green_residue_m` applies the coordinate
Jacobian at fixed frequency. The current moment application returns the residue
of Fourier E, in volts. `Count(1)` remains an explicit reconciled local-order
obligation, not a count inferred by this constructor.

The optional `modal` feature adds `GuidedBetaGreen::from_mode_point`, retaining
the actual accepted point and its provenance. Its held frequency and exterior
signature must agree with this bounded guided sheet. A local premise and
simple-order declaration remain required. Default Rust Green is mode-free and
supports Rust1.87; optional published mode0.3.1 requires Rust1.94.

## Python consumer API

```python
import numpy as np
import lamina
import lamina_green as green
stack = lamina.Stack(1.0, [lamina.Layer(4.0, 0.006)], 1.0)
operator = green.GuidedBetaGreen(stack, 2*np.pi/240.0, 390.8154005915595,
    local_assumption=green.LocalAnalyticAssumption.DECLARED_LOCALLY_ANALYTIC)
source = green.LayerPoint(layer=0, depth_m=0.0039)
observer = green.LayerPoint(layer=0, depth_m=0.0017)
r = operator.residue(390.8154005915595, source=source, observer=observer,
                     local_count=1)
g = operator.at(390.8154005915595 + 0.001j, source=source, observer=observer)
```

Result matrices are readonly C-contiguous `complex128`, shape `(3,3)`, Cartesian
row/column order x,y,z. Layer coordinates are relative to that layer, not global
z. Python uses the existing public `lamina.Stack.constitutive_tensors` bridge
at one fixed real frequency. Its snapshot is exact for the beta-only operation;
it supplies no frequency continuation or frequency/material derivatives.
Changing frequency or material state requires a new operator. No modal search
is invoked. `ModalGreenFailure.kind` preserves order, geometry, chart or
numerical refusal categories; unresolved source matching retains its margin.

## Cost and qualification boundary

Compilation reuses immutable geometry and fixed-frequency physical tensors.
Each spectral call retains a fresh core analytic state; `at` applies three unit
sources, and `residue` uses one checked matching pole factorisation and the
separable physical source/field maps. There is no dense spectral Jacobian or
profile/grid cache. The core analytic basis envelope can fail before the driven
scattering path in thick evanescent/nonnormal structures. Isolated pole residues
are not a field-space completeness statement or a replacement for direct G.
Independent scalar Wronskians and separately assembled tensor Maxwell/Taylor
propagators provide value, contour and scale tests. Passing a subset of fixtures
is not release qualification; the bounded scientific review and package/compiler/wheel gates are recorded
with the release evidence. This API is introduced in alpha4/a4.

### Projection and analytic pairing decisions for the next tranche

With fixed dimensionless source/observation shapes, first project by continuous
quadrature: R_mn = integral dz dz' phi_m(z)^dagger R(z,z') psi_n(z'). The
betaSI Green-residue matrix has m²; its current-response residue has ohm m.
No Gram inverse or power normalisation is implicit. Check independent quadrature
refinement and A-dagger R B covariance before reusing low-rank factors.

Core factors are associated with their matching plane and SVD coefficient gauge.
Do not assume separately returned factors at different source points share one
global gauge. A first projected reference can integrate the physical point
residue; reusable separated couplings need an explicit common-normalisation or
gauge-alignment contract and independent comparison.

If profiles depend on complex beta, phi(beta)^dagger is generally not a
holomorphic observation row. A complex resolvent projection must specify an
analytic dual/continuation, or initially hold the observation basis fixed. T05's
support for wavevector-dependent profiles is preserved; it does not establish
that an arbitrary beta-dependent sesquilinear pairing has a meromorphic
continuation. Decide that contract separately before projected modal APIs.

After matched projection, define a pole-subtracted remainder from the direct
operator using exactly the same sheet, physical units and pairing. The analytic
contact contribution stays in the direct remainder and is still counted once.
Qualify coincident interior traces through directed limits before extending this
API; qualify interface source sheets separately. Radiation continua, branch cuts
and non-pole terms remain essential. Acceleration of those terms is independent
research; a finite modal sum is not a complete Green operator.
