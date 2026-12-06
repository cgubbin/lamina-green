# Lamina radiation integration handoff

Validated release checkpoint: **6 December 2026**. This document and its example
are self-contained; no Lamina development history or proprietary software is
needed. The release estimates exterior radiation from supplied continuous
currents. It does not replace a device solver or provide self-consistent back-action.

## Released packages and installation

| Registry | Package | Version | Purpose |
|---|---|---|---|
| PyPI | `lamina-py` | `0.3.1` | Existing stack/material and continuous mode API; import `lamina` |
| PyPI | `lamina-green` | `0.1.0a3` | Factorised exterior radiation; import `lamina_green` |
| crates.io | `lamina-core` | `0.2.3` | Planar electromagnetic backends |
| crates.io | `lamina-mode` | `0.3.1` | Continuous modes, fields and normalisation |
| crates.io | `lamina-green` | `0.1.0-alpha.3` | Continuous driven, Green and radiation operators |
| crates.io | `lamina-units` | `0.1.1` | Shared Rust physical units |
| crates.io | `quad-rs` | `0.4.1` | Continuous vertical quadrature |

Use a fresh environment. This exact installation was tested with CPython 3.13:

```sh
python3.13 -m venv lamina-integration
. lamina-integration/bin/activate
python -m pip install --index-url https://pypi.org/simple --only-binary=:all: \
  'lamina-py==0.3.1' 'lamina-green==0.1.0a3' 'numpy==2.5.5'
python -m pip check
```

The published manylinux2014 x86_64 ABI3 wheel was qualified on Linux with Python
3.10 and 3.13. Other Python versions are covered by the wheel's ABI tag, but were
not separately exercised in this release matrix. macOS, Windows, ARM and GPU
support are not claimed. Installing the wheel requires no Rust toolchain.
Building the Rust library requires Rust 1.87; building Python bindings requires
Rust 1.94. Installing Rust packages is unnecessary for a Python consumer.

## Executable integration example

Download and run the public example:

```sh
curl -fLO https://raw.githubusercontent.com/cgubbin/lamina-green/lamina-green-py-v0.1.0a3/lamina-green-py/examples/slab_mode_radiation.py
python slab_mode_radiation.py --output slab-result.json
```

The companion `slab_mode_radiation.py` is also included with this handoff. It:

1. Builds a generic asymmetric dielectric slab using `lamina.Stack`.
2. Enumerates its continuous TM guided mode with explicit completeness checking.
3. Obtains full vectorial electric fields and verifies the existing exact signed
   power integral. The selected mode has effective index 1.5864820409137081 and
   unit forward power 1 W/m at wavelength 1.55 micrometres.
4. Defines two piecewise vertical permittivity-contrast intervals and computes
   `J = -i omega epsilon0 Delta_epsilon E`.
5. Samples each interval using directed modal limits. It does not interpolate
   the normal electric field across a material interface.
6. Converts physical currents to dimensionless source shapes using an explicit
   reference current density, supplies analytic travelling-Gaussian Fourier
   amplitudes, evaluates arbitrary spectral coordinates and reports both exterior
   spectral powers. Profile refinement is checked independently.

This is a prescribed-source integration smoke test, not a device-loss benchmark.
The finite Gaussian window broadens the travelling source's spectrum. Its
radiation must not be interpreted as intrinsic loss of an ideal infinite guide.

## Actual Python API

```python
lamina.Stack(left, layers, right, ...)  # existing Lamina materials/geometry
lamina.GuidedRequest(wavelength_m, family="all", ...)
lamina.enumerate_guided_modes(stack, request, strict=False)

# GuidedBasis methods:
basis.field_arrays(z_m, modes=None, side="+z") -> (E, H)
basis.field_integrals(first_mode, second_mode=None, forms=("power_flux",))

# Existing-stack value sampling:
stack.constitutive_tensors(wavelength_m) -> (epsilon, mu, isotropic)

# Radiation API:
green.SourceProfile(z_m, values)
green.SourceBasis(profiles)
green.QuadratureSettings(
    relative_tolerance=..., absolute_tolerance_v_m=...,
    max_evaluations=..., minimum_interval_m=...,
)
green.RadiationStack(
    stack, wavelength_m, *, reference_planes_m, backend="scatter4",
)
radiation.evaluate(k_parallel_per_m, source_basis, *, settings=None)
batch.apply(q_fourier_a)
batch.dense_kernel_ohm_m2()
```

Use the example's explicit quadrature controls rather than assuming the defaults
are appropriate for every source. Source and observation positions are metres;
`side="+z"` and `"-z"` select directed field limits exactly on an interface.

`field_arrays` returns complex128 arrays `(n_modes, n_z, 3)` in lab `(x,y,z)`
order: E in V/m, H in A/m. Guided fields have the mode API's unit signed-power
normalisation. Do not transfer that assumption to arbitrary modal or QNM
normalisations without the appropriate physical amplitude convention.

`constitutive_tensors` reuses existing material models and rotations. It returns
immutable relative epsilon/mu arrays, complex128 `(n_regions,3,3)`, and bool
structural-isotropy flags `(n_regions,)`. Region order is lower exterior, finite
layers, upper exterior. It is a fixed-wavelength value snapshot, not a derivative.

## Radiation array contract

Let K be the coordinate count, N the source count and C=4 the channel count.

| Value | Shape | dtype | Units |
|---|---|---|---|
| `k_parallel_per_m` | `(K,2)` | float64 | 1/m |
| profile `z_m` | `(M,)` | float64 | m |
| profile `values` | `(M,3)` | complex128 | dimensionless |
| `batch.T_ohm_m` | `(K,4,N)` | complex128 | ohm m |
| `batch.W_per_ohm` | `(K,4)` | float64 | 1/ohm |
| `q_fourier_a` | `(K,N)` or broadcast `(N,)` | complex128 | A |
| `result.amplitudes_v_m` | `(K,4)` | complex128 | V m |
| `result.channel_power_w_m2` | `(K,4)` | float64 | W m² |
| optional dense kernel | `(K,N,N)` | complex128 | ohm m² |

Channel order is **lower TE, lower TM, upper TE, upper TM**. The primary TE
amplitude is E_s and the primary TM amplitude is Z0 H_s. These are physical
reference-plane amplitudes, not unit-power wave coefficients. Full electric and
impedance-scaled magnetic basis vectors are available as `(K,4,3)` arrays.
`kz_per_m`, `propagating`, `attenuation_underflow_possible`, per-profile
`quadrature_error_v_m` and `quadrature_evaluations` provide numerical evidence.

The factorised calculation is:

```python
b = np.einsum("kcn,kn->kc", batch.T_ohm_m, q_hat_a)
P_channel = batch.W_per_ohm * np.abs(b)**2
```

`batch.apply` performs checked native application and returns those amplitudes and
powers. `lower_power_w_m2`, `upper_power_w_m2` and `total_exterior_power_w_m2`
sum the appropriate channels. The optional dense kernel sums all four channel
contributions. Dense per-channel matrices can instead be constructed explicitly
from the relevant T row and W weight if needed.

## Coordinate, source and Fourier conventions

- z increases from lower to upper; the first stack interface is z=0. Modes in
  the example propagate along +x. Vector components use lab `(x,y,z)` ordering.
- Time dependence is `exp(-i omega t)`. Angular frequency is rad/s, wavelength is
  vacuum wavelength in m and transverse coordinates are real `(kx,ky)` in 1/m.
- The forward planar transform is the unnormalised integral with
  `exp(-i k.rho)`; the inverse measure is `d²k/(2*pi)²`.
- With `J(rho,z)=sum q_n(rho) psi_n(z)`, dimensionless psi means q is A/m² and
  qhat is A. Physical current profiles must be divided by an explicit reference
  current density; multiply the planar Fourier amplitudes by the same density.
- Sources are finite-support, piecewise-linear vector shapes with zero extension
  outside support. Nonzero endpoints have directed limits, not added delta
  currents. Split discontinuous contrasts/fields into separate interval sources
  in this release, and supply their consistent coefficients coherently.
- Phasors are peak amplitudes; W includes the time-average factor 1/2. Evanescent
  exterior amplitudes can be nonzero while propagating-power weights are zero.
- The caller integrates spectral W m² with 1/m² weights, including the inverse
  Fourier measure, to obtain W. An unweighted sum of arbitrary spectral points is
  not a radiation power in watts.

## Supported physical envelope and failures

Existing scalar stacks work on all four eligible backends. Full-tensor interiors
use `scatter4` or `transfer4`; they are not silently scalarised. Use scattering
for thick or strongly evanescent structures; transfer retains its range limits.
Exterior radiation currently requires structurally isotropic, positive lossless
epsilon and mu. Finite layers require positive thickness. Closed terminations,
singular longitudinal constitutive cases, unresolved poles and exact/unresolved
light-cone thresholds are unsupported explicitly. No arbitrary loss or threshold
regularisation is inserted. Each exterior has its own light cone.

`BatchEvaluationError` reports `index`, `wavevector_per_m`, `cause` and, where
applicable, `basis_index`. A failed batch returns no numeric placeholder rows.
Smaller batches can isolate failed coordinates. Retain evidence rather than
substituting zero, NaN, an arbitrary penalty or a presumed physical infeasibility.

## Ownership, reuse and performance

Source objects own their samples. `RadiationStack` owns an immutable material
snapshot at one wavelength. Arrays are immutable and survive destruction of the
input objects. Exports use bulk copies into owned bytes, not per-element Python
conversion; native data are retained for checked application, so memory includes
both exports and native storage. Projection releases the GIL.

Cache the stack snapshot per physical stack/wavelength/backend and the source
basis per chosen vertical shapes. Cache T/W for repeated coefficient evaluations
at the same ordered coordinates and reference planes. Recreate snapshots and
dependent source profiles after changing physical parameters or wavelength.
Coordinate order is preserved. Supply bounded batches to control memory.

Factor storage/application are O(KN); optional dense storage is O(KN²). A measured
four-coordinate, 128-profile workload used 32,896 bytes for T/W exports versus
1,048,576 bytes for dense R; projection took about 0.923 s and checked application
about 61 microseconds on one host. These are observations, not runtime guarantees.
Basis construction, quadrature complexity and retained native data also matter.

## Differentiation contract

This release does not expose physical-parameter derivatives of the Green/radiation
operator. Frozen snapshots are not zero derivatives. At fixed T/W, the source
functional has the exact mathematical action

```text
b = T q
g = T† W b = dP/dq*
dP = 2 Re(dq† g)
```

It can be computed from public arrays without constructing dense R. Translate
this explicit complex convention into the external framework's cotangent
convention. Differentiation through masks, sampled field reconstruction, planar
FFTs/integration and discrete solver evolution belongs to the consumer. This is
not an implemented physical-parameter adjoint or a total derivative through a
changing source basis. Comprehensive physical-parameter derivatives are not part of this alpha release. Fixed-kernel source gradients and continuous profile helpers are available as described below.

## Validation and interpretation

- Green: 61 retained Rust tests on Rust 1.87/stable and extracted registry-only
  crates. Existing homogeneous/interface/tensor/source/Green/flux references are
  retained; no scientific tolerance was relaxed.
- Python: both published wheel matrices pass. A fresh environment containing
  only public-index artifacts passes 455 combined mode/bridge/radiation tests.
- Independent Gaussian/Fresnel/profile-integral and Fourier controls verify direct,
  projected, factorised and dense power, complex basis changes, both light cones,
  and vertical/spectral refinement. Spectral order12→16 changes the synthetic
  integrated power by about1.20e-9 relative.
- The executable slab smoke confirms the complete mode/field/current/radiation
  path. Its profile refinement is an approximation check, not a rigorous bound.

Public runs: [mode bridge publication](https://github.com/cgubbin/lamina-mode/actions/runs/47629324326),
[Green full qualification](https://github.com/cgubbin/lamina-green/actions/runs/47666436803),
[Green Python publication](https://github.com/cgubbin/lamina-green/actions/runs/47666437139).
Published Rust/Python Green source commit:
`f3a4d5c9a92287d70daf81c986c0d6c90063ec11`.

Separate three questions: correctness of Lamina's continuous operator, accuracy
of the reconstructed current, and accuracy of the resulting device estimate.
The consumer must establish background choice, incident/scattered separation,
port/window treatment, truncation radiation, vertical-mode adequacy and avoidance
of double-counted loss. Exterior power excludes absorption, guided excitation
and total source work. Do not accept unexplained loss of an ideal straight guide.

## Recommended next integration steps

Run the supplied example unchanged, then replace its analytic planar amplitudes
with a small independently understood source reconstruction. Check all units and
normalisations, compare direct and factorised powers, refine vertical profiles
and spectral integration, and test straight-guide/window limits before device
claims. Add weak perturbations before strong scattering or mode conversion.

Continuous profile/contrast/current helpers, finite-window L2 conditioning diagnostics and a checked fixed-kernel source-gradient API are released in alpha2. See [the continuous profile guide](T05_PROFILES.md) for actual signatures, shapes and executable consumer code. The mode adapter accepts GuidedBasis; no new QNM normalisation is implied. Source tabulation remains explicit and approximate.

Run the multi-reference current and coherent-radiation example:

```sh
curl -fLO https://raw.githubusercontent.com/cgubbin/lamina-green/lamina-green-py-v0.1.0a3/lamina-green-py/examples/continuous_sources.py
python continuous_sources.py --output continuous-sources.json
```

The fixed-kernel derivative is `batch.power_gradient_q_conjugate(q_hat, channel_weights=None)`, returning complex128 `(K,N)` in V m². For real channel weights, `dP=2 Re(dq†g)`. A shared q vector broadcasts without automatically summing gradients over spectral coordinates; apply the caller's integration weights and sum explicitly. Kernel, physical-parameter and basis derivatives are not supplied.

Physical operator derivatives, modal Green residues and self-consistent reduced solvers remain separate work. Value-level projected electric Green operators are released as described below. No FDTD-specific integration is supplied.

## Released projected electric Green response

Alpha3 additionally supplies real-spectral electric Green projection between distinct finite source and observation profiles. It reuses the same existing isotropic/full-tensor Stack and eligible backends; no mode solve or radiation reference planes are required. This is a weak electric response, not a self-consistent solver. See [the complete projection API](PROJECTED_GREEN.md).

```python
weight = green.SampledProfile(green.ProfileKind.DIMENSIONLESS_VECTOR,
    [([0., 400e-9], [[0., 0., 1.]]*2)])
observations = green.ObservationBasis((weight,))
operator = green.SpectralGreenStack(stack, wavelength_m, backend="scatter4")
projected = operator.project_electric(
    source_basis=source_basis, observation_basis=observations,
    pairing="sesquilinear_l2")
batch = projected.evaluate(k_parallel_per_m)
u = batch.apply(q_hat)                    # complex128 (K,M), V m²
G = batch.green_matrix_m3                  # optional complex128 (K,M,N)
K_current = batch.current_response_ohm_m2  # optional complex128 (K,M,N)
# One-off action without assembling M-by-N matrices; performs new field solves:
one_off = projected.apply(k_parallel_per_m, q_hat)
u_direct = one_off.electric_v_m2
```

Here source_basis is an existing dimensionless SourceBasis (for mode-derived physical currents use source_basis_from_currents), k_parallel_per_m is real float64(K,2), and q_hat is complex128(N,) or(K,N) in A. Observation weights are dimensionless. For an electric-field observation profile, use observation_basis_from_profiles with an explicit positive reference_field_v_per_m and OBSERVATION role; unbounded modal profiles require an explicit finite observation window. No Gram inverse or physical normalisation is inserted. The electric weak matrix has m³, K_current=i omega mu0 G has ohm m², and the paired response has V m². It is neither a point field nor radiated power.

Local contact is included once analytically. Independent source and observation quadrature controls and their numerical evidence are available through GreenProjectionSettings; the guide states estimate units for cached and coefficient-specific paths. Fixed-kernel radiation source gradients remain available, but general Green/physical-parameter/basis derivatives are not supplied.

Construction is expensive in this reference formulation: the measured M=N16,K8 case took97s to build a matrix,6.1s for one-off action and0.12ms for cached application. These are local timings, not portable guarantees. Cache/reuse caller bases and projected batches when appropriate. The caller still owns planar FFTs, discretisation, weights and device-level validation. No production-scale performance claim is made.

An executable independent homogeneous reference and scaling example is included:

```sh
curl -fLO https://raw.githubusercontent.com/cgubbin/lamina-green/lamina-green-py-v0.1.0a3/lamina-green-py/examples/projected_green.py
python projected_green.py --quick --output projected-green.json
python projected_green.py --stream-only --output projected-action.json
```

Guided-pole singularities are not silently regularised. Finite offsets can produce large responses; unresolved matching/quadrature raises typed coordinate-associated errors and returns no substitute rows. The Python cause text can identify the integration failure category without expanding every nested Rust cause; treat it as numerical unavailability, not proof of a physical pole. Modal Green residues, complex contour APIs and acceleration remain unimplemented/proposed, and must not be treated as released functionality.
