# Continuous radiation operators

This package estimates upper and lower exterior radiation from supplied continuous
electric-current profiles in a stratified background. It accepts the existing
`lamina.Stack`, including tensor interiors on coupled backends. It does not solve
the external device or feed radiation back into its fields.

## Installation

```sh
python -m pip install 'lamina-py==0.5.0' 'lamina-green==0.1.0a10'
```

Use `--pre` if asking pip to discover the latest prerelease instead of specifying
an exact alpha version. This release requires the compatible lamina-py 0.5 series, including its
protected native floating-point boundary. This alpha targets Linux x86_64; supported Python
versions are those exercised by the release wheel matrix, recorded in the
release-associated validation evidence. Other platforms are not claimed.

## First calculation

```python
import numpy as np
import lamina
import lamina_green as green

stack = lamina.Stack(1.0, [(4.0, 220e-9)], 2.25)
radiation = green.RadiationStack(
    stack, 1.55e-6, backend="scatter4",
    reference_planes_m=(-300e-9, 500e-9),
)
basis = green.SourceBasis([
    green.SourceProfile(
        [30e-9, 100e-9, 190e-9],
        [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
    ),
])
k0 = 2*np.pi / 1.55e-6
batch = radiation.evaluate(k0*np.array([[0.1, 0.2], [0.3, 0.4]]), basis)
result = batch.apply(np.array([[1e-12], [2e-12]], dtype=complex))
print(result.upper_power_w_m2)
```

Coordinates are arbitrary caller-supplied `(kx,ky)` in inverse metres. They need
not lie on an FFT grid. Profiles are vector-valued, piecewise linear in metres,
dimensionless and zero outside their declared support. No orthogonality or linear
independence is required. Changing a material or wavelength requires constructing
a new fixed-wavelength `RadiationStack`.

## Arrays and conventions

The time convention is `exp(-i omega t)`. The planar forward transform uses
`exp(-i k.rho)` and the inverse measure is `d²k/(2π)²`. With
`J(rho,z)=sum q_n(rho) psi_n(z)`, `q_n` has A/m² units and its Fourier transform
has A units. All phasors are peak amplitudes; flux weights include the factor 1/2.

| Array | Shape | Units |
|---|---|---|
| `T_ohm_m` | `(K,4,N)` | ohm m |
| `W_per_ohm` | `(K,4)` | 1/ohm |
| coefficients passed to `apply` | `(K,N)` or broadcast `(N,)` | A |
| `amplitudes_v_m` | `(K,4)` | V m |
| `channel_power_w_m2` | `(K,4)` | W m² |
| optional `dense_kernel_ohm_m2()` | `(K,N,N)` | ohm m² |

Channel order is **lower TE, lower TM, upper TE, upper TM**. Amplitudes refer to
the specified exterior reference planes, with full electric and impedance-scaled
magnetic polarisation vectors available in batch metadata. Power is outward
propagating exterior power. Evanescent responses retain complex amplitudes with
zero propagating-power weight. They are not discarded field responses.

`apply` computes `b=Tq` and `P_c=W_c |b_c|²`. The caller supplies spectral
integration weights, including the inverse Fourier measure. For example:

```python
power_w = np.dot(weights_per_m2, result.total_exterior_power_w_m2)
```

Do not integrate an unweighted sum or confuse spectral power with watts.
`examples/separable_gaussian.py` supplies a standalone source with an analytic
planar Fourier transform, independent Fresnel calculation and convergence checks.

## Support and failure semantics

All four backends accept eligible isotropic structures. `scatter4` and `transfer4`
also accept full-tensor interiors; isotropic backends refuse tensor structures.
Exterior channels currently require structurally isotropic, positive, lossless
permittivity and permeability. Open exterior terminations are required. Prefer
scattering formulations for thick or strongly evanescent structures; transfer
formulations retain their numerical range limitations.

Exact light-cone thresholds, unresolved poles, unsupported materials and failed
quadrature are explicit failures. `BatchEvaluationError` exposes `index`,
`wavevector_per_m` and `cause`; a failed batch returns no placeholder rows. There
is no added loss, pole regularisation, NaN fill or clipping to conceal failure.
Callers can split batches to isolate failed coordinates.

`propagating`, `kz_per_m`, `quadrature_error_v_m`, `quadrature_evaluations` and
`attenuation_underflow_possible` expose numerical evidence. Quadrature estimates
are not device-error bounds. This alpha provides no physical parameter
derivatives: fixed material snapshots must not be interpreted as zero derivatives.

## Ownership and cost

Stack and source objects own their data. Returned arrays are immutable and remain
valid after source objects are released. Exports use one bulk copy into owned
bytes per array, with NumPy views and no per-element Python conversion. Native
data are retained for checked application, so this is not a zero-copy API.
Native projection releases the GIL. Batches preserve caller order.

Factor storage is O(KN), application O(KN), and optional dense storage O(KN²).
Coordinate compilation is reused across basis columns; continuous integration
still costs per profile. Use bounded batches to control retained memory.
`examples/basis_scaling.py` records preparation, projection, application, dense
construction, array bytes and process peak RSS on one host.

## Physical limits of the estimator

This calculates the background response to the supplied currents. It does not
establish that currents reconstructed from a planar solver approximate the full
device accurately. Incident/scattered-field separation, reference-background
choice, waveguide ports, source windowing, artificial truncation radiation and
double-counted losses remain consumer modelling responsibilities. Exterior power
does not include absorption, guided-mode excitation or total source work.

No straight-waveguide device-loss validation or self-consistent reduced Maxwell
solution is claimed by the synthetic benchmark. No proprietary software or data
are required.
