# Physical modal Green integration — alpha4/a4

This document describes the additive physical simple-pole API. The company radiation integration baseline remains [alpha3/a3](EXTERNAL_INTEGRATION.md); that workflow does not depend on modal residues, projected residues or acceleration. Use the alpha3 guide unchanged until a specific external workflow is independently qualified on alpha4.

## Exact package tuple

Python `lamina-green==0.1.0a4`, `lamina-py==0.3.1` (imports `lamina_green`, `lamina`), NumPy>=1.24. The Linux x86_64 manylinux2014 abi3 wheel is tested on CPython3.10/3.13; installing it requires no Rust. No other platform is claimed here. Rust `lamina-green = "=0.1.0-alpha.4"`, registry core`=0.2.5`, units`=0.1.1`, quad-rs`=0.4.1`; optional mode`=0.3.1`. Default Rust minimum1.87, optional `modal` and building Python bindings1.94.

```sh
python3 -m venv lamina-modal
. lamina-modal/bin/activate
python -m pip install --index-url https://pypi.org/simple --only-binary=:all: \
    'lamina-green==0.1.0a4' 'lamina-py==0.3.1'
python -m pip check
```

The approved tag workflows qualify registry-only Rust archives and clean Python wheels before publishing. Exact source/checksums and publisher provenance belong to the release evidence; no source patches or unpublished dependencies are required.

## Executable physical pole example

This pole is supplied from the independent analytic symmetric-slab dispersion relation; the operator does not find modes. The geometry is a synthetic epsilon4 film in vacuum, with all lengths and beta in SI.

```python
import numpy as np
import lamina
import lamina_green as green

k0 = 2.4e6
beta = 3908154.005915595
stack = lamina.Stack(1., [lamina.Layer(4., 6e-7)], 1.)
op = green.GuidedBetaGreen(
    stack, 2*np.pi/k0, beta,
    local_assumption=green.LocalAnalyticAssumption.DECLARED_LOCALLY_ANALYTIC,
    backend="scatter4",
)
source = green.LayerPoint(layer=0, depth_m=3.9e-7)
observer = green.LayerPoint(layer=0, depth_m=1.7e-7)
r = op.residue(beta, source=source, observer=observer, local_count=1)
delta = 0.06 + 0.08j
response = op.at(beta+delta, source=source, observer=observer)
relative_error = np.linalg.norm(delta*response.regular_m-r.green_residue) / np.linalg.norm(r.green_residue)
assert relative_error < 1e-6
assert abs(r.green_residue[1, 1]-0.18565857774737) < 1e-8
print(relative_error)
```

The declaration is a caller assumption, not a numerical proof. `local_count=1` must come from reconciled simple spectral evidence; the operator additionally checks geometric nullity/transversality/conditioning and does not silently replace missing order by one. Layer depth is relative to its finite layer, increasing in the existing stack direction; it is not global z. Reuse the compiled context at nearby beta values on the same fixed-frequency local sheet. Reconstruct it after frequency/material/geometry changes.

## Public signatures and arrays

```python
green.LayerPoint(layer: int, depth_m: float)
green.GuidedBetaGreen(stack, wavelength_m, anchor_beta_per_m,
    *, local_assumption, backend="scatter4")
op.at(beta_per_m, *, source, observer)
op.residue(beta_per_m, *, source, observer, local_count)
```

`regular_m`, `contact_coefficient_m2`, `green_residue` and `current_response_residue_ohm_per_m` are readonly C-contiguous NumPy complex128 arrays of shape(3,3), Cartesian x/y/z field rows and source columns. `electric_from_moment` takes complex128(3,) in A m and returns the current-response residue applied to that moment, in V. `effective_index_green_residue_m` divides the betaSI Green residue by fixed k0SI. `core_evidence`/Python evidence retain the simple-pole diagnostic record; errors remain typed and do not manufacture zeros or artificial damping. This adapter has scalar spectral calls; use existing radiation/D08 caller-coordinate batches for those operations.

Rust entry points are `GuidedBetaGreen::compile(&Stack<M,f64>, omega, anchor_beta_per_m, backend, LocalAnalyticAssumption::DeclaredLocallyAnalytic)`, `LayerPoint::new(layer, Length)`, `.at(beta, source, observer)` and `.residue(beta, CoupledPoleOrder, source, observer)`. Optional `from_mode_point` retains an existing fixed-frequency ModePoint provenance without rediscovery and does not add a default mode dependency. Current root/core analytical stacks own physical material evaluation.

## Physical convention

Time exp(-i omega t), forward planar transform exp(-i k dot rho), inverse measure d²k/(2pi)². Beta is signed kx at ky0, z is layer-normal. Ehat=i omega mu0 integral G Jhat dz'; G has m, Res_betaSI G is dimensionless, Res_betaSI current response has ohm/m. A point-current moment has A m. Core betaCM=.01 betaSI, hence the SI residue multiplies the canonical-coordinate residue by100. This is a coordinate Jacobian, separate from depth conversion.

The full dyad has a longitudinal contact coefficient -ez ezT/(k0SI² epsilon_zz), in m². It is returned separately for the off-pole response and has no isolated beta pole in the supported fixed-frequency material context. Do not add it to the pole numerator or drop it from complete Green/weak-projection calculations. See [the derivation](MODAL_GREEN.md).

## Support and qualification

Initial scope: isolated simple guided beta poles, fixed positive real frequency, finite noncoincident source/observation interiors, ky0, structurally isotropic positive real exteriors evanescent at a real anchor; scalar or full-tensor interiors through Transfer4/Scatter4. The anchored exterior root and its jet use the same local expression and fail outside their chart. No adaptive sheet switching, added loss or pole smoothing.

Qualification includes all9 dyad components, independent scalar TE/TM Wronskians, separately assembled rotated-tensor Maxwell contours, two-radius/node-refined off-pole contours, shrinking near-pole limits, complex linearity/gauge covariance, SI scaling, signed reciprocal reversal, and the optical one-ULP regression requiring core0.2.5. Local71 default/72 optional/72 archive Rust tests and468 combined Python tests passed; supported1.87/stable/optional1.94 and Python3.10/3.13 remote qualification passed at reviewed d4205d8. Release tag qualification is separately attached to the actual published artifacts.

No general leaky/frequency-pole contract, coincident/interface/exterior pole sources, arbitrary complex propagation direction, physical parameter derivatives, projected modal residues, complete modal sum or self-consistent solver is provided. Analytic basis conditioning can fail earlier than stable driven scattering; explicit failures remain. Individual residues do not establish completeness. Do not interpret a fixed-frequency Python tensor snapshot as a dispersion derivative.

## External integration sequence

Continue using the alpha3 guide for mode-derived currents, factorised radiation T/W, D08 direct projection, caller-owned FFT/quadrature and fixed-kernel source gradients. Adopt the a4 modal API only for a separately validated generic pole task. It does not replace D08 or provide accelerated projected construction. C05-P01–P05 and non-pole acceleration are future work; company consumers must not depend on them. Device-level current reconstruction accuracy remains the external consumer's responsibility.
