# lamina-green

Continuous electric-source response, spectral Green tensors and exterior radiation
operators for stratified electromagnetic media. Rust provides the continuous
operators; Python provides reusable source/stack objects and factorised arrays.

The package accepts the same scalar and full-tensor structures as Lamina core.
Eligible isotropic structures support Transfer2, Scatter2, Transfer4 and Scatter4;
full-tensor interiors use the coupled backends. Exterior TE/TM power initially
requires positive lossless isotropic media. Unsupported cases fail explicitly.

## Python

```sh
python -m pip install 'lamina-py==0.5.0' 'lamina-green==0.1.0a10'
```

See [the Python guide](lamina-green-py/README.md) for the complete API, units,
array shapes and a first calculation. [The Gaussian example](lamina-green-py/examples/separable_gaussian.py)
provides an executable synthetic radiation workflow and independent analytic
reference. The package does not require a planar simulation grid or FFT layout.

## Rust

The Rust library requires Rust 1.87 or later (the numerical runner dependency
uses integer APIs stabilised in 1.87). Building Python bindings requires Rust
1.94 or later; installing a prebuilt wheel requires no Rust toolchain.

```toml
[dependencies]
lamina-green = "=0.1.0-alpha.10"
lamina-core = "=0.2.7"
```

`DrivenProblem::new(stack, omega, [kx,ky])?.compile(backend)?` constructs a
continuous background over an existing core stack. Use `electric_point` for fields,
`spectral_green` for the electric dyad, and `outgoing_channels` for complex exterior
amplitudes and flux-weighted power. Fixed-frequency `prepare()` snapshots reuse
material sampling across caller-supplied coordinates. `SourceBasis` projects owned
continuous vector shapes into T/W factors; dense R is optional.

Run `cargo run --example current_profile` or `cargo run --example exterior_power`
for actual public Rust APIs. See the mathematical contracts under [docs](docs).

## Factorised radiation

For dimensionless vertical shapes psi_n(z), supply Fourier coefficients qhat in A.
The channel map T has ohm m units, W has inverse-ohm units, and b=T qhat has V m
units. Channel power is W |b|² in W m²; the caller integrates d²k/(2pi)² to obtain
watts. Channel order is lower TE, lower TM, upper TE, upper TM. Amplitudes are
coherent and refer to caller-specified exterior planes.

Time dependence is exp(-i omega t); the planar forward transform uses exp(-i k.rho).
Flux weights use peak phasors and include the time-average factor 1/2. Evanescent
responses are retained separately from propagating power. There is no arbitrary
loss, threshold smoothing or silently substituted derivative.

## Validation and limits

Tests include analytic homogeneous fields, source jumps, interface continuity,
independent rotated-tensor references, reciprocity, thick/evanescent scattering,
Green/contact limits, direct Poynting flux, dipole power, profile superposition,
complex source-basis transformations and indexed batch failures. The Gaussian
example separates vertical interpolation convergence from operator quadrature
and spectral integration convergence. Runtime/storage measurements are provided
by `lamina-green-py/examples/basis_scaling.py`.

This alpha estimates radiation from supplied currents. It does not determine
whether an externally reconstructed source represents a device accurately, and
radiation does not react back on an external planar solution. Absorption, guided
excitation and source work are distinct from exterior radiation. Physical
parameter derivatives, spatial Sommerfeld integration and full reduced Maxwell
solvers are not provided. Exact thresholds and unresolved poles fail explicitly.

## Licence

MIT OR Apache-2.0. Independently reproducible public, analytic and synthetic
validation only; no proprietary solver, geometry or data are required.

Continuous mode-derived profiles, tensor contrast and equivalent currents are described in [the profile guide](docs/T05_PROFILES.md). [The external integration handoff](docs/EXTERNAL_INTEGRATION.md) records released versions and conventions.

[Electric Green projection](docs/PROJECTED_GREEN.md) is released in alpha3, including distinct source/observation profiles, cached matrix application and coefficient-specific actions.

[Physical modal Green residues](docs/MODAL_GREEN.md), introduced in alpha4, use a separate fixed-frequency local analytic adapter with explicit simple-pole evidence. The optional `modal` feature requires Rust1.94; direct/radiation default features remain Rust1.87.

The [standalone radiation example](docs/EXTERNAL_INTEGRATION.md) documents continuous profiles, Fourier conventions and exterior power calculations.

The [alpha4 modal integration guide](docs/MODAL_INTEGRATION.md) gives exact signatures, a standalone physical pole example, units and supported limitations.

See [mode compatibility](docs/MODE_COMPATIBILITY.md) for weakly leaky finite-distance
profiles, exact package versions and the distinction from leakage qualification.

[Direct modal residue projection](docs/PROJECTED_RESIDUES.md), introduced in alpha7/a7, pairs distinct fixed source and observation profiles with explicit SI units. The [factorised projection guide](docs/FACTORISED_PROJECTED_RESIDUES.md) describes the alpha8/a8 candidate; it is not available in alpha7.
