# Mode and Green compatibility

The alpha5/a5 release pairs continuous Green/radiation operators with the explicit
finite-distance field APIs in mode0.4. Use an exact installation for reproducibility:

```sh
python -m pip install 'lamina-py==0.4.0' 'lamina-green==0.1.0a5'
python -m pip check
```

Rust uses `lamina-green = "=0.1.0-alpha.5"`, core`=0.2.6` and units`=0.1.1`.
The optional `modal` feature uses mode`=0.4.0`; it requires Rust1.94. Default
Green remains Rust1.87 and does not require modal discovery. The supported
prebuilt wheel remains Linux x86_64 manylinux2014/abi3, tested on Python3.10/3.13.

Older alpha3/alpha4 artifacts retain their original mode<0.4 dependencies.
Upgrade both packages together for this tuple; do not use `--no-deps` to force
incompatible installed metadata. The historical alpha3 integration reference
remains documented separately in EXTERNAL_INTEGRATION.md.

## Weakly leaky fields and continuous sources

```python
basis = lamina.modal_basis(
    stack, wavelength_m, "TE", chart_window,
    finite_distance_fields=True,
)
profile = basis.profile(0, z_m)
print(profile.field_qualification)
```

This keeps the substrate and retained complex propagation constant. It provides
finite-distance fields for supported positive-index lossless isotropic open
stacks, with separate matching evidence and `leakage_accuracy="not_established"`.
A very small imaginary propagation constant or lifetime is not thereby qualified.
Strict recovery remains the default.

Green's `ModeProfile` continues to adapt a `GuidedBasis` with signed-power
normalisation. It does not silently reinterpret a leaky `ModalBasis`. Use the
existing `VerticalProfile` callable for the latter, preserve directed interface
samples and retain its qualification/provenance. `PermittivityContrast` then
forms `J=-i omega epsilon0 Delta_epsilon E` independently of radiation. Restrict
its support to the intended finite contrast; do not truncate growing mode tails
and label that truncation a physical loss calculation.

Run `lamina-green-py/examples/finite_distance_current.py` for a complete generic
SOI field/profile/current/radiation workflow. It supplies complex Fourier
coefficients in A and obtains factorised spectral channel powers in W m².
The caller owns planar amplitudes and spectral integration weights. The example
has no planar grid, FFT convention conversion or simulation-specific adapter.
Its prescribed-source radiation is not a self-consistent device-loss estimate.

## Included scientific capabilities

The release retains the direct Green/contact and radiation APIs. It also publishes
the previously accepted P01 common physical residue factors, with the explicit
pivot/gauge contract in MODAL_FACTORS.md and independent point-residue references.
Coincident modal residues, projected modal residues, pole-subtracted remainders
and non-pole acceleration are not included. No P02 numerical source is present
in this compatibility release.
