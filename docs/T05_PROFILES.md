# Continuous fields, contrast and radiation

This page describes the **unpublished T05 candidate**, Rust `0.1.0-alpha.2` / Python `0.1.0a2`. For the released alpha1 interface, see [the external integration guide](EXTERNAL_INTEGRATION.md). Installable alpha1 does not contain these profile helpers.

## From a slab field to a current

With time dependence exp(-i omega t), an electric permittivity contrast produces

\[
\mathbf J(z)=-i\omega\epsilon_0\Delta\boldsymbol\epsilon_r(z)\mathbf E(z).
\]

The contrast is relative permittivity, E is in V/m, and J is in A/m². Tensor multiplication uses the complex field without conjugation. Magnetic contrast is not included in this helper.

```python
import numpy as np
import lamina
import lamina_green as green

wavelength = 1.55e-6
stack = lamina.Stack(1., [(4., 400e-9)], 2.25)
modes = lamina.enumerate_guided_modes(
    stack, lamina.GuidedRequest(wavelength, family="TM"), strict=True)
field = green.ModeProfile(modes, modes.modes[0].index)
contrast = green.PermittivityContrast([
    (0., 160e-9, .12),
    (160e-9, 400e-9, np.diag([.08, -.02, .04])),
])
current = contrast.polarisation_current(field, wavelength_m=wavelength)
conversion = green.source_basis_from_currents(
    [current], reference_current_a_per_m2=1., points_per_interval=33)
operator = green.RadiationStack(
    stack, wavelength, reference_planes_m=(-200e-9, 600e-9),
    backend="scatter4")
k0 = 2*np.pi/wavelength
batch = operator.evaluate(k0*np.array([[.25, .1], [.7, -.2]]), conversion.basis)
q_hat = np.array([1e-12+0j])  # A: supplied planar Fourier coefficient
response = batch.apply(q_hat)
print(response.channel_power_w_m2)
```

The executable [continuous_sources.py](../lamina-green-py/examples/continuous_sources.py) extends this to two modal references, full tensor contrast, coherent phase scans and independent derivative checks. Run it with `--output results.json`.

## Profiles and roles

`VerticalProfile(kind, evaluator, *, support_m=None, breakpoints_m=(), provenance=None, reference_context=None)` represents a continuous vector. The evaluator accepts `(z_m, side)` and returns complex values of shape `(M,3)`. Coordinates have shape `(M,)` and are real metres. `side` is `"+z"` or `"-z"`; directed limits are important at interfaces. Profiles with finite support are zero outside it. Callbacks must remain deterministic for the stated context.

`ProfileKind` distinguishes electric field, magnetic field, electric current and dimensionless vector shapes. `VerticalBasis(profiles, *, role=BasisRole.REPRESENTATION)` independently identifies source, observation or representation use. A role does not prescribe an inner product, conjugation or left-eigenvector convention.

`ModeProfile(basis, mode_index, *, kind=ProfileKind.ELECTRIC_FIELD, origin_m=0.)` reuses continuous `GuidedBasis.field_arrays` evaluation. Magnetic fields can be requested with `ProfileKind.MAGNETIC_FIELD`. Modal reference hash, identity, registration and spectral context are retained; `signed_power_w_per_m()` uses the existing modal power integral. The adapter currently accepts guided bases; it does not establish QNM or resolvent normalisation.

`SampledProfile(kind, pieces, *, provenance=None, reference_context=None)` explicitly defines a piecewise-linear continuous reconstruction. Each piece is `(z_m, complex_values)` with shapes `(L,)` and `(L,3)`. Pieces may have directed jumps and zero gaps. `VerticalBasis.reconstruct(coefficients, z_m, *, side="+z")` permits nonorthogonal profiles from different stacks. It performs no automatic coefficient fitting.

A profile is a snapshot at its recorded frequency, propagation vector and direction. It is not a claim of independence from those quantities. Rebuild parameter-dependent profiles when their context changes; fixed-basis derivatives do not include this dependence.

## Material contrast and source conversion

`PermittivityContrast(intervals)` accepts ordered nonoverlapping `(z_lo_m, z_hi_m, relative_epsilon)` intervals. Values are scalars or complex `(3,3)` tensors; uncovered regions have zero contrast. Contrast operations import no radiation types and impose no planar mask or fabrication schema.

`source_basis_from_currents(currents, *, reference_current_a_per_m2, points_per_interval=33)` accepts current profiles or a current `VerticalBasis` with SOURCE role. It returns `SourceConversion`, containing `.basis`, `.reference_current_a_per_m2` and `.tabulation_evidence`. Finite source support is required. Splitting at all declared interfaces preserves jumps; one physical profile remains one source column.

The native source shape is J/J_ref and dimensionless. For a dimensionless planar envelope a(rho), supply q_hat=J_ref times its planar Fourier transform, in A. Changing J_ref and q_hat consistently preserves fields and power. Never supply a current-density coefficient directly as q_hat without the planar Fourier normalisation.

Tabulation is an explicit approximation. The midpoint interpolation indicator is not a rigorous error bound. Refine points per interval and check the resulting radiation; native vertical quadrature evidence describes a different error source. The example's 17-to-33-point radiation change is about 4.1e-4, whereas coherent algebra on the same represented sources agrees near roundoff.

## Factorised power and source derivatives

For K transverse coordinates and N source profiles, `T_ohm_m` has complex128 shape `(K,4,N)` and `W_per_ohm` has float64 shape `(K,4)`. Channel ordering and upper/lower conventions are unchanged from alpha1. Complex q_hat has shape `(N,)` or `(K,N)`. Outputs are spectral powers in W m²; the caller integrates with d²k/(2 pi)² to obtain W.

The factorisation gives R=T†WT without storing an N-by-N matrix. At fixed T and W,

\[
P=q^\dagger Rq,\qquad g=\frac{\partial P}{\partial q^*}=T^\dagger W(Tq),\qquad dP=2\operatorname{Re}(dq^\dagger g).
\]

`batch.power_gradient_q_conjugate(q_hat, channel_weights=None)` returns complex128 `(K,N)` using O(KN) factor storage. Real channel weights have shape `(K,4)`; negative weights represent objectives, not nonnegative physical power. Broadcasting one q vector does not sum the returned gradients over K. The caller applies spectral integration weights and sums. This method does not differentiate stack parameters, the source basis, FFTs or external field reconstruction.

## Diagnostics and validation

`VerticalBasis.l2_diagnostics(*, support_m, points_per_interval=17, rank_tolerance=1e-12)` reports a windowed componentwise L2 Gram matrix, normalised rank/conditioning and coarse/fine sampling indicator. This is neither power nor energy nor resolvent normalisation. Rank deficiency is explicit; no inverse, basis compression or PSD clipping is hidden.

`l2_reconstruction_residual(target, coefficients, *, support_m, points_per_interval=17)` evaluates supplied coefficients. Relative residual is unavailable when the reference norm is zero. Neither diagnostic proves physical or spectral completeness.

The candidate retains 58 Rust tests and passes 446 combined mode/Green Python tests locally. Targeted tests cover all four planar backends on supported backgrounds, directed interfaces, gaps, tensor currents, scale covariance, multi-reference profiles and independent complex directional derivatives. Transfer backends retain their existing thick/evanescent conditioning limitations; the API does not make transfer products stable outside their support envelope.

[travelling_window.py](../lamina-green-py/examples/travelling_window.py) compares an analytic Gaussian planar Fourier transform with independent quadrature and refines upper/lower light-cone integration. A travelling carrier outside both light cones has finite-window radiation that vanishes as the Gaussian window widens. This is a prescribed-source benchmark, not proof of a self-consistent waveguide loss model. Its isotropic rotational shortcut is independently checked and is not an anisotropic backend implementation.

At four spectral coordinates and 128 basis profiles, local factor storage is 32,896 bytes versus 1,048,576 bytes for dense kernels. Projection took about 0.94 s and the cached source gradient about 54 microseconds on the measurement machine. These are local measurements, not portable performance guarantees; basis construction and tabulation costs are reported separately in the executable examples.

## Integration boundary

Lamina evaluates continuous vertical profiles and electromagnetic operators. Consumers supply planar amplitudes, Fourier transforms, spectral coordinates and integration weights. Device-level accuracy also depends on reconstructed fields, background choice, source windows, ports and avoiding double counting. There is no radiation feedback onto an externally computed planar solution.

Modal Green residues, general projected Green operators, comprehensive physical parameter derivatives and self-consistent solvers are outside this tranche. Distinct quantities, observation/source roles, complex provenance and nonorthogonal cross-reference profiles leave those developments open without prescribing their normalisation or pairing.
