# Projecting the spectral electric Green operator

This capability is released in **Rust0.1.0-alpha.3/Python0.1.0a3**. Existing alpha2 radiation and continuous-profile interfaces remain supported. General projection is independent of modal discovery; there is no new Rust dependency on lamina-mode.

## Mathematical object and units

With exp(-i omega t), the electric spectral dyad satisfies

\[
\widehat E(k,z)=i\omega\mu_0\int dz'\,\widetilde G(k;z,z')\widehat J(k,z').
\]

Dimensionless source shapes psi and independently specified dimensionless observation weights phi define

\[
G_{mn}=\int dz\,\phi_m^\dagger(z)\int dz'\,\widetilde G(k;z,z')\psi_n(z'),\qquad K=i\omega\mu_0G.
\]

G has m³ and K has ohm m². With qhat in A, u=K qhat has V m²: it is a **paired electric response**, not a point field or power. The observation pairing is explicitly componentwise sesquilinear L2. No Gram inverse, dual fitting, physical normalisation or completeness inference is performed. General G/K matrices need not be Hermitian or positive semidefinite.

Source coefficients retain the existing Fourier convention: forward transform exp(-ik.rho), inverse measure d²k/(2pi)². Physical current construction still uses J=-i omega epsilon0 Deltaepsilon E and psi=J/J_ref; qhat=J_ref times the dimensionless planar-envelope Fourier transform. Source and observation reference scales are independent.

## Python

```python
import numpy as np
import lamina
import lamina_green as green

stack = lamina.Stack(2.25, [], 2.25)
source = green.SourceBasis([
    green.SourceProfile([0., .3e-6], [[0., 1., 0.]]*2),
])
weight = green.SampledProfile(green.ProfileKind.DIMENSIONLESS_VECTOR,
    [([.4e-6, .6e-6], [[0., 1., 0.]]*2)])
observation = green.ObservationBasis((weight,))
operator = green.SpectralGreenStack(stack, 1.55e-6, backend="scatter4")
projected = operator.project_electric(
    source_basis=source, observation_basis=observation,
    pairing="sesquilinear_l2")
batch = projected.evaluate(np.array([[0., 0.], [1e6, .2e6]]))
u = batch.apply(np.array([1e-12+0j]))  # complex128 (K,M), V m²
# One-off action without assembling a full M-by-N matrix:
streamed = projected.apply([[0., 0.]], np.array([1e-12+0j]))
u_streamed = streamed.electric_v_m2
K = batch.current_response_ohm_m2     # optional lazy complex128 (K,M,N)
G = batch.green_matrix_m3             # optional lazy complex128 (K,M,N)
```

`SpectralGreenStack(stack, wavelength_m, *, backend="scatter4")` accepts the existing isotropic or full-tensor `lamina.Stack`. Open boundaries, positive real frequency and the backend's existing numerical/material support restrictions apply. No exterior radiation planes, TE/TM power metric or source enclosure is required by projection. Preparation reuses the existing stack sampler and native background; direct tensors are frozen value snapshots.

`project_electric(*, source_basis, observation_basis, pairing, settings=None)` requires distinct `SourceBasis` and `ObservationBasis`, and an explicit `"sesquilinear_l2"` pairing. Its returned `ProjectedGreenOperator.evaluate(k_parallel_per_m)` accepts real float64 `(K,2)` coordinates in rad/m, preserving caller order. No FFT layout or planar grid is assumed. Reuse the returned batch for repeated coefficient applications. `projected.apply(k_parallel_per_m, q_fourier_a)` instead integrates the coherent supplied current with O(KM) result storage and performs new field solves. Its `PairedGreenResponse` retains coefficient-specific estimates: outer V m², inner V m and weighted-inner V m²; matrix estimates below refer to unit source coefficients. The absolute controls on the streaming path use the same numerical one-ampere reference and therefore must be chosen for the actual supplied coefficient scale. A failed coherent-source solve has no unique original source-column index; its coordinate/observation cause is retained.

`ObservationBasis(profiles)` accepts dimensionless `SampledProfile` weights. For continuous electric or dimensionless profiles, use

```python
conversion = green.observation_basis_from_profiles(
    green.VerticalBasis(electric_profiles, role=green.BasisRole.OBSERVATION),
    reference_field_v_per_m=1., points_per_interval=33)
observation = conversion.basis
```

Electric profiles require a positive explicit reference field in V/m. The weight is E_profile/E_ref. Returned paired quantities use that dimensionless weight; multiply by E_ref to recover pairing against the physical electric profile. Dimensionless input profiles take no field scale. Magnetic/current observation kinds and mixed quantities are refused. Each physical observation retains its provenance/context and one matrix row. Continuous profiles need finite support or explicitly windowed representations before conversion. No implicit truncation of a modal exterior is supplied.

Direct profile collections require OBSERVATION role when represented by `VerticalBasis`; source conversion continues to require SOURCE. Sources and observations may be nonorthogonal and originate from different reference stacks. Reference contexts are snapshots; no independence from k/frequency/direction or basis derivative is implied.

## Quadrature and diagnostics

```python
settings = green.GreenProjectionSettings(
    source=green.QuadratureSettings(
        relative_tolerance=1e-9, absolute_tolerance_v_m=1e-17),
    observation=green.ObservationQuadratureSettings(
        relative_tolerance=1e-8, absolute_tolerance_ohm_m2=1e-22,
        max_evaluations=2000, minimum_interval_m=1e-12),
    max_source_evaluations_per_pair=1_000_000)
```

The source control is the existing per-unit-coefficient Ehat/Z0Hhat integration contract. The observation tolerance applies to K at unit source coefficient. Both controllers remain quad-rs Gauss–Kronrod with fallible callbacks. All material/profile breakpoints are split, including source support/breakpoints when integrating observations. Directed source and observation limits are retained; point sheets on material interfaces remain outside the existing source support envelope.

The existing profile response includes the local longitudinal contact field analytically. Projection integrates that field once. It does not evaluate a delta at a quadrature node or add another contact term. Errors at a spectral coordinate carry its index/wavevector; per-pair errors also carry source/observation indices. No numeric placeholder rows or arbitrary loss regularisation are returned.

For each `(K,M,N)` pair:

- `quadrature_evidence[...,0]`: outer estimate in ohm m².
- `quadrature_evidence[...,1]`: maximum sampled inner field error estimate in V m at unit source coefficient.
- `quadrature_evidence[...,2]`: observation support length times maximum sampled weighted inner estimate, in ohm m².
- `evaluation_counts`: immutable uint64 `(K,M,N,3)`, ordered outer evaluations, actual source quadrature evaluations, reused field samples.
- `attenuation_underflow_possible`: immutable bool `(K,M,N)`.

These estimates are not certified total error bounds. Refine source quadrature, observation quadrature and explicit profile tabulation independently. Successful matching margins are unavailable through the reused profile-response API, so `minimum_matching_margin` is explicitly None; unresolved solves still retain their causes. Physical reconstruction/model error is separate.

The implementation reuses exact-coordinate field samples within one source/compiled background, bounded to4096 samples and released between source columns. Callbacks must be deterministic for their declared snapshots. There is no field interpolation cache or hidden simulation grid. Full requested weak matrices have O(KMN) storage, not radiation's four-channel low-rank factorisation. Lazy NumPy matrix exports create explicit copies; checked cached apply performs no new Maxwell solves. Peak process memory also includes native matrices, evidence, profiles and bounded quadrature/cache state, beyond exported array bytes.

## Validation and limits

Independent homogeneous closed-form integrals check transverse components and the pure longitudinal contact at normal incidence. Dropping contact predicts zero in the latter case and is rejected. Rectangular changes of source/observation bases obey G'=A†GB, and coherent apply agrees with direct analytic profile integration. Rotated full-tensor reciprocal fixtures compare reversed k with exchanged source/observation support; no Hermitian Green identity is assumed. Existing eligible backends are preserved; transfer conditioning restrictions remain.

The executable [projected_green.py](../lamina-green-py/examples/projected_green.py) compares analytic dyad integrals, independent inner/outer refinement and matched-size construction/apply/storage costs. `--quick` runs a smaller CI workload. Its large collections contain redundant constant profiles deliberately; this is not physical basis completeness or a full reduced solver benchmark.

Only value-level real-spectral electric projection is supplied. Complex modal residues, H-observation extensions, reciprocal bilinear pairings, automatic dual bases, general physical/basis derivatives, spatial integration and self-consistent solvers remain separate work. A current profile reconstructed from an external device field remains an approximation even when its continuous operator is accurately evaluated.

Near guided poles the unregularised response can become large, and sufficiently ill-conditioned matching or unresolved quadrature is refused with coordinate/pair-associated numerical errors. A nominal modal coordinate is itself finite precision. No artificial loss, clipping or zero substitution is applied, and an unresolved numerical solve is not a physical pole classification. Avoid treating finite near-pole values as a certified resolvent limit.
