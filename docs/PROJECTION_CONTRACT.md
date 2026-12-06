# Factorised radiation — Rust alpha contract

## Source convention and units

SourceProfile owns a dimensionless vector shape psi_n(z). Its support and optional
breakpoints are physical Length values; its callback is deterministic Send+Sync.
With planar Fourier coefficients qhat_n in A, Jhat(z)=sum_n qhat_n psi_n(z) has A
units. This corresponds to physical planar coefficients q_n(rho) in A/m².
Profiles need not be modes, orthogonal, independent or normalised. No completeness
claim or compression is inferred from their count.

T maps qhat to the four physical C03 amplitudes. It has ohm m units; W has inverse
ohm units; optional dense R=T†WT has ohm m² units. Result amplitudes have V m units
and exterior spectral powers W m², integrated by the caller with d²k/(2pi)².
Profile coefficients are not integrated point moments (A m): the vertical shape
is dimensionless and is integrated explicitly by the continuous solver.

## API and storage

```rust
let shape = SourceProfile::piecewise_linear(knots, cartesian_values)?;
let sources = SourceBasis::new(vec![shape])?;
let prepared = DrivenProblem::new(stack, omega, [0.0, 0.0])?.prepare()?;

let projected = prepared.project_at(
    PlanarBackend::Scatter4, [kx, ky], [lower_plane, upper_plane],
    &sources, quadrature_settings,
)?;
let result = projected.apply(&q_fourier_a)?;
let t = projected.amplitude_map_ohm_m(); // row-major [4, N]
let w = projected.flux_weights_per_ohm();
let r = projected.dense_kernel_ohm_m2()?; // optional row-major [N, N]

let batch = prepared.project_batch(
    backend, &caller_coordinates, planes, &sources, settings,
)?;
```

Normal application forms b=Tq before power; it does not form a dense source kernel.
The channel order remains lower TE, lower TM, upper TE, upper TM, with C03 physical
primary gauges and common source-enclosing reference planes. C04's single internal
flux function is reused; no second power convention is implemented.

Owned callable profiles permit analytic shapes and declared discontinuities.
piecewise_linear provides explicit continuous interpolation at arbitrary ordered
vertical knots, with zero extension and directed endpoint limits. It is a source
representation, not an electromagnetic simulation grid. Breakpoints are split by
C01 quadrature. Empty/invalid collections, nonfinite values and invalid supports
are refused. Profile sample failures retain their basis index and original cause.
Quadrature settings/budgets apply per basis-column projection; per-column evidence
is retained. No rigorous combined-source error bound is promised.

## Prepared snapshots and batches

prepare() samples the existing scalar/tensor stack once at its fixed frequency,
keeping private lab-frame tensors and structural isotropy metadata. For each new
coordinate, core still owns directional selection and the electromagnetic solve.
The existing single-coordinate compile consumes the prepared values without an
extra material-vector clone. A reusable snapshot clones its private numeric region
values when compiling another coordinate; it does not rotate cached tensors twice.

The snapshot is value-only. A new physical frequency/material state needs a new
snapshot. No parameter, frequency or basis derivative is silently supplied as zero.
Scalar/tensor backend eligibility is unchanged; coupled interiors do not become
eligible for scalar backends through sampled-value thresholding.

Batch results preserve caller order and arbitrary real kx/ky coordinates, with no
FFT or periodic-grid assumptions. A failed coordinate returns a typed index,
coordinate and underlying profile/source error. No partial numeric batch with
placeholder zeros/NaNs is returned. A caller can evaluate one coordinate at a time
for streaming/bounded memory. Prepared data and source callbacks are shareable;
the initial implementation does not hide an internal parallel scheduler.

## Complexity and remaining gates

For N profiles, numerical T storage is 4N complex128 values (64N bytes) and W is
four float64 values, plus O(N) quadrature evidence and fixed channel metadata.
Application costs O(4N). Dense R allocation is explicit O(N²), 16N² numerical bytes;
allocation/capacity failures are explicit where checked. A retained K-coordinate
batch costs O(KN); streaming project_at avoids retaining all coordinates at once.
These are structural costs, not a measured RSS bound or runtime speedup claim.

At one spectral coordinate, rank(R) is at most the number of propagating exterior
channels (at most four here). A null source combination there is not automatically
a globally non-radiating source, a guided mode or a proof of field-space completeness.

Source-coordinate transformations obey T_new=T A and R_new=A† R A. Independent
direct current-profile evaluation tests these identities, including dependent
profiles and known null combinations. Projected source adequacy and conditioning
remain physical modelling questions, separate from arithmetic covariance.

Rust implementation is the first alpha stage. Python sampling interoperability,
efficient NumPy arrays/clean wheel, the Gaussian planar-source end-to-end example,
spectral/vertical convergence and measured runtime/RSS versus N remain tracked
M2-alpha tasks. No alpha release, full M2 completion, complete reduced solver,
derivative support or general compression is claimed by these Rust objects.
