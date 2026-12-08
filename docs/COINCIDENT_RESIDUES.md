# Regular coincident interior modal residues

P02 candidate for alpha6/a6: this API is not in the alpha5 compatibility release. It adds a
regular Laurent coefficient at a strict finite-layer interior point. It does
not define the complete Green distribution at coincidence or an LDOS.

## Why the residue has a unique interior value

Let the retained tangential state have the source jump

\[
 t^+(\beta,z_s)-t^-(\beta,z_s)=B_J(\beta,z_s)p.
\]

The existing electric-current map is analytic in beta on the declared local
fixed-frequency sheet. Taking its residue at an isolated simple beta pole gives

\[
 \operatorname{Res}_{\beta_n}t^+
 =\operatorname{Res}_{\beta_n}t^-.
\]

Thus the modal tangential coefficient obeys homogeneous continuity at the source
plane, even when the off-pole response has distinct directed traces. Inside one
nonsingular homogeneous layer, full electric-field reconstruction is analytic,
so both observation-side limits agree, including longitudinal components.

The source-side statement follows from the local resolvent representation in
outgoing fundamental solutions. At a simple pole its numerator separates into
an observation solution and an analytic source row. Both are smooth in depth
inside a homogeneous layer. This argument does not require reciprocity or a
numerical alignment of independently computed SVD gauges. At a material
interface those hypotheses do not supply a single host; interface points remain
unsupported.

The longitudinal electric dyad includes the separate distribution

\[
 D\delta(z-z_s),\qquad
 D=-\frac{e_z e_z^T}{k_{0,\mathrm{SI}}^2\epsilon_{zz}}.
\]

At fixed frequency D is analytic in beta and has zero beta residue. This is why
D is absent from the isolated modal numerator. It remains necessary for the
complete Green operator and its weak projection; it has not been discarded.

## API and physical units

```python
point = green.LayerPoint(0, 0.0039)
r = operator.coincident_residue(beta_per_m, point=point, local_count=1)
assert r.source == r.observer == point
# readonly complex128 (3,3), electric rows and electric-current columns:
K = r.green_residue                         # dimensionless Res_betaSI G
H = r.current_response_residue_ohm_per_m     # i k0SI Z0 K, ohm/m
```

Rust uses `GuidedBetaGreen::coincident_residue(beta, order, point)` and returns
its existing `ElectricGreenResidue` with core simple-pole evidence. The regular
value is evaluated directly from the existing same-plane pole operator and
physical source/reconstruction maps. Runtime evaluation does not introduce an
epsilon, average off-pole traces, or extrapolate a shrinking sequence.

When a qualified P01 chart is available,
`factors.coincident_residue(point)` reconstructs the same regular coefficient
from its source and observation factors. Source contraction is complex-linear,
without conjugation. Reference changes and field nodes retain the P01 contract;
no new physical normalisation is introduced.

The legacy `residue(source, observer)` method still requires distinct points,
and `at(source, observer)` still refuses off-pole coincidence. These interfaces
are not silently broadened.

## Qualification and limits

Independent scalar Wronskians give all nine diagonal components for TE, TM and
an electric-node fixture. A separately assembled tensor Maxwell reference
integrates the right off-pole trace around two refined complex contours; the
core same-plane pole field takes its own homogeneous branch. Their residue
agreement is independent of the direct runtime construction.

Four source/observation approach directions are checked over seven shrinking
separations, against the existing 1e-6 scaled plus 1e-10 absolute residue budgets.
Zero entries use absolute criteria. Transfer4/Scatter4, longitudinal coupling,
cross-layer hosts, optical scaling and P01 products are covered. An isotropic
TM off-pole trace has the nonzero analytic jump
`G_xz^+ - G_xz^- = G_zx^+ - G_zx^- = -i beta/(epsilon k0^2)`;
this is tested separately from its zero Laurent residue. Contact coefficients
are beta-independent at fixed frequency and have zero contour residue.

The supported domain remains fixed real frequency, the existing local guided
beta sheet, isolated simple poles and strict finite-layer interiors. Unresolved
spectral order, geometric degeneracy, off-pole input, interface/exterior points,
failed transversality and numerical conditioning retain explicit failures.
No frequency residue, general leaky/QNM sheet, projected residue, complete modal
sum, spatial Green regularisation or non-pole acceleration is implied.
