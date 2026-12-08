# Common physical residue factors

**Introduced in Rust0.1.0-alpha.5/Python0.1.0a5 after P01 acceptance.** The physical point residue and direct projected Green operators remain independent references.

An isolated simple pole has one outgoing physical field pattern. Its electric Green residue therefore separates into an observation column and a source coupling row:

$$R(z,s)=u(z)v(s)^T.$$

The source contraction is complex-linear, without conjugation. Neither vector is a power-normalised mode, a dual basis, or a current-profile expansion. They represent a Laurent coefficient of the physical operator at one fixed pole.

## A common physical chart

Choose strict finite-layer reference points $s_0,o_0$ and Cartesian components $i,j$ such that $p=R(o_0,s_0)_{ij}$ is resolved. Define

$$u(z)=\frac{R(z,s_0)_{:j}}{p},\qquad v(s)^T=R(o_0,s)_{i:}.$$

For a rank-one kernel the cross identity gives $R(z,s)=u(z)v(s)^T$, and $u_i(o_0)=1$. This is an exact physical component convention. It does not align independently computed SVD phases. Every point residue used in these ratios is itself invariant under the local left/right matching gauges. Changing a reference changes the two factors by reciprocal global scalars, leaving the operator unchanged.

Core0.2.6's existing matching and physical source/reconstruction maps are reused. Full electric current coupling, including longitudinal current, remains in $v$; full electric-field reconstruction remains in $u$. There is no second Maxwell generator or new material representation.

### Conditioning

The caller chooses the reference explicitly; the implementation does not switch it adaptively. Two relative margins must be at least $10^{-4}$:

1. $|p|/\|R(o_0,s_0)\|_F$, measuring the selected matrix component.
2. $|p|/B$, where
   $$B=\frac{100\,\|F_{\rm full}\|\,\|\ell\|\,\|B_J\|_F}
                 {k_{0,\rm SI} Z_0 |d|}.$$

Here $F_{\rm full}=(E,Z_0H)$ is the full homogeneous pole field in the local core gauge, $\ell$ is the local tangential left source row, $B_J$ is the electric-current jump map, and $d$ the matching derivative denominator. This bound is invariant under nonzero complex left/right rescaling. It detects total electric-field or electric-source-coupling nodes that the matrix-relative margin alone can miss. It is a numerical availability diagnostic, not a power/energy/L2 norm or a rigorous error bound. The reference matrix must also pass a $10^{-8}$ relative rank-one reconstruction check.

An unresolved reference fails explicitly. Choose another reference point/component; no small denominator is clipped or regularised. A field node is still a legitimate **evaluation** point after a resolved reference is established: zero components are not renormalised or discarded.

## Python

```python
import numpy as np
import lamina
import lamina_green as green

beta = 390.8154005915595
stack = lamina.Stack(1., [lamina.Layer(4., .006)], 1.)
op = green.GuidedBetaGreen(
    stack, 2*np.pi/240., beta,
    local_assumption=green.LocalAnalyticAssumption.DECLARED_LOCALLY_ANALYTIC,
)
factors = op.residue_factors(
    beta,
    reference_source=green.LayerPoint(0, .0039),
    reference_observer=green.LayerPoint(0, .0017),
    reference_component=(1, 1),  # electric y, current y
    local_count=1,
)
source = green.LayerPoint(0, .0025)
observer = green.LayerPoint(0, .0045)
u = factors.observation(observer)
v = factors.source(source)
R = np.outer(u.values, v.values)  # no conjugation
reference = op.residue(beta, source=source, observer=observer, local_count=1)
np.testing.assert_allclose(R, reference.green_residue, rtol=1e-8, atol=1e-10)
checked = factors.residue(source=source, observer=observer)
```

Factor values are readonly C-contiguous `complex128`, shape `(3,)`. Reconstructed matrices have shape `(3,3)`, electric rows/current columns. Records distinguish `ResidueFactorRole.OBSERVATION` and `.SOURCE` and retain the actual simple-pole conditioning evidence for each sample. The reference, signed beta, fixed $k_0$, count and chart diagnostics remain available on the factor object. Rust owns the immutable compiled context; exported arrays remain valid after it is released. Sampling releases the GIL.

## Rust

```rust
let factors = context.residue_factors(
    beta_per_m, CoupledPoleOrder::Count(1),
    ResidueFactorReference {
        source: reference_source,
        observer: reference_observer,
        component: [1, 1],
    },
)?;
let u = factors.observation(observer)?;
let v = factors.source(source)?;
let physical = factors.residue(source, observer)?;
```

`PhysicalResidueFactors` owns its context. `reference_residue()` preserves the original physical point record and optional accepted-mode provenance; `pole_order()`, `relative_pivot()`, `state_pivot_margin()` and `rank_one_defect()` identify the actual chart. `ResidueFactorError` preserves typed upstream failures and reports unresolved reference/rank/nonfinite failures separately. Default Rust remains mode-free and requires1.87; optional mode provenance requires1.94. No dependency or minimum-version change is introduced.

## Units, analytic scope and contact

The convention remains $e^{-i\omega t}$ and signed $\beta=k_x$ at $k_y=0$, fixed positive real frequency. The established local outgoing sheet, constitutive assumptions and caller-reconciled simple spectral order remain required. Isotropic and full-tensor finite layers use Transfer4/Scatter4; the exterior anchor restrictions are unchanged. No global-sheet certificate or modal discovery is implied.

$R=\operatorname{Res}_{\beta_{\rm SI}}G$ and both factors are dimensionless. The core-to-SI residue Jacobian is100, already applied in each physical point value. The current-response residue is $i k_{0,\rm SI} Z_0 R$ in ohm/m. This API does not introduce a new unit convention or physical field normalisation.

The homogeneous pole factors are defined at their own reference planes through existing core homogeneous field/source coupling. This is not a directed off-pole Green trace. The legacy distinct-pair reconstruction still refuses coincidence. Candidate P02 provides an explicit `coincident_residue(point)` for the independently qualified regular interior coefficient; see [COINCIDENT_RESIDUES.md](COINCIDENT_RESIDUES.md). Interface and exterior points remain unsupported. The beta-analytic longitudinal contact term has no isolated residue but remains essential to the full Green distribution and D08. Nothing here removes, averages or double-counts it.

## Cost and validation

Each observation/source sample currently performs an existing core pole operation; this is a correct reference factorisation, not a new propagation cache. Sampling $M$ observations and $N$ sources separately takes $M+N$ such calls plus one reference, compared with $MN$ calls for direct pairwise point residues. Cache the returned vectors when reusing the same depths. Dense materialisation still costs/stores $MN$ point matrices if requested. Diagnostic records have additional constant storage per sample.

Run `cargo run --profile test --example common_residue_factors` for the matched point benchmark and `python lamina-green-py/examples/common_residue_factors.py` for a standalone consumer. Record reference preparation, factor sampling, cached reconstruction and metadata/storage separately. These synthetic point workloads do not establish production projected-integration acceleration.

Tests compare all9 components with the published point formula for scalar TE/TM, distinct-material bilayers and rotated/split anisotropic layers. They cover complex gauge/reference changes, signed reciprocal reversal, longitudinal components, optical SI scaling, total field/source nodes, explicit order/geometry/chart failures and retained modal provenance. Candidate P02 qualifies regular coincident interior limits separately. Continuous profile coupling integrals, projected residues and non-pole acceleration remain separate future capabilities.
