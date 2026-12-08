# P02 qualification checkpoint — 8 December 2026

Status: implemented candidate, awaiting maintainer scientific/API acceptance. Baseline is published alpha5 source46ea1281d431b2a0c6321b52aca9f06ed7056eee; candidate version alpha6/a6 is reserved and unpublished. No upstream source changes or new dependencies.

## Contract

`GuidedBetaGreen::coincident_residue(beta, order, point)` and Python `operator.coincident_residue(beta, point=point, local_count=1)` return the existing physical electric residue result. Common factors expose `factors.coincident_residue(point)`. Full Green `at` and legacy distinct-point `residue` still refuse coincidence. Physical source/reconstruction maps, SI residue Jacobian, fixed-frequency local sheet and simple-pole checks are reused unchanged.

The analytic tangential source jump has zero beta residue, so its modal coefficient obeys homogeneous continuity. The analytic longitudinal contact distribution also has zero beta residue, but remains required in the complete direct Green operator. No directed off-pole trace averaging or numerical epsilon enters evaluation. See docs/COINCIDENT_RESIDUES.md for the derivation and units.

## Evidence

- Default Rust all targets:81 passed; optional modal all targets:82 passed.
- Optimised candidate Python wheel:83 passed (12.44s); independent public example passes.
- Cargo format and diff whitespace checks pass. Registry-resolved package builds locally; supported minimum compiler and clean-wheel remote jobs are separate required PR gates.
- Four targeted Rust tests: all nine scalar TE/TM and tensor entries, electric node, four directed source/observer limits, two backends, two finite material hosts, common factors and explicit refusals.
- 19 directed fixture runs use seven separations from1e-4 to1e-10m. Both final levels meet the authoritative1e-6 scaled plus1e-10 absolute budget; worst budget fraction0.544891, maximum final-two absolute matrix error3.68537e-8. Near-zero entries use absolute criteria. These are resolved test windows, not rigorous universal error bounds.
- Independent scalar Wronskian fixtures include analytic derivative checks and an electric node. Independent tensor Maxwell off-pole contours use two refinements. Python additionally checks nonzero off-pole TM trace jumps, analytic contact zero residue, optical scaling, signed reciprocal spectral reversal with a wrong-Hermitian negative control, coherent current application and actual geometric-degeneracy refusal.
- Existing radiation, direct projected Green and published alpha5 profile APIs pass the full candidate suite.

## Performance and limitations

No acceleration claim. The direct method reuses the existing single core pole response and one host lookup; factors reuse two existing factor samples. The19-fixture directed qualification took0.66s locally including hundreds of calls; this is a test workload, not a production benchmark. No new production allocation structure or large Jacobian.

Only strict finite-layer interiors, supported fixed real frequency/local guided-beta sheets and isolated simple poles are qualified. Interface/exterior points, unresolved order/nullity/transversality, general leaky/QNM sheets and full coincident Green/LDOS remain unsupported. Profile projection, pole subtraction and non-pole acceleration are not implemented here.

## Next gate

Review implementation, derivation, independent evidence and API addition. Do not merge or publish without maintainer acceptance. Only after P02 acceptance may dependent P03 overlapping-support direct quadrature proceed. Preserve the direct point residue and D08 as independent references. P04 requires accepted P03; P05 requires accepted P04. No solver implementation or new physical scope.
