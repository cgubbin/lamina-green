# Design

## Approved P05 publication — 9 December 2026

The maintainer accepted P05 and authorised merge/release before the subsequent issues. Exact reviewed8b4350e passed all remote compiler/archive/wheel gates and PR16 merged as6d3b7fe1a017c477a316ba7738714edb8cd58267. The additive release is alpha10/a10 under existing policy, with core0.2.7/optional mode0.5.0 unchanged. Release tasks6.1–6.4 preserve normal maintainer, provenance and clean-installation gates. Earlier pending-acceptance notes are historical. Issue fixes remain outside this release.

## Active P05 checkpoint — 9 December 2026

The maintainer authorised bounded P05 after the accepted P04 release and coordinated consumer-fix publication. Greenalpha9/a9 at24608247fa81ac14f55afe430ebfcebe3d0a65c6 is the published base. P01–P04 remain accepted and independent; P05 implementation and local validation are complete candidates, with scientific/API acceptance and remote qualification pending. No merge/publication authorisation for P05. The real-spectral matched constructor, signed-SI subtraction, full tensor/frequency/geometry checks, centre/cancellation evidence, contact retention and independent scalar/complex/tensor references are recorded in validation-p05.md and docs/POLE_SUBTRACTED_GREEN.md. Earlier planning-only/unimplemented statements below are historical. Non-pole acceleration remains separate.

## Accepted P02 / active P03 checkpoint — 8 December 2026

P02 was accepted by the maintainer and merged as5caeee1c20713d5b676241295756bd5b2db886a8, then published as Green alpha6/a6 through the existing gates. P03 is authorised next: independent nested quadrature of physical point residues, explicit fixed source/observation premise and sesquilinear pairing, separate SI quadrature controls and interface splits. It must not call P01 factors. The original quantitative budgets and P03 review gate remain. P04/P05 stay unimplemented. Earlier planning-only and pending-P02 paragraphs are historical.

## Active P01 implementation checkpoint — 7 December 2026

The morning user instruction authorises sequential implementation under the existing package gates. P01 is isolated from released47a3c23; no upstream changes were found. The selected construction is the specified physical pivot identity, not raw SVD alignment. Two explicit reference margins (matrix-relative and a gauge-invariant full-state/electric-jump bound) refuse component and total electric/source nodes; neither is a physical normalisation or rigorous error bound. Core already returns homogeneous field/source factors at the matching plane, so factor sampling at auxiliary anchors needs no core extension or new coincident full-Green trace. Public coincident residue reconstruction still refuses until P02 qualification. See candidate docs/MODAL_FACTORS.md for the exact contract and unchanged SI source/reconstruction maps.

Prior planning-only statements below are historical and superseded only by this scoped morning authorisation. P02–P05 remain unimplemented and gated; no automatic merge, publication or remainder acceleration.

## Context

See proposal.md. Source baseline is accepted Green PR6 d4205d84e51dc9c3cc72fc17be14c18a51f94888, merged a6a1dc102815e072d7c783e18761085e416611ec, core registry0.2.5 and optional mode0.3.1. Inspect src/modal_green.rs physical_residue, core coupled_pole_residue and docs/MODAL_GREEN.md before implementation. Existing point residues are gauge-invariant matrices, but raw core SVD factors from different matching planes do not share a global gauge. D08 direct real-spectral projection is an independent reference, not a modal approximation.

## Goals / Non-Goals

Support continuous fixed-profile modal projection and a testable direct remainder with explicit physical factors and eligibility. No variable-dependent observation dual, exterior/interface pole extension, general leaky/QNM pole extension, production solver, physical derivatives, compression or non-pole acceleration in these packages. No new default mode dependency. Preserve external consumer alpha3 integration independently.

## Decisions

### Dependency graph and independent work

P01 and P02 can proceed independently after release review. P03 requires P02 for overlapping supports; disjoint-support exploratory quadrature may start earlier but does not satisfy full P03 acceptance. P04 requires accepted P01 and P03; P05 requires P04 and the accepted D08 direct reference. Every package stops for review before the next dependent implementation. Acceleration remains investigate-projected-green-acceleration, with no task state duplicated here.

### Mathematical contracts

Write the physical betaSI residue K(z,z')=u(z) v(z')/d with a complex analytic source row v, not a Hermitian source contraction. Physical electric Green K is dimensionless; its current-response residue is i k0SI Z0 K in ohm/m. For fixed dimensionless observation and source shapes:

R_mn = integral dz dz' phi_m(z)^dagger K(z,z') psi_n(z').

R has m²; current-response residue has ohm m. Observation reference units/scales and source scales must match D08. There is no implicit dual fit or Gram inverse. Set U_m=integral phi_m^dagger u dz and V_n=integral v psi_n dz'; R=U V/d. Preserve rank-one physical structure only for eligible simple poles, not for degenerate groups. C05 core factors may be rescaled, but any change must cancel between numerator and denominator across every depth.

For P01 prefer a single retained matching reference and consistently propagated physical source/field factors using existing core operations. Before proposing an upstream API, test whether checked physical point matrices yield a suitable reference-pivot construction: choose source/observation reference depths and component pivot p=K(zo0,zs0)[i,j]; define u(z)=K(z,zs0)[:,j], v(z')=K(zo0,z')[i,:]/p. For a true rank-one kernel this reconstructs K exactly. Qualify pivot magnitude and cross-depth invariance and refuse unresolved pivots; do not silently regularise a node. This is a bounded reference alternative, not permission to expose private core matrices or introduce a second Maxwell implementation. Implementation review chooses the public factor container only after measured evidence.

P02 compares z->z' directed interior limits of the modal residue. The complete Green tensor has source jumps and a longitudinal contact distribution; its residue can be continuous even when the off-pole kernel is not. Prove/measure the actual supported limit, rather than copying a full-kernel averaging rule. Do not enable interface sheets or arbitrary coincident off-pole evaluation.

P03 is independent nested quadrature of physical point matrices, split at all material/profile interfaces. It must not call P04's separated factors internally. Refine source and observation controls independently. Include nonorthogonal complex polynomial/piecewise profiles, cross-layer supports and distinct roles/scales. No production profile grids.

P05 defines Gbar(beta)=projected direct G(beta)-R/(beta-beta_n). Use the identical local sheet and betaSI convention for both terms. D08 currently accepts real spectral coordinates; initially qualify subtraction on real punctured neighbourhoods via D08. For a complex contour cross-check, use the already bounded analytic point-response path plus independent continuous quadrature; do not cast a real snapshot to an analytic frequency operator. Holomorphic remainder claims require this actual analytic reference and convergence evidence, not real samples alone. Contact is analytic in beta at fixed frequency and stays in Gbar; continua/branch cuts/non-pole backgrounds are retained in the direct term. Avoid evaluating exactly at the pole via undefined infinity-minus-infinity. Any finite-centre Taylor evaluation is a separately validated algorithm.

### Quantitative gates

For P01, cross-depth all9 physical components must agree <=1e-8 scaled with <=1e-10 absolute floors on dimensionless point residues, including TE/TM, the accepted rotated-tensor hybrid pole, gauge rescalings and reference-point changes. Record conditioning, preparation and per-depth costs.

For P02, use both source- and observer-side sequences, at least four shrinking separations with roundoff monitoring. Require a convergence window to <=1e-6 scaled and <=1e-10 absolute on dimensionless residue entries. Treat analytic zeros with absolute criteria. Reference scalar closed forms independently; reject unresolved limits rather than widening tolerance.

For P03/P04, after explicit profile reference scaling, require <=1e-7 scaled and an absolute floor1e-10 times the product of source/observation support lengths (m²), justified against independent analytic fixtures. Test A-dagger R B covariance <=1e-8 scaled, coherent cancellation, at least three independent inner/outer refinements and direct projected contour/near-pole checks <=1e-6 where supported. P03 and P04 must not share their central quadrature/factorisation algorithm. Report profile construction/integration/application and memory separately; no universal production speed gate.

For P05 require reconstructed direct values <=1e-8 scaled plus an SI absolute budget derived from a homogeneous reference scale, recorded before numerical comparisons. Along shrinking offsets demonstrate the remainder stays bounded within a resolved window and avoids a residual1/offset trend; resolve pole centres and assess cancellation condition. Include longitudinal overlapping profiles and omission/double-contact negative controls. No unexplained pole subtraction or weak residual-only validation.

## Risks / Trade-offs

Depth nodes or ill-conditioned pivots -> explicit anchor evidence/refusal and reference changes; no arbitrary norm fixing. SVD gauge discontinuity -> common physical normalisation and independent point checks. Diagonal/source jumps -> qualify residue limits separately from off-pole/contact evaluation. Quadrature errors masking subtraction -> independent controls and scale budgets. Incorrect centre/cancellation -> independently refined centres, finite punctured windows, no weakened tolerances. A beta-dependent phi(beta)^dagger is anti-holomorphic -> fixed profiles initially; analytic dual deferred.

## Migration Plan

All additions remain separately gated and additive. Implement one package at a time after explicit approval; preserve accepted point/direct/radiation APIs and a mode-free default. Do not claim publication or integration support until that exact artifact/workflow is independently tested. Planning estimates at8–12h/week oversight: P01 about1 week/high, P02 about0.5–1 week/medium, P03 about1–2 weeks/medium, P04 about1 week/medium, P05 about1–2 weeks/high, plus review/contingency. These are oversight-capacity estimates, not machine-time commitments. No implementation in this tranche.
