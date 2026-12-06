# Design

## Context

Alpha1 is published: core0.2.3, mode/Python0.3.1, quad0.4.1, Green Rust0.1.0-alpha.1/Python0.1.0a1. Full compiler1.87/stable and Python3.10/3.13 package gates pass. Fresh public-index installation passes431 tests and the slab-current smoke. Current Python source profiles are single-interval linear interpolants; exact directed jumps require interval splitting. User authorises T05 now and clarifies future use by radiation and dimensional reduction.

## Goals / Non-Goals

Implement the integration-critical continuous field/contrast/current workflow without expanding its immediate acceptance criteria. Do not implement C05 residues, D08 Green projection, general biorthogonal normalisation/compression, production solvers or comprehensive physical derivatives.

## Decisions

- Quantity and basis role are distinct typed enums. E, H and electric-current profiles carry their actual SI meanings; observation/source/representation roles do not impose orthogonality or a metric. A basis may combine profiles from different reference stacks. No implicit basis inversion or normalisation.
- Pure profile/contrast mathematics lives in a separable module under the existing Green package for this consumer. It imports no radiation operator. Radiation conversion is a separate adapter. Do not introduce a speculative shared crate; extraction remains possible when concrete consumers justify it.
- Native mode-backed profiles retain continuous field evaluation. Caller and sampled profiles declare their continuous reconstruction and breaks. Tensor contrast multiplies full complex vectors without conjugation: J=-i omega epsilon0 Deltaepsilon E. No fabrication semantics or planar masks.
- Preserve modal identity/reference hash, coordinate registration, normalisation description and spectral/directional context where available. Profiles are evaluations at stated contexts, not assertions of independence from k_parallel or direction. Future parameter-dependent families may provide different profiles per coordinate; fixed-basis versus total derivatives remain distinct.
- Guided power normalisation comes from existing mode APIs. L2 Gram/reconstruction diagnostics are explicitly numerical representation diagnostics, not power/energy/resolvent normalisation or completeness proofs. General left/right pairings for C05/D08 remain explicit future operations.
- Native radiation adapter tabulates only when requested, splitting at field/contrast interfaces with directed limits. Report interpolation refinement separately from native quadrature. Preserve one column per physical source even if piecewise; no hidden coefficient duplication.
- Source shapes remain dimensionless: divide physical J[A/m²] by a caller-explicit positive reference current density and use the same scale in planar coefficients. qhat remains A. No parallel material or unit API.
- Fixed-kernel g=T†W(Tq)=dP/dq* uses O(KN) factors and real differential2Re(dq†g). No physical-parameter or basis derivative is implied.

## Acceptance

Retain published baseline56 Rust/431 Python checks and all numerical conventions. Independently verify scalar/tensor current formulae, directed jumps/gaps, mode E/H sampling, reconstruction across multiple references, coefficient covariance and normalization scale invariance at1e-8 scaled or tighter. Optional Gram diagnostics must expose metric/window/refinement/rank threshold and rank deficiency; no PSD clipping or silent inverse. Direct/native segmented/factorised source response must agree at1e-8 or tighter. Gradient finite-difference/duality checks require1e-6 scaled or tighter with absolute controls near zero. Travelling-window example must verify spectral refinement and distinguish finite-window radiation from infinite-guide loss; do not infer device accuracy. Record construction/evaluation cost and limitations. Candidate APIs remain reviewable/unpublished until T05 acceptance.

## Risks / Trade-offs

Continuous native mode profiles and tabulated radiation sources are different representations: keep that boundary explicit and never smooth jumps. No universal rigorous interpolation error bound is claimed. Observation bases are represented without committing to a particular conjugation or physical Green pairing. Current finite-support limitations remain. Existing real-coordinate array validation should reject unsupported complex-valued positions rather than discard their imaginary part.

## Migration Plan

Branch from released Green source, add small compatible value/profile and source pieces, run targeted independent tests plus retained release gates, update actual-API handoff, and stop for T05 review. Preserve C05/D08-relevant architecture/limits in programme decisions. After acceptance prepare their dependency assessment; do not start those implementations automatically.
