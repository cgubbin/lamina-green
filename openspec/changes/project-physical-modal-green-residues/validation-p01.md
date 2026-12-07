# P01 common physical residue factor qualification — 7 December 2026

Implementation candidate numerical commit0a14424, based on published Green47a3c23030b694edf9e7ae0d967aef3e0e4ef059. Core exact registry0.2.5, units0.1.1 and optional mode0.3.1 unchanged; no manifest changes, path patches or upstream extension. Original development checkouts preserved; source isolated under /tmp/lamina-projected-20261207/lamina-green.

## Mathematical and API result

Physical pivot chart u(z)=R(z,s0)[:,j]/p, v(s)=R(o0,s)[i,:], p=R(o0,s0)[i,j]. Local SVD factors are never stitched/aligned. Common reference/component is explicit. Matrix-relative and gauge-invariant full-state/electric-source-map pivot margins both require>=1e-4, plus relative seed rank-one defect<=1e-8. These are documented availability guards, not L2/power norms or guaranteed error bounds. Total electric or source-coupling nodes refuse normalisation but remain valid zero-valued samples in another resolved chart. Signed beta, fixed frequency,100 SI residue Jacobian, bilinear source contraction and physical contact separation are unchanged. Current-response residue multiplies by i k0SI Z0.

Rust PhysicalResidueFactors owns the context and retains reference/actual modal provenance. Source/observation records have explicit role, dimensionless complex3-vectors and original local core diagnostics. Reconstruction returns physical3x3 Green/current-response residues for distinct strict finite interiors. Python exposes the same chart, immutable complex128 arrays and typed ModalGreenFailure.kind refusals. Core already evaluates homogeneous fields/source coupling at the matching plane; auxiliary anchor factor evaluation needs no new coincident full-Green trace. Public coincident reconstruction remains refused pending P02.

## Local evidence

- Baseline at released47a3c23:8 physical modal tests passed, including independent scalar/tensor contours and near-pole checks.
- Candidate77 default Rust /78 optional mode Rust /78 extracted archive tests pass. Strict fmt/Clippy/rustdoc pass.
- Candidate wheel + published dependencies:16 focused Python tests and484 combined Green/mode tests pass without Rust on PATH. This candidate wheel retains a4 development metadata; it is NOT the published a4 artifact.
- All9 components and global chart changes: scalar TE/TM, distinct-permittivity bilayers, rotated/split full-tensor film; both Transfer4/Scatter4. Maximum observed absolute matrix norm difference5.38e-16, scaled difference4.56e-15 across recorded depth pairs; fixed budgets remain1e-8 scaled plus1e-10 absolute floors.
- Complex reciprocal global factor rescaling, reference changes, signed negative-beta reciprocity, longitudinal fields, source/observation anchors and SI optical rescaling pass. Optional accepted ModePoint provenance is retained.
- Wrong order, invalid components, interfaces/exteriors, coincident reconstruction and unresolved component/total electric/source node references refuse explicitly. Independent standard-library Robin propagation roots for the bilayer and odd-TE node are reproducible via tests/reference/bilayer_poles.py (including --odd-te).

## Matched small point workload

Optimised test profile, one local run, epsilon4 vacuum slab, no source/profile quadrature. Reference setup1.08ms. For n=4/8/16 sources and observers, direct pairwise calls16/64/256 took15.3/60.6/237.9ms; separate calls8/16/32 took7.83/14.9/30.3ms. Cached outer-product materialisation took1.62/3.44/13.1microseconds; maximum elementwise absolute difference<=4.72e-16. Factors hold384/768/1536 value bytes plus diagnostic records; total record bytes4352/8704/17408, compared with dense values2304/9216/36864 bytes. Context memory is separate. This is measured point reuse, not production-scale or projected-integral acceleration. Every factor sample still performs a core pole operation.

## Support/review gate

P01 is implemented and locally qualified but unaccepted, unmerged and unpublished. Supported remote Rust1.87/stable, optional1.94 and clean Python3.10/3.13 wheel qualification must pass at the submitted exact head. Stop for maintainer scientific/API review. P02–P05 remain unchecked; no general non-pole acceleration or production solver begins. Pole centres must be independently resolved; this operation performs no discovery/polishing and finite diagnostics do not certify a global sheet or field-space completeness. Published a4 and external consumer a3 baselines remain unchanged.
