# Proposal

## Why

Accepted T05 supplies continuous field/current representations and released radiation operators. The next bounded capabilities are physical modal Green residues (GREEN.C05) and projection of the existing spectral Green response between distinct vertical source/observation bases (REDUCE.D08), without making modal discovery a prerequisite for direct radiation.

## What Changes

- Specify D08 value-level electric Green projection, including its longitudinal contact distribution, explicit pairing, units, quadrature evidence and independent source/observation bases.
- Specify C05 physical electric Green residues by adapting existing core source-jump residues and scalar mode normalisation; preserve analytic spectral coordinates, branches, source coupling and field reconstruction.
- Keep mode integration optional in Rust; retain the existing Python stack dependency without requiring modal enumeration or pole selection for direct/projected evaluation.
- Define independent validation, bounded sequencing and review gates. This request creates a design checkpoint only: implementation tasks remain unstarted pending approval.

## Capabilities

### New Capabilities

- `modal-green-residues`: source- and observation-resolved physical electric Green residues with explicit simple-pole and spectral evidence.
- `projected-spectral-green`: continuous electric Green projection with distinct finite source and observation representations, explicit pairing/contact terms and value-level evidence.

### Modified Capabilities

None. Existing modal-pole-normalization, guided-field-projection and accepted coupled-residue validation remain authoritative; no replacement normalisation or completeness claim.

## Impact

Proposed implementation primarily affects lamina-green and its Python bindings. Core0.2.3 already exposes coupled source-jump residues; mode0.3.1 already supplies search/chart/field/normalisation infrastructure. Any minimum missing core access will be separately justified by an actual adapter blocker. No mandatory new mode dependency on the Rust direct path, production solver, planar grid, differentiation engine, compression framework or proprietary integration is proposed.
