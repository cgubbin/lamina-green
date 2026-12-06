# Proposal

## Why

Published radiation alpha and the released-API slab smoke now work. The immediate friction is assembling continuous mode-derived vector profiles, contrast products and explicitly normalised native source shapes without interpolating across jumps. T05 should make that workflow convenient while retaining reusable profile/basis contracts for later C05/D08.

## What Changes

- Add a thin continuous profile module independent of radiation operators: distinct electric/magnetic/current quantities, source/observation/representation roles, complex vector values, directed interfaces and modal/spectral provenance.
- Reuse existing native continuous mode field evaluation; support caller and explicit piecewise-linear profiles, generic finite piecewise tensor permittivity contrast, current products and cross-reference reconstruction.
- Add a minimal native piecewise-source adapter with explicit current-density scale and interpolation evidence, preserving the released SourceProfile/SourceBasis APIs.
- Add optional explicitly labelled L2 conditioning/reconstruction diagnostics and a fixed-kernel source Wirtinger gradient without dense kernels.
- Validate multi-reference currents, tensor contrast, coherent interference and travelling-source/window limits; deliver a reviewable candidate and public handoff distinguishing released alpha1 from new functionality.

## Capabilities

### New Capabilities

- `continuous-vertical-sources`: reusable continuous profiles and typed basis roles, contrast/current construction and radiation adapters.

### Modified Capabilities

None.

## Impact

Green Python convenience layer and small Rust source-builder addition, using released mode/core/quad APIs. Isolated feature branch; original checkouts and alpha1 artifacts preserved. No modal residues, general projected Green operator, physical-parameter derivative engine, grids or self-consistent solver. C05/D08 dependency assessment follows T05 acceptance; do not automatically proceed to comprehensive parameter differentiation.
