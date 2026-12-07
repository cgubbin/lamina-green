# Proposal

## Why

Accepted physical point residues do not yet provide a globally consistent separable vertical operator. Continuous projection and pole subtraction require an independently checked reference, well-defined diagonal limits and common physical factors across depths.

## What Changes

- C05-P01: globally consistent physical residue factors, independent of local matching-plane/SVD gauges.
- C05-P02: directed coincident interior residue limits, distinct from full Green contact distributions.
- C05-P03: independent direct quadrature of physical residues between fixed source/observation profiles.
- C05-P04: factorised projected residues compared against the direct reference.
- C05-P05: a pole-subtracted projected direct Green remainder retaining contact, continuum and non-pole contributions.

This is a proposal only; no implementation is authorised in the current release tranche. Each package has its own review gate.

## Capabilities

### New Capabilities

- `projected-physical-green-residues`: common physical factors, interior limits, fixed-profile weak projection and pole-subtracted direct reference.

### Modified Capabilities

None: accepted point/modal and direct D08 APIs remain reference contracts. Any future extension of point eligibility requires independent acceptance rather than silently broadening existing APIs.

## Impact

Future lamina-green and Python additions, optionally reusing mode provenance. Core changes only if a concrete missing common-reference operation is demonstrated. No mandatory mode dependency, caller grids, new normalisation, production integral solver or company-specific data. Non-pole construction acceleration stays in existing investigate-projected-green-acceleration.
