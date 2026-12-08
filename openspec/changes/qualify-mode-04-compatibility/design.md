# Design

## Context

Current Green main e3d89a15f8606ae23e7fcbcfc383fa9671f63ec7 includes accepted P01 PR8 and public documentation cleanup. Published alpha4 pins core=0.2.5, optional mode=0.3.1 and lamina-py<0.4. Mode0.4 requires core>=0.2.6 and exposes explicit finite-distance fields; the old pins are incompatible with that installation.

## Goals / Non-Goals

Provide one versioned registry-only compatibility tuple and qualify the existing public bridge. Do not merge P02, change numerical operators, broaden residue support, implement projected residues, or promote the historic alpha3 external-workflow baseline automatically.

## Decisions

Pin core=0.2.6 and optional Rust mode=0.4.0, require Python mode>=0.4.0,<0.5, retain units=0.1.1 and quad-rs=0.4.1. Bump Green alpha5/a5 under the existing release version mapping. Source is current accepted main, with no production numerical source edits. Publish only after mode0.4 registry artifacts and normal Green gates pass. Default direct Green remains independent of modal discovery; optional modal still needs Rust1.94.

## Validation

Run default and optional-modal source/archive suites; qualify Rust1.87/stable and optional1.94. Build/install the candidate wheel with mode0.4 and run both Python suites and the standalone continuous slab-mode/current/radiation example. Run a finite-distance SOI profile-to-current bridge example, with explicit unresolved leakage evidence and no device-loss claim. Verify both registry archives, publisher provenance and a fresh published-only installation. Document that previously published alpha3/alpha4 artifacts keep their original constraints.

## Risks / Trade-offs

Mode0.4 adds Rust configuration fields; compile the optional consumer, not merely the direct path. Dependency upgrades must not imply new material or residue eligibility. Accepted P01 is released with its existing conditioning and independent point-reference tests; it does not provide coincident limits or projection.
