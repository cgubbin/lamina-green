# Proposal

## Why

The weakly leaky field-recovery correction requires mode/Python0.4.0 and its additive core0.2.6 field-container API. Green's exact Rust pins and Python upper bound currently prevent a normal compatible installation. A bounded compatibility release is necessary; unfinished coincident-residue work must remain separate.

## What Changes

- Update registry pins to core0.2.6 and optional mode0.4.0; update Python requirement to lamina-py>=0.4.0,<0.5.
- Prepare Green Rust0.1.0-alpha.5/Python0.1.0a5 and document the exact independently qualified tuple.
- Include the already accepted/merged P01 common physical factors from main; no new numerical implementation or P02 capability.
- Preserve default Rust1.87, optional modal/binding Rust1.94 and published alpha3/alpha4 artifacts.

## Capabilities

### New Capabilities

- `mode-release-compatibility`: qualified installation of continuous Green/radiation operators alongside the mode0.4 field APIs.

### Modified Capabilities

None. Continuous operator implementations and numerical conventions remain unchanged.

## Impact

Cargo/Python dependency and version metadata, lockfile, public compatibility documentation and release qualification only. No source changes to the Green Maxwell, radiation, physical residue or projection operators. This is a necessary dependency of the authorised SOI bug fix, not a new scientific tranche. Original development and P02 checkouts remain untouched.
