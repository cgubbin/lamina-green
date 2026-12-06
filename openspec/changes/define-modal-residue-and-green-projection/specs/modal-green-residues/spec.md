# Spec Delta

## Purpose

Provide physical electric Green residues at validated simple modal poles while retaining explicit source, observation, spectral-variable and analytic-sheet conventions.

## ADDED Requirements

### Requirement: Physical source and reconstruction factors
A residue SHALL include the source-jump and physical field-reconstruction maps and identify whether it represents the electric Green dyad or the current-to-electric response. Units, spectral variable and held coordinates SHALL be explicit. Existing scalar normalisation and coupled residue semantics SHALL remain unchanged.

#### Scenario: Unit electric moment
- **WHEN** a supported pole residue is applied to a complex electric current moment
- **THEN** its physical field agrees with the Laurent coefficient of the independently evaluated response, including source sign, longitudinal reconstruction and the i omega mu0 convention.

### Requirement: Analytic simple-pole evidence
A simple residue SHALL require one-dimensional geometric nullity, reconciled simple spectral order, nonzero transversality and declared analytic branch/constitutive context. Unsupported or ill-conditioned cases SHALL fail explicitly, without switching numerical gauges to manufacture a finite residue.

#### Scenario: Multiple spectral zero
- **WHEN** a matching system has one null vector but a double spectral zero
- **THEN** the simple-pole operation is unavailable and retains its multiplicity or transversality failure.

### Requirement: Gauge and coordinate covariance
Physical residues SHALL be invariant under tested nonzero complex left/right rescaling and compatible matching-basis changes. Spectral-coordinate changes SHALL transform the residue by the coordinate derivative. A complete modal expansion SHALL NOT be inferred from isolated residues.

#### Scenario: Canonical to SI coordinate
- **WHEN** a residue computed with a canonical inverse-centimetre coordinate is reported for an inverse-metre coordinate
- **THEN** the reported coefficient is multiplied by100 and the source/observation depths are independently converted to metres.

### Requirement: Independent resolvent validation
Supported residues SHALL agree with independent contour integration and near-pole resolvent limits within documented scaled and absolute error budgets. Branch thresholds, material singularities and defective or degenerate poles SHALL remain outside the initial support envelope.

#### Scenario: Isolated slab pole
- **WHEN** two shrinking contours enclose one supported simple pole and no other singularity
- **THEN** their integrated physical Green coefficients and near-pole limits agree with the residue prediction before roundoff dominates.

### Requirement: Optional modal integration
Direct Green/radiation calculations SHALL remain usable without modal discovery or residue evaluation. Rust modal provenance integration SHALL be optional; existing Python stack/material dependencies SHALL not require mode enumeration for direct evaluation.

#### Scenario: Direct-only consumer
- **WHEN** a consumer builds default Green features and supplies a supported stack/current
- **THEN** radiation and direct projected values remain available without a modal solve or mandatory Rust mode dependency.
