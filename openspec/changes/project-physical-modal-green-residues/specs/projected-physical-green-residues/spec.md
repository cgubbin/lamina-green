# Spec Delta

## Purpose

Provide continuously projected physical electric Green residues and a pole-subtracted direct reference while preserving physical units, local analytic context and non-pole response.

## ADDED Requirements

### Requirement: Common physical factor convention
Physical simple-pole factors SHALL reconstruct the same electric residue across supported source and observation depths, independent of local matching gauges. The operator SHALL identify its common reference, spectral coordinate, units and conditioning. Unresolved factors SHALL fail explicitly.

#### Scenario: Multiple source and observation depths
- **WHEN** supported depth pairs are evaluated with one common physical factorisation
- **THEN** all nine reconstructed components agree with independently evaluated point residues, including near-zero entries tested with absolute floors.

### Requirement: Coincident interior residue limit
Interior diagonal residue evaluation SHALL be supported only after independently qualified directed source and observation limits agree. Analytic contact distributions SHALL remain separate from isolated spectral residues. Material interfaces, exterior sources and defective poles SHALL retain explicit refusals outside their qualified envelope.

#### Scenario: Interior diagonal approach
- **WHEN** source and observation depths approach the same interior point from distinct supported sides
- **THEN** their residue limits agree within the documented budgets and introduce no contact delta or arbitrary averaging.

### Requirement: Direct fixed-profile residue projection
Projection SHALL accept distinct fixed complex vectorial source and observation profiles with explicit scales and sesquilinear pairing. It SHALL provide separate inner and outer quadrature evidence and retain interface splits. It SHALL NOT assume orthogonality, completeness or a Gram inverse.

#### Scenario: Independent source and observation changes
- **WHEN** fixed source shapes transform by B and observation shapes by A
- **THEN** the projected residue transforms as A dagger times R times B, including rectangular nonorthogonal changes.

### Requirement: Factorised projection agrees with direct reference
Factorised projected residues SHALL agree with independently integrated physical point residues and preserve coherent source application, units and provenance. The direct quadrature reference SHALL remain available for validation. Any failure of the supported simple-pole or conditioning assumptions SHALL remain explicit.

#### Scenario: Coherent cancellation
- **WHEN** complex source coefficients produce a small or cancelling response
- **THEN** direct and factorised applications agree using both absolute and scaled budgets without discarding phase or substituting zero.

### Requirement: Pole-subtracted direct remainder
Pole subtraction SHALL use the same fixed profiles, spectral variable, local sheet and response convention as the direct Green operator. The reconstruction SHALL equal the direct operator within documented error budgets. Contact, radiation continuum and non-pole terms SHALL remain in the remainder and SHALL NOT be replaced by a modal sum.

#### Scenario: Subtraction and reconstruction
- **WHEN** a qualified projected simple-pole term is subtracted from the direct projected response at supported nearby coordinates
- **THEN** adding that pole term back recovers the direct result, and overlapping longitudinal profiles retain their contact contribution exactly once.

### Requirement: Explicit analytic scope and independent direct path
Projected modal operations SHALL identify their fixed-frequency local analytic premise and pole eligibility. Beta-dependent conjugated observation profiles SHALL be refused unless a separately qualified analytic dual is provided. Existing direct and radiation operations SHALL remain usable without modal discovery or projected residues.

#### Scenario: Beta-dependent Hermitian observation profile
- **WHEN** a caller supplies an unqualified beta-dependent conjugated observation profile for meromorphic projection
- **THEN** the operation fails explicitly instead of claiming holomorphic continuation or using frozen derivatives.
