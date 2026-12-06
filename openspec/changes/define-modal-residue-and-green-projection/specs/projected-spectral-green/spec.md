# Spec Delta

## Purpose

Provide value-level spectral electric Green operators projected between distinct continuous source and observation profiles for future electromagnetic dimensional reduction.

## ADDED Requirements

### Requirement: Distinct profiles and explicit pairing
Projection SHALL accept distinct finite source and observation profiles, including nonorthogonal profiles from different references. Initial electric projection SHALL state its componentwise sesquilinear observation pairing and profile scales. It SHALL not infer a dual basis, field-space completeness or resolvent normalisation.

#### Scenario: Independent changes of bases
- **WHEN** observation profiles transform by A and source profiles by B
- **THEN** their paired Green matrix transforms as A dagger times G times B without an implicit Gram inverse.

### Requirement: Distribution-aware projection
Projection SHALL include the longitudinal contact distribution analytically under the vertical integrals, with directed material/profile limits and quadrature split at interfaces. A point source exactly on an unsupported material interface SHALL fail rather than receive an arbitrary host material.

#### Scenario: Overlapping source and observation support
- **WHEN** the source and observation profiles overlap
- **THEN** the contact contribution is accounted for once and omission of that term is detected by an independent homogeneous-medium longitudinal test.

### Requirement: Explicit response units
Results SHALL distinguish the electric Green projection from its i omega mu0 current-to-electric response. Source Fourier coefficients and profile scales SHALL retain T05 conventions. General Green matrices SHALL NOT be advertised as Hermitian or positive semidefinite radiation power matrices.

#### Scenario: Dimensionless profiles
- **WHEN** both profile collections are dimensionless and paired by a vertical double integral
- **THEN** the electric Green projection has units m cubed and its current-response matrix has units ohm m squared.

### Requirement: Direct evaluation evidence
Projection SHALL provide ordered caller-spectral-coordinate evaluation, fallible application and independent source/observation quadrature evidence. It SHALL be independently validated against analytic homogeneous projection and direct continuous-profile application, without introducing planar simulation grids.

#### Scenario: Prescribed coefficient vector
- **WHEN** several represented source profiles are combined coherently
- **THEN** projected response equals directly integrated physical fields for those same represented profiles within the published error budget.

### Requirement: Preserved direct support envelope
The initial projected operator SHALL reuse existing backend eligibility and real-spectral support restrictions. Mode discovery, complex continuation, general compression, physical parameter derivatives and self-consistent solvers SHALL NOT be prerequisites for value-level projection.

#### Scenario: Unresolved driven coordinate
- **WHEN** an eligible backend reports an unresolved spectral solve
- **THEN** projection preserves the coordinate and cause instead of substituting zero, regularised loss or a modal approximation.
