# Spec Delta

## ADDED Requirements

### Requirement: Typed reusable continuous profiles
Profiles SHALL preserve complex vectorial fields, quantity kind, directed interface limits and modal provenance where available. Basis role SHALL be distinct from quantity; profiles from different reference structures SHALL be permitted. No orthogonality, same-stack origin or transverse-coordinate independence SHALL be assumed.

#### Scenario: Multiple modal references
- **WHEN** a basis contains fields from two reference stacks
- **THEN** reconstruction evaluates their registered continuous vectors with explicit coefficients and retains each profile's context and normalisation provenance.

### Requirement: Independent contrast and source mathematics
Generic continuous tensor permittivity contrast SHALL multiply electric field profiles to form physical polarisation currents with explicit frequency/units. These operations SHALL NOT depend on radiation-channel types or impose fabrication/grid semantics.

#### Scenario: Piecewise tensor contrast
- **WHEN** a complex vector field crosses a contrast or material interface
- **THEN** the constructed current preserves the appropriate directed limits and never interpolates across the jump implicitly.

### Requirement: Explicit native source representation
Radiation adapters SHALL preserve the dimensionless-shape/A coefficient convention, one column per source and explicit tabulation/quadrature evidence. Piecewise profiles SHALL preserve gaps and nonzero endpoint limits.

#### Scenario: Source with disjoint or adjacent pieces
- **WHEN** a source is converted for native projection
- **THEN** coherent amplitudes agree with direct interval superposition under the same represented profile and supplied coefficients.

### Requirement: Honest diagnostics and differentiation
L2 conditioning/projection diagnostics SHALL state their metric, finite integration domain and approximation. They SHALL NOT imply power or resolvent normalisation. Fixed-kernel source derivatives SHALL satisfy the stated complex differential and SHALL NOT be advertised as physical parameter derivatives.

#### Scenario: Dependent profiles and source perturbation
- **WHEN** profiles are dependent or a complex source direction is tested
- **THEN** rank deficiency is explicit, no inverse or penalty is silently introduced, and dP=2Re(dq†g) agrees with independent directional checks.

### Requirement: Bounded integration validation
Synthetic examples SHALL cover mode-derived/piecewise/multi-reference currents, coherent superposition, finite travelling windows and independently refined radiation. Released and candidate functionality SHALL remain distinguishable.

#### Scenario: Extended travelling source
- **WHEN** a source carrier lies outside the exterior light cones and its finite window is widened
- **THEN** resolved spectral broadening/radiation is reported separately from intrinsic straight-waveguide loss, without claiming a self-consistent device solver.
