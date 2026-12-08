## ADDED Requirements

### Requirement: Qualified mode and Green release compatibility
Green SHALL provide a registry-resolvable Rust and Python release compatible with mode0.4/core0.2.6 while preserving its continuous operator conventions, supported interfaces and mode-free direct path.

#### Scenario: Published installation
- **WHEN** a consumer installs the documented new exact package tuple from registries
- **THEN** dependency resolution succeeds without source patches or forced dependency overrides, and the public continuous mode/current/radiation workflow passes

#### Scenario: Unfinished scientific work
- **WHEN** the compatibility release is assembled
- **THEN** it contains only accepted main capabilities and does not include unaccepted P02 coincident-residue changes

#### Scenario: Optional modal consumer
- **WHEN** the optional Rust modal feature uses mode0.4
- **THEN** it compiles and passes qualification on its declared compiler without adding a mandatory mode dependency to direct radiation
