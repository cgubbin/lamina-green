# Changelog

## 0.1.0-alpha.2 / Python 0.1.0a2

Continuous guided-mode/caller/sampled vector profiles, independent basis roles and modal context; scalar/full-tensor piecewise permittivity contrast and equivalent electric currents; multi-reference reconstruction and explicitly scoped L2 diagnostics. Interface-aware source conversion preserves directed jumps/gaps and explicit Fourier scaling. Fixed-kernel complex source gradients retain the factorised radiation representation. New coherent-current and travelling-window examples, with independent Fourier, quadrature and derivative validation. Existing alpha1 APIs remain supported. Source tabulation remains approximate; no physical-parameter derivative or self-consistent device-loss claim.

## 0.1.0-alpha.1 / Python 0.1.0a1

Initial bounded continuous electric-source, spectral Green and exterior radiation
operators. Factorised continuous source projection, caller-coordinate batches and
Python arrays reuse core 0.2.3 and the existing lamina stack/material model.
Full-tensor interiors use coupled backends; exterior power initially requires
positive lossless isotropic media. This estimates radiation from supplied currents,
not a self-consistent device solution. Physical derivatives are not yet available.
