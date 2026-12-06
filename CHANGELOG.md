# Changelog

## 0.1.0-alpha.1 / Python 0.1.0a1

Initial bounded continuous electric-source, spectral Green and exterior radiation
operators. Factorised continuous source projection, caller-coordinate batches and
Python arrays reuse core 0.2.3 and the existing lamina stack/material model.
Full-tensor interiors use coupled backends; exterior power initially requires
positive lossless isotropic media. This estimates radiation from supplied currents,
not a self-consistent device solution. Physical derivatives are not yet available.
