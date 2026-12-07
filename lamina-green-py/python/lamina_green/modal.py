"""Fixed-frequency physical electric Green residues on a local guided beta sheet.

Candidate API. Beta is signed kx, ky=0. Coordinates and arrays use SI units.
No modal discovery, complete expansion, or frequency derivative is implied.
"""
from dataclasses import dataclass, field
from enum import Enum
import math

import numpy as np
from . import _native, _array, _stack_snapshot

ModalGreenFailure = _native.ModalGreenFailure


class LocalAnalyticAssumption(Enum):
    """Caller premise, distinct from numerical simple-pole evidence."""
    DECLARED_LOCALLY_ANALYTIC = "declared_locally_analytic"


@dataclass(frozen=True)
class LayerPoint:
    """Point strictly inside a finite layer; depth_m starts at that layer's bottom."""
    layer: int
    depth_m: float

    def __post_init__(self):
        if isinstance(self.layer, (bool, np.bool_)) or not isinstance(self.layer, (int, np.integer)) or self.layer < 0:
            raise ValueError("layer must be a nonnegative integer")
        if np.ndim(self.depth_m) != 0 or np.iscomplexobj(self.depth_m):
            raise ValueError("depth_m must be real")
        depth = float(self.depth_m)
        if not math.isfinite(depth) or depth <= 0:
            raise ValueError("depth_m must be positive and finite")
        object.__setattr__(self, "layer", int(self.layer))
        object.__setattr__(self, "depth_m", depth)

    def _tuple(self):
        return self.layer, self.depth_m


def _moment(value):
    result = _array(value, np.complex128, (3,))
    if not np.all(np.isfinite(result)):
        raise ValueError("current moment must be finite, in A m")
    return result


def _beta(value):
    if np.ndim(value) != 0:
        raise ValueError("beta_per_m must be a scalar signed kx")
    value = complex(value)
    return value.real, value.imag


def _matrix(data):
    return np.frombuffer(data, dtype=np.complex128).reshape(3, 3)


@dataclass(frozen=True, eq=False)
class AnalyticElectricDyad:
    """Regular G in m and separate delta coefficient in m²; readonly (3,3) arrays."""
    beta_per_m: complex
    source: LayerPoint
    observer: LayerPoint
    regular_m: np.ndarray
    contact_coefficient_m2: np.ndarray
    minimum_matching_margin: float
    electric_prefactor_ohm_per_m: complex

    def regular_electric_from_moment(self, moment_a_m):
        """Apply the regular current response; return Fourier E in V m."""
        result = self.electric_prefactor_ohm_per_m * (self.regular_m @ _moment(moment_a_m))
        if not np.all(np.isfinite(result)):
            raise ModalGreenFailure("nonfinite regular electric response")
        return result


@dataclass(frozen=True)
class SimplePoleEvidence:
    relative_boundary_defect: float
    second_singular_ratio: float
    relative_transversality: float
    canonical_denominator: complex


@dataclass(frozen=True, eq=False)
class ElectricGreenResidue:
    """Res_betaSI G is dimensionless; current-response residue is ohm/m.

    Rows are electric observation components; columns are electric current axes.
    The canonical denominator is gauge-dependent numerical evidence, not a norm
    that may be substituted for power or L2 normalisation.
    """
    beta_per_m: complex
    k0_per_m: float
    source: LayerPoint
    observer: LayerPoint
    green_residue: np.ndarray
    current_response_residue_ohm_per_m: np.ndarray
    evidence: SimplePoleEvidence
    local_count: int

    def electric_from_moment(self, moment_a_m):
        """Apply the residue of the current response to p [A m]; result has V."""
        result = self.current_response_residue_ohm_per_m @ _moment(moment_a_m)
        if not np.all(np.isfinite(result)):
            raise ModalGreenFailure("nonfinite electric residue application")
        return result

    @property
    def effective_index_green_residue_m(self):
        """Res_neff G = Res_betaSI G/k0SI, holding frequency fixed."""
        return _array(self.green_residue / self.k0_per_m, np.complex128, (3, 3))


@dataclass(frozen=True, eq=False, init=False)
class GuidedBetaGreen:
    """Reusable fixed-frequency snapshot of an existing lamina.Stack.

    Initial support: Transfer4/Scatter4, tensor interiors, positive real isotropic
    evanescent exteriors, distinct finite-layer interior points. Exterior roots
    and their beta derivatives share one anchored local analytic formula.
    Recreate after changing the stack or frequency. No frequency continuation of
    the snapshot or frequency/material derivative is exposed.
    """
    wavelength_m: float
    anchor_beta_per_m: float
    backend: str
    local_assumption: LocalAnalyticAssumption
    _native: object = field(repr=False)

    def __init__(self, stack, wavelength_m, anchor_beta_per_m, *, local_assumption, backend="scatter4"):
        if local_assumption is not LocalAnalyticAssumption.DECLARED_LOCALLY_ANALYTIC:
            raise ValueError("explicit LocalAnalyticAssumption required")
        wavelength, epsilon, mu, isotropic, thickness = _stack_snapshot(stack, wavelength_m, ModalGreenFailure)
        if np.ndim(anchor_beta_per_m) != 0 or np.iscomplexobj(anchor_beta_per_m):
            raise ValueError("anchor_beta_per_m must be real")
        anchor = float(anchor_beta_per_m)
        backend = str(backend).lower()
        native = _native.NativeModalGreen(wavelength, epsilon.tobytes(), mu.tobytes(),
            isotropic.tolist(), thickness.tobytes(), anchor, backend, True)
        object.__setattr__(self, "wavelength_m", wavelength)
        object.__setattr__(self, "anchor_beta_per_m", anchor)
        object.__setattr__(self, "backend", backend)
        object.__setattr__(self, "local_assumption", local_assumption)
        object.__setattr__(self, "_native", native)

    @property
    def k0_per_m(self):
        return self._native.k0_per_m()

    def at(self, beta_per_m, *, source, observer):
        """Physical regular dyad with a separate contact distribution."""
        if not isinstance(source, LayerPoint) or not isinstance(observer, LayerPoint):
            raise TypeError("source and observer must be LayerPoint values")
        g, contact, margin = self._native.at(_beta(beta_per_m), source._tuple(), observer._tuple())
        return AnalyticElectricDyad(complex(beta_per_m), source, observer, _matrix(g),
            _matrix(contact), margin, 1j * self.k0_per_m * 376.730313412)

    def residue(self, beta_per_m, *, source, observer, local_count):
        """Checked simple pole; local_count is explicit reconciled spectral evidence.

        None, zero or multiple counts are refused; no root search or polishing
        occurs. Near a pole use at() with resolved offsets, not artificial loss.
        """
        if not isinstance(source, LayerPoint) or not isinstance(observer, LayerPoint):
            raise TypeError("source and observer must be LayerPoint values")
        if local_count is not None:
            if isinstance(local_count, (bool, np.bool_)) or not isinstance(local_count, (int, np.integer)) or local_count < 0:
                raise ValueError("local_count must be a nonnegative integer or None")
            local_count = int(local_count)
        g, response, diagnostics, denominator = self._native.residue(
            _beta(beta_per_m), source._tuple(), observer._tuple(), local_count)
        evidence = SimplePoleEvidence(*diagnostics, complex(*denominator))
        return ElectricGreenResidue(complex(beta_per_m), self.k0_per_m, source, observer,
            _matrix(g), _matrix(response), evidence, local_count)
