"""Continuous factorised radiation: M2-alpha candidate, not a planar solver.

Use existing lamina.Stack materials. Arrays use SI Fourier conventions:
exp(-i omega t), forward exp(-i k.rho), inverse spectral measure d²k/(2pi)².
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Sequence
import math
import numpy as np
import lamina
from . import _native

__version__ = "0.1.0a10"
RadiationError = _native.RadiationError
BatchEvaluationError = _native.BatchEvaluationError
CHANNEL_ORDER = ("lower_TE", "lower_TM", "upper_TE", "upper_TM")
ACCOUNTING = "lower_upper_propagating_exteriors_only"

def _array(value, dtype, shape=None):
    """Immutable owned bytes backing; restoring writeability is intentionally refused."""
    if np.dtype(dtype).kind == "f" and np.iscomplexobj(value):
        raise ValueError("real coordinate/weight arrays cannot contain complex values")
    a = np.ascontiguousarray(value, dtype=dtype)
    if shape is not None and a.shape != shape:
        raise ValueError(f"expected shape {shape}, got {a.shape}")
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)

@dataclass(frozen=True, eq=False)
class SourceProfile:
    """Dimensionless Cartesian shape, linearly interpolated at physical z knots.

    Zero outside support; nonzero endpoints have directed limits. This is a
    continuous source representation, not a Maxwell simulation grid.
    """
    z_m: np.ndarray
    values: np.ndarray

    def __post_init__(self):
        z = _array(self.z_m, np.float64)
        values = _array(self.values, np.complex128, (z.size, 3))
        if z.ndim != 1 or z.size < 2 or not np.all(np.isfinite(z)) or not np.all(np.diff(z) > 0):
            raise ValueError("profile z_m must be a finite strictly increasing vector with at least two knots")
        if not np.all(np.isfinite(values)):
            raise ValueError("profile values must be finite")
        object.__setattr__(self, "z_m", z)
        object.__setattr__(self, "values", values)

@dataclass(frozen=True, eq=False)
class PiecewiseSourceProfile:
    """One dimensionless source with directed jumps and zero gaps between pieces."""
    segments: Sequence[SourceProfile]
    provenance: object = None

    def __post_init__(self):
        from .vertical import _freeze
        pieces = tuple(self.segments)
        if not pieces or not all(isinstance(p, SourceProfile) for p in pieces):
            raise ValueError("segments must be nonempty SourceProfile objects")
        if any(a.z_m[-1] > b.z_m[0] for a, b in zip(pieces[:-1], pieces[1:])):
            raise ValueError("segments must be ordered and nonoverlapping")
        object.__setattr__(self, "segments", pieces)
        object.__setattr__(self, "provenance", _freeze(dict(self.provenance or {})))

@dataclass(frozen=True, eq=False)
class SourceBasis:
    """Ordered source shapes; no independence, orthogonality or modal completeness assumed."""
    profiles: Sequence[SourceProfile | PiecewiseSourceProfile]
    _native: object = field(init=False, repr=False)

    def __post_init__(self):
        profiles = tuple(self.profiles)
        if not profiles or not all(isinstance(p, (SourceProfile, PiecewiseSourceProfile)) for p in profiles):
            raise ValueError("profiles must be nonempty simple/piecewise source profiles")
        object.__setattr__(self, "profiles", profiles)
        if all(isinstance(p, SourceProfile) for p in profiles):
            native = _native.NativeSourceBasis(
                [p.z_m.tobytes() for p in profiles], [p.values.tobytes() for p in profiles])
        else:
            pieces = [p.segments if isinstance(p, PiecewiseSourceProfile) else (p,) for p in profiles]
            native = _native.NativeSourceBasis.from_segments(
                [[p.z_m.tobytes() for p in source] for source in pieces],
                [[p.values.tobytes() for p in source] for source in pieces])
        object.__setattr__(self, "_native", native)

    def __len__(self):
        return len(self.profiles)

@dataclass(frozen=True)
class QuadratureSettings:
    relative_tolerance: float = 1e-8
    absolute_tolerance_v_m: float = 1e-14
    max_evaluations: int = 5000
    minimum_interval_m: float = 1e-12

    def __post_init__(self):
        r, a, m = self.relative_tolerance, self.absolute_tolerance_v_m, self.minimum_interval_m
        if not all(math.isfinite(v) for v in (r, a, m)) or r < 0 or a < 0 or r+a == 0 or m <= 0:
            raise ValueError("finite nonnegative tolerances and positive minimum interval required")
        if not isinstance(self.max_evaluations, int) or self.max_evaluations <= 0:
            raise ValueError("max_evaluations must be a positive integer")

    def _tuple(self):
        return (self.relative_tolerance, self.absolute_tolerance_v_m, self.max_evaluations, self.minimum_interval_m)

def _stack_snapshot(stack, wavelength_m, failure_class=RadiationError):
    if not isinstance(stack, lamina.Stack):
        raise TypeError("stack must be an existing lamina.Stack")
    if stack.left_termination is not None or stack.right_termination is not None:
        raise failure_class("radiation operators currently require open exterior terminations")
    if not hasattr(stack, "constitutive_tensors"):
        raise failure_class("a compatible lamina-py sampling-bridge build is required; see the alpha compatibility manifest")
    if np.iscomplexobj(wavelength_m):
        raise ValueError("wavelength_m must be real")
    wavelength = float(wavelength_m)
    epsilon, mu, isotropic = stack.constitutive_tensors(wavelength)
    thickness = np.asarray([layer.thickness_m for layer in stack.layers], dtype=np.float64)
    return wavelength, epsilon, mu, isotropic, thickness

def _prepared_snapshot(stack, wavelength_m, reference_planes_m, backend):
    wavelength, epsilon, mu, isotropic, thickness = _stack_snapshot(stack, wavelength_m)
    if reference_planes_m is None:
        # NativeStack also stores radiation planes. These unused closure values
        # do not enclose or restrict sources in the general Green path.
        planes = (0., float(thickness.sum()))
    else:
        plane_values = tuple(reference_planes_m)
        if any(np.iscomplexobj(v) for v in plane_values):
            raise ValueError("reference planes must be real")
        planes = tuple(float(v) for v in plane_values)
        if len(planes) != 2:
            raise ValueError("reference_planes_m must contain lower and upper positions")
    backend = str(backend).lower()
    native = _native.NativeStack(wavelength, epsilon.tobytes(), mu.tobytes(),
        isotropic.tolist(), thickness.tobytes(), planes, backend)
    return wavelength, backend, planes, native

@dataclass(frozen=True, eq=False, init=False)
class RadiationStack:
    """Fixed-wavelength value snapshot of an existing open lamina.Stack.

    Recreate after changing frequency or physical materials. No derivative is
    supplied by freezing values. All numerical propagation remains in Rust/core.
    """
    wavelength_m: float
    backend: str
    reference_planes_m: tuple[float, float]
    _native: object = field(repr=False)

    def __init__(self, stack: lamina.Stack, wavelength_m: float, *, reference_planes_m, backend="scatter4"):
        if reference_planes_m is None:
            raise TypeError("radiation reference planes must be supplied")
        wavelength, backend, planes, native = _prepared_snapshot(stack, wavelength_m, reference_planes_m, backend)
        object.__setattr__(self, "wavelength_m", wavelength)
        object.__setattr__(self, "backend", backend)
        object.__setattr__(self, "reference_planes_m", planes)
        object.__setattr__(self, "_native", native)

    def evaluate(self, k_parallel_per_m, source_basis: SourceBasis, *, settings=None):
        """Project at caller-supplied coordinates of shape (K,2), preserving order.

        Failures carry their coordinate index; no placeholder numeric rows are
        returned. The GIL is released during native projection/quadrature.
        """
        coordinates = _array(k_parallel_per_m, np.float64)
        if coordinates.ndim != 2 or coordinates.shape[1] != 2:
            raise ValueError("k_parallel_per_m must have shape (K,2)")
        if not isinstance(source_basis, SourceBasis):
            raise TypeError("source_basis must be SourceBasis")
        controls = QuadratureSettings() if settings is None else settings
        if not isinstance(controls, QuadratureSettings):
            raise TypeError("settings must be QuadratureSettings")
        batch = self._native.evaluate(coordinates.tobytes(), source_basis._native, controls._tuple())
        return RadiationBatch(batch, coordinates, self.reference_planes_m)

@dataclass(frozen=True, eq=False)
class RadiationResult:
    amplitudes_v_m: np.ndarray
    channel_power_w_m2: np.ndarray
    accounting: str = ACCOUNTING

    @property
    def lower_power_w_m2(self):
        return self.channel_power_w_m2[:, :2].sum(axis=1)

    @property
    def upper_power_w_m2(self):
        return self.channel_power_w_m2[:, 2:].sum(axis=1)

    @property
    def total_exterior_power_w_m2(self):
        return self.channel_power_w_m2.sum(axis=1)

@dataclass(frozen=True, eq=False, init=False)
class RadiationBatch:
    """Factorised arrays and evidence. Native storage retained for checked apply.

    Exports make one bulk copy per array into immutable owned bytes; NumPy views
    need no per-element conversion. Dense N×N storage is allocated only on request.
    """
    T_ohm_m: np.ndarray
    W_per_ohm: np.ndarray
    k_parallel_per_m: np.ndarray
    kz_per_m: np.ndarray
    electric_basis: np.ndarray
    impedance_scaled_magnetic_basis: np.ndarray
    propagating: np.ndarray
    attenuation_underflow_possible: np.ndarray
    quadrature_error_v_m: np.ndarray
    quadrature_evaluations: np.ndarray
    reference_planes_m: tuple[float, float]
    _native: object = field(repr=False)

    def __init__(self, native, coordinates, planes):
        k, _, n = native.shape()
        arrays = {
            "T_ohm_m": (native.t_bytes(), np.complex128, (k, 4, n)),
            "W_per_ohm": (native.w_bytes(), np.float64, (k, 4)),
            "kz_per_m": (native.kz_bytes(), np.complex128, (k, 4)),
            "electric_basis": (native.electric_basis_bytes(), np.complex128, (k, 4, 3)),
            "impedance_scaled_magnetic_basis": (native.magnetic_basis_bytes(), np.complex128, (k, 4, 3)),
            "propagating": (native.regime_bytes(), np.bool_, (k, 4)),
            "attenuation_underflow_possible": (native.underflow_bytes(), np.bool_, (k,)),
            "quadrature_error_v_m": (native.quadrature_error_bytes(), np.float64, (k, n, 2)),
            "quadrature_evaluations": (native.quadrature_evaluations_bytes(), np.uint64, (k, n)),
        }
        for name, (data, dtype, shape) in arrays.items():
            object.__setattr__(self, name, np.frombuffer(data, dtype=dtype).reshape(shape))
        object.__setattr__(self, "_native", native)
        object.__setattr__(self, "k_parallel_per_m", coordinates)
        object.__setattr__(self, "reference_planes_m", planes)

    def apply(self, q_fourier_a):
        """Apply q[K,N] in A; q[N] explicitly broadcasts to every coordinate."""
        q = np.asarray(q_fourier_a, dtype=np.complex128)
        k, _, n = self.T_ohm_m.shape
        if q.shape == (n,):
            q = np.broadcast_to(q, (k, n))
        if q.shape != (k, n):
            raise ValueError(f"coefficients must have shape {(k,n)} or {(n,)}")
        b, p = self._native.apply(np.ascontiguousarray(q).tobytes())
        return RadiationResult(np.frombuffer(b, dtype=np.complex128).reshape(k,4),
            np.frombuffer(p, dtype=np.float64).reshape(k,4))

    def dense_kernel_ohm_m2(self):
        """Explicit optional R[K,N,N]=T†WT in ohm m²; O(KN²) storage."""
        k, _, n = self.T_ohm_m.shape
        return np.frombuffer(self._native.dense_bytes(), dtype=np.complex128).reshape(k,n,n)

    def power_gradient_q_conjugate(self, q_fourier_a, *, channel_weights=None):
        """Fixed-kernel dP/dq* in V m²; dP=2 Re(dq†g), per coordinate.

        Real channel weights may encode a caller's objective. Returned shape is
        (K,N), including when q[N] broadcasts: sum over K for a shared variable,
        with the caller's spectral weights. No parameter/basis derivative or
        dense kernel is constructed.
        """
        k, _, n = self.T_ohm_m.shape
        q = np.asarray(q_fourier_a, dtype=np.complex128)
        if q.shape == (n,):
            q = np.broadcast_to(q, (k, n))
        if q.shape != (k, n):
            raise ValueError("source coefficients must have shape (K,N) or (N,)")
        w = np.ones((k, 4)) if channel_weights is None else _array(channel_weights, np.float64)
        if w.shape == (4,):
            w = np.broadcast_to(w, (k, 4))
        if w.shape != (k, 4) or not np.isfinite(w).all():
            raise ValueError("finite channel weights must have shape (K,4) or (4,)")
        data = self._native.gradient(np.ascontiguousarray(q).tobytes(), np.ascontiguousarray(w).tobytes())
        return np.frombuffer(data, dtype=np.complex128).reshape(k, n)

@dataclass(frozen=True)
class SourceConversion:
    basis: SourceBasis
    reference_current_a_per_m2: float
    tabulation_evidence: tuple


def source_basis_from_currents(currents, *, reference_current_a_per_m2, points_per_interval=33):
    """Explicitly tabulate physical currents, preserving one source column each.

    Multiply dimensionless planar envelope Fourier transforms (m²) by the same
    reference current density to obtain qhat (A). Evidence is in physical A/m²;
    it is an interpolation indicator, distinct from native quadrature estimates.
    """
    from .vertical import ProfileKind, VerticalProfile, VerticalBasis, BasisRole, _real_scalar
    scale = _real_scalar(reference_current_a_per_m2, "reference_current_a_per_m2", positive=True)
    if isinstance(currents, VerticalBasis):
        if currents.role is not BasisRole.SOURCE:
            raise ValueError("radiation conversion requires the explicit SOURCE basis role")
        currents = currents.profiles
    currents = tuple(currents)
    if not currents or not all(isinstance(p, VerticalProfile) and p.kind is ProfileKind.ELECTRIC_CURRENT for p in currents):
        raise TypeError("source conversion requires nonempty electric-current profiles")
    shapes, evidence = [], []
    for current in currents:
        sampled, diagnostic = current.tabulate(points_per_interval=points_per_interval)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            pieces = tuple(SourceProfile(z, value/scale) for z, value in sampled.pieces)
        shapes.append(PiecewiseSourceProfile(pieces, provenance={
            "current": dict(current.provenance), "reference_context": dict(current.reference_context),
            "reference_current_a_per_m2": scale}))
        evidence.append(diagnostic)
    return SourceConversion(SourceBasis(shapes), scale, tuple(evidence))


from .vertical import ProfileKind, BasisRole, VerticalProfile, SampledProfile, ModeProfile, PermittivityContrast, VerticalBasis, TabulationEvidence

__all__ = ["SourceProfile", "PiecewiseSourceProfile", "SourceBasis", "QuadratureSettings", "RadiationStack",
    "RadiationBatch", "RadiationResult", "RadiationError", "BatchEvaluationError",
    "CHANNEL_ORDER", "ACCOUNTING", "ProfileKind", "BasisRole", "VerticalProfile", "SampledProfile",
    "ModeProfile", "PermittivityContrast", "VerticalBasis", "TabulationEvidence", "SourceConversion", "source_basis_from_currents"]

from .projected import (ObservationBasis, ObservationConversion, observation_basis_from_profiles,
    ObservationQuadratureSettings, GreenProjectionSettings, SpectralGreenStack,
    ProjectedGreenOperator, ProjectedGreenBatch, PairedGreenResponse, GreenProjectionFailure, GreenBatchEvaluationError)
__all__ += ["ObservationBasis", "ObservationConversion", "observation_basis_from_profiles",
    "ObservationQuadratureSettings", "GreenProjectionSettings", "SpectralGreenStack",
    "ProjectedGreenOperator", "ProjectedGreenBatch", "PairedGreenResponse", "GreenProjectionFailure", "GreenBatchEvaluationError"]

from .modal import (GuidedBetaGreen, LayerPoint, LocalAnalyticAssumption,
    AnalyticElectricDyad, ElectricGreenResidue, SimplePoleEvidence, ModalGreenFailure)

from .modal import (PhysicalResidueFactors, PhysicalResidueFactor, FactorisedElectricResidue, ResidueFactorRole)
__all__ += ["PhysicalResidueFactors", "PhysicalResidueFactor", "FactorisedElectricResidue", "ResidueFactorRole"]

from .modal import (FixedProfileAssumption, ResidueIntegralSettings, ResidueProjectionSettings,
    ProjectedResidueReference, ResidueProjectionEvidence)
__all__ += ["FixedProfileAssumption", "ResidueIntegralSettings", "ResidueProjectionSettings",
    "ProjectedResidueReference", "ResidueProjectionEvidence"]

from .modal import ResidueFactorSettings, ResidueCouplingEvidence, ProjectedResidueFactors
__all__ += ["ResidueFactorSettings", "ResidueCouplingEvidence", "ProjectedResidueFactors"]

from .remainder import (PoleSubtractionSettings, PoleSubtractedProjection, PoleSubtractedResponse)
__all__ += ["PoleSubtractionSettings", "PoleSubtractedProjection", "PoleSubtractedResponse"]
