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

__version__ = "0.1.0a1"
RadiationError = _native.RadiationError
BatchEvaluationError = _native.BatchEvaluationError
CHANNEL_ORDER = ("lower_TE", "lower_TM", "upper_TE", "upper_TM")
ACCOUNTING = "lower_upper_propagating_exteriors_only"

def _array(value, dtype, shape=None):
    """Immutable owned bytes backing; restoring writeability is intentionally refused."""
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
class SourceBasis:
    """Ordered source shapes; no independence, orthogonality or modal completeness assumed."""
    profiles: Sequence[SourceProfile]
    _native: object = field(init=False, repr=False)

    def __post_init__(self):
        profiles = tuple(self.profiles)
        if not profiles or not all(isinstance(p, SourceProfile) for p in profiles):
            raise ValueError("profiles must be a nonempty sequence of SourceProfile objects")
        object.__setattr__(self, "profiles", profiles)
        object.__setattr__(self, "_native", _native.NativeSourceBasis(
            [p.z_m.tobytes() for p in profiles], [p.values.tobytes() for p in profiles]))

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
        if not isinstance(stack, lamina.Stack):
            raise TypeError("stack must be an existing lamina.Stack")
        if stack.left_termination is not None or stack.right_termination is not None:
            raise RadiationError("radiation operators currently require open exterior terminations")
        if not hasattr(stack, "constitutive_tensors"):
            raise RadiationError("a compatible lamina-py sampling-bridge build is required; see the alpha compatibility manifest")
        wavelength = float(wavelength_m)
        epsilon, mu, isotropic = stack.constitutive_tensors(wavelength)
        thickness = np.asarray([layer.thickness_m for layer in stack.layers], dtype=np.float64)
        planes = tuple(float(v) for v in reference_planes_m)
        if len(planes) != 2:
            raise ValueError("reference_planes_m must contain lower and upper positions")
        backend = str(backend).lower()
        native = _native.NativeStack(wavelength, epsilon.tobytes(), mu.tobytes(),
            isotropic.tolist(), thickness.tobytes(), planes, backend)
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

__all__ = ["SourceProfile", "SourceBasis", "QuadratureSettings", "RadiationStack",
    "RadiationBatch", "RadiationResult", "RadiationError", "BatchEvaluationError",
    "CHANNEL_ORDER", "ACCOUNTING"]
