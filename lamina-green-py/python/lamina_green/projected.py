"""Continuous electric Green weak projection; no modal discovery is required."""
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from . import _native, SourceProfile, PiecewiseSourceProfile, SourceBasis, QuadratureSettings, _array, _prepared_snapshot
from .vertical import ProfileKind, BasisRole, VerticalProfile, SampledProfile, VerticalBasis, _real_scalar

GreenProjectionFailure = _native.GreenProjectionFailure
GreenBatchEvaluationError = _native.GreenBatchEvaluationError


@dataclass(frozen=True, eq=False)
class ObservationBasis:
    """Explicit dimensionless sampled observation weights, independent of sources.

    Use observation_basis_from_profiles for continuous/physical electric profiles.
    No Gram inverse, dual construction or physical normalisation is inferred.
    """
    profiles: tuple
    _native: object = field(init=False, repr=False)
    role: BasisRole = field(default=BasisRole.OBSERVATION, init=False)

    def __post_init__(self):
        profiles = self.profiles
        if isinstance(profiles, VerticalBasis):
            if profiles.role is not BasisRole.OBSERVATION:
                raise ValueError("observation weights require the OBSERVATION role")
            profiles = profiles.profiles
        profiles = tuple(profiles)
        if not profiles or not all(isinstance(p, SampledProfile) and p.kind is ProfileKind.DIMENSIONLESS_VECTOR for p in profiles):
            raise TypeError("observation weights must be dimensionless SampledProfile objects")
        # Numeric wire storage reuses existing interpolation; public roles stay distinct.
        numeric = SourceBasis([PiecewiseSourceProfile([SourceProfile(z, v) for z, v in p.pieces],
            provenance=p.provenance) for p in profiles])
        object.__setattr__(self, "profiles", profiles)
        object.__setattr__(self, "_native", numeric._native)

    def __len__(self):
        return len(self.profiles)


@dataclass(frozen=True)
class ObservationConversion:
    basis: ObservationBasis
    reference_field_v_per_m: float | None
    tabulation_evidence: tuple


def observation_basis_from_profiles(profiles, *, reference_field_v_per_m=None, points_per_interval=33):
    """Explicitly tabulate observation weights, preserving interface limits.

    Electric profiles require an explicit V/m reference scale. Dimensionless
    profiles require no field scale. Other quantities/pairings are unsupported.
    """
    if isinstance(profiles, VerticalBasis):
        if profiles.role is not BasisRole.OBSERVATION:
            raise ValueError("profile collection requires the OBSERVATION role")
        profiles = profiles.profiles
    profiles = tuple(profiles)
    if not profiles or not all(isinstance(p, VerticalProfile) for p in profiles):
        raise TypeError("nonempty vertical observation profiles required")
    kinds = {p.kind for p in profiles}
    if kinds == {ProfileKind.ELECTRIC_FIELD}:
        if reference_field_v_per_m is None:
            raise ValueError("electric observation profiles require reference_field_v_per_m")
        scale = _real_scalar(reference_field_v_per_m, "reference_field_v_per_m", positive=True)
        reference = scale
    elif kinds == {ProfileKind.DIMENSIONLESS_VECTOR}:
        if reference_field_v_per_m is not None:
            raise ValueError("dimensionless observations do not take an electric-field scale")
        scale, reference = 1., None
    else:
        raise TypeError("observations must all be electric fields or dimensionless vector weights")
    weights, evidence = [], []
    for profile in profiles:
        sampled, diagnostic = profile.tabulate(points_per_interval=points_per_interval)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            pieces = [(z, values/scale) for z, values in sampled.pieces]
        weights.append(SampledProfile(ProfileKind.DIMENSIONLESS_VECTOR, pieces,
            provenance={"physical_profile": dict(profile.provenance), "physical_kind": profile.kind.value,
                "reference_field_v_per_m": reference}, reference_context=profile.reference_context))
        evidence.append(diagnostic)
    return ObservationConversion(ObservationBasis(tuple(weights)), reference, tuple(evidence))


@dataclass(frozen=True)
class ObservationQuadratureSettings:
    relative_tolerance: float = 1e-7
    absolute_tolerance_ohm_m2: float = 1e-20
    max_evaluations: int = 2000
    minimum_interval_m: float = 1e-12

    def __post_init__(self):
        for name in ["relative_tolerance", "absolute_tolerance_ohm_m2", "minimum_interval_m"]:
            _real_scalar(getattr(self, name), name)
        if min(self.relative_tolerance, self.absolute_tolerance_ohm_m2) < 0 or max(self.relative_tolerance, self.absolute_tolerance_ohm_m2) == 0:
            raise ValueError("nonnegative nonzero observation tolerances required")
        if self.minimum_interval_m <= 0 or isinstance(self.max_evaluations, bool) or not isinstance(self.max_evaluations, int) or self.max_evaluations <= 0:
            raise ValueError("positive observation interval and integer budget required")

    def _tuple(self):
        return (self.relative_tolerance, self.absolute_tolerance_ohm_m2, self.max_evaluations, self.minimum_interval_m)


@dataclass(frozen=True)
class GreenProjectionSettings:
    source: QuadratureSettings = field(default_factory=QuadratureSettings)
    observation: ObservationQuadratureSettings = field(default_factory=ObservationQuadratureSettings)
    max_source_evaluations_per_pair: int = 1_000_000

    def __post_init__(self):
        if not isinstance(self.source, QuadratureSettings) or not isinstance(self.observation, ObservationQuadratureSettings):
            raise TypeError("separate source and observation quadrature settings required")
        n = self.max_source_evaluations_per_pair
        if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
            raise ValueError("positive integer shared source callback budget required")


@dataclass(frozen=True, eq=False, init=False)
class SpectralGreenStack:
    """Fixed-frequency continuous Green snapshot; no exterior power metric.

    Existing Stack sampling and backend preparation are reused. No radiation
    evaluation, reference-plane enclosure or modal solve is performed here.
    """
    wavelength_m: float
    backend: str
    _native: object = field(repr=False)

    def __init__(self, stack, wavelength_m, *, backend="scatter4"):
        # NativeStack owns a shared prepared background. Planes are unused by
        # Green projection; the constructor performs no outgoing-channel solve.
        wavelength, backend, _, native = _prepared_snapshot(stack, wavelength_m, None, backend)
        object.__setattr__(self, "wavelength_m", wavelength)
        object.__setattr__(self, "backend", backend)
        object.__setattr__(self, "_native", native)

    def project_electric(self, *, source_basis, observation_basis, pairing, settings=None):
        if not isinstance(source_basis, SourceBasis) or not isinstance(observation_basis, ObservationBasis):
            raise TypeError("distinct SourceBasis and ObservationBasis required")
        if pairing != "sesquilinear_l2":
            raise ValueError("initial electric projection requires explicit sesquilinear_l2 pairing")
        controls = GreenProjectionSettings() if settings is None else settings
        if not isinstance(controls, GreenProjectionSettings):
            raise TypeError("settings must be GreenProjectionSettings")
        return ProjectedGreenOperator(self, source_basis, observation_basis, controls)


@dataclass(frozen=True, eq=False)
class ProjectedGreenOperator:
    stack: SpectralGreenStack
    source_basis: SourceBasis
    observation_basis: ObservationBasis
    settings: GreenProjectionSettings
    pairing: str = field(default="sesquilinear_l2", init=False)

    def apply(self, k_parallel_per_m, q_fourier_a):
        """Coefficient-specific O(KM) response storage; performs new field solves.

        Unlike evaluate().apply(), this does not assemble an M-by-N weak matrix.
        Its estimates are for the coherent supplied current, not per-unit columns.
        """
        coordinates = _array(k_parallel_per_m, np.float64)
        if coordinates.ndim != 2 or coordinates.shape[1] != 2:
            raise ValueError("k_parallel_per_m must have shape (K,2)")
        k, m, n = len(coordinates), len(self.observation_basis), len(self.source_basis)
        q = np.asarray(q_fourier_a, dtype=np.complex128)
        if q.shape == (n,):
            q = np.broadcast_to(q, (k,n))
        if q.shape != (k,n):
            raise ValueError("source coefficients must have shape (K,N) or (N,)")
        value, estimates, counts, flags = self.stack._native.apply_electric(coordinates.tobytes(),
            self.source_basis._native, self.observation_basis._native, np.ascontiguousarray(q).tobytes(),
            self.settings.source._tuple(), self.settings.observation._tuple(), self.settings.max_source_evaluations_per_pair)
        return PairedGreenResponse(np.frombuffer(value,dtype=np.complex128).reshape(k,m),
            np.frombuffer(estimates,dtype=np.float64).reshape(k,m,3),
            np.frombuffer(counts,dtype=np.uint64).reshape(k,m,3),
            np.frombuffer(flags,dtype=np.bool_).reshape(k,m), coordinates)

    def evaluate(self, k_parallel_per_m):
        coordinates = _array(k_parallel_per_m, np.float64)
        if coordinates.ndim != 2 or coordinates.shape[1] != 2:
            raise ValueError("k_parallel_per_m must have shape (K,2)")
        native = self.stack._native.project_electric(coordinates.tobytes(), self.source_basis._native,
            self.observation_basis._native, self.settings.source._tuple(), self.settings.observation._tuple(),
            self.settings.max_source_evaluations_per_pair)
        return ProjectedGreenBatch(native, coordinates)


@dataclass(frozen=True, eq=False, init=False)
class ProjectedGreenBatch:
    """Weak electric response. Dense matrix exports are explicit lazy copies.

    Matrix shape is (K,M,N). apply returns paired response (K,M) in V m²,
    not point field values. The local contact term is included once. Neither
    Hermiticity nor positivity is imposed on these general Green matrices.
    """
    _native: object = field(repr=False)
    k_parallel_per_m: np.ndarray
    shape: tuple
    quadrature_evidence: np.ndarray
    evaluation_counts: np.ndarray
    attenuation_underflow_possible: np.ndarray
    pairing: str = field(default="sesquilinear_l2", init=False)
    contact_accounting: str = field(default="included_once_in_profile_response", init=False)
    minimum_matching_margin: object = field(default=None, init=False)

    def __init__(self, native, coordinates):
        shape = native.shape()
        object.__setattr__(self, "_native", native)
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "k_parallel_per_m", coordinates)
        object.__setattr__(self, "quadrature_evidence", np.frombuffer(native.evidence_bytes(), dtype=np.float64).reshape(*shape, 3))
        object.__setattr__(self, "evaluation_counts", np.frombuffer(native.count_bytes(), dtype=np.uint64).reshape(*shape, 3))
        object.__setattr__(self, "attenuation_underflow_possible", np.frombuffer(native.underflow_bytes(), dtype=np.bool_).reshape(shape))

    @cached_property
    def current_response_ohm_m2(self):
        return np.frombuffer(self._native.current_bytes(), dtype=np.complex128).reshape(self.shape)

    @cached_property
    def green_matrix_m3(self):
        return np.frombuffer(self._native.green_bytes(), dtype=np.complex128).reshape(self.shape)

    def apply(self, q_fourier_a):
        k, m, n = self.shape
        q = np.asarray(q_fourier_a, dtype=np.complex128)
        if q.shape == (n,):
            q = np.broadcast_to(q, (k, n))
        if q.shape != (k, n):
            raise ValueError("source coefficients must have shape (K,N) or (N,)")
        return np.frombuffer(self._native.apply(np.ascontiguousarray(q).tobytes()), dtype=np.complex128).reshape(k, m)


@dataclass(frozen=True, eq=False)
class PairedGreenResponse:
    """Coherent paired E in V m² with coefficient-specific numerical evidence.

    The three estimates are outer V m², maximum inner V m and weighted inner
    V m². These differ from the per-unit-coefficient ohm units of matrix evidence.
    """
    electric_v_m2: np.ndarray
    quadrature_evidence: np.ndarray
    evaluation_counts: np.ndarray
    attenuation_underflow_possible: np.ndarray
    k_parallel_per_m: np.ndarray
