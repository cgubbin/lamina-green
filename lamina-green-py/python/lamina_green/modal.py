"""Fixed-frequency physical electric Green residues on a local guided beta sheet.

Beta is signed kx, ky=0. Coordinates and arrays use SI units.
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
    evanescent exteriors and strict finite-layer interior points. Off-pole and
    legacy residue calls require distinct points; regular coincident residues
    use the explicit coincident_residue method. Exterior roots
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
        local_count = _local_count(local_count)
        g, response, diagnostics, denominator = self._native.residue(
            _beta(beta_per_m), source._tuple(), observer._tuple(), local_count)
        evidence = SimplePoleEvidence(*diagnostics, complex(*denominator))
        return ElectricGreenResidue(complex(beta_per_m), self.k0_per_m, source, observer,
            _matrix(g), _matrix(response), evidence, local_count)


    def coincident_residue(self, beta_per_m, *, point, local_count):
        """Unique regular interior modal residue, not the complete Green distribution.

        The analytic fixed-frequency longitudinal contact has zero beta residue.
        Both directed source/observer limits agree; no epsilon averaging or
        off-pole coincident trace is implied. Existing simple-pole eligibility,
        strict finite-layer interiors and local sheet assumptions still apply.
        """
        if not isinstance(point, LayerPoint):
            raise TypeError("point must be a LayerPoint")
        count = _local_count(local_count)
        g, h, diagnostics, denominator = self._native.coincident_residue(
            _beta(beta_per_m), point._tuple(), count)
        return ElectricGreenResidue(complex(beta_per_m), self.k0_per_m,
            point, point, _matrix(g), _matrix(h),
            SimplePoleEvidence(*diagnostics, complex(*denominator)), count)

    def project_residue(self, beta_per_m, *, source_basis, observation_basis, pairing,
                        fixed_profiles, local_count=None, settings=None):
        """Direct nested quadrature of fixed profiles; no separated-factor reuse.

        Returns a weak electric beta residue in m². This is a reference
        construction, not an accelerated modal expansion or a power operator.
        """
        from .projected import ObservationBasis
        from . import SourceBasis
        if not isinstance(source_basis, SourceBasis) or not isinstance(observation_basis, ObservationBasis):
            raise TypeError("distinct SourceBasis and ObservationBasis required")
        if pairing != "sesquilinear_l2":
            raise ValueError("explicit sesquilinear_l2 pairing required")
        if fixed_profiles is not FixedProfileAssumption.DECLARED_SPECTRALLY_FIXED:
            raise ValueError("explicit fixed source and observation profiles required")
        controls = ResidueProjectionSettings() if settings is None else settings
        if not isinstance(controls, ResidueProjectionSettings):
            raise TypeError("settings must be ResidueProjectionSettings")
        count = _local_count(local_count)
        matrix, info = self._native.project_residue(_beta(beta_per_m), source_basis._native,
            observation_basis._native, count, controls.source._tuple(),
            controls.observation._tuple(), controls.max_point_evaluations_per_pair, True)
        data = np.frombuffer(matrix, dtype=np.complex128).reshape(len(observation_basis), len(source_basis))
        return ProjectedResidueReference(complex(beta_per_m), self.k0_per_m,
            source_basis, observation_basis, data, tuple(ResidueProjectionEvidence(*item) for item in info), count, self.local_assumption)

    def residue_factors(self, beta_per_m, *, reference_source, reference_observer,
                        reference_component, local_count):
        """Common physical pivot chart; component=(electric row,current column).

        No adaptive reference selection, local phase alignment or power normalisation
        is performed. Qualified coincidence uses the explicit coincident_residue method.
        """
        if not isinstance(reference_source, LayerPoint) or not isinstance(reference_observer, LayerPoint):
            raise TypeError("reference points must be LayerPoint values")
        component = tuple(reference_component)
        if len(component) != 2 or any(isinstance(v, (bool, np.bool_)) or
                not isinstance(v, (int, np.integer)) or v < 0 or v >= 3 for v in component):
            raise ValueError("reference_component must contain two integers in 0..3")
        component = tuple(map(int, component))
        count = _local_count(local_count)
        native = self._native.residue_factors(_beta(beta_per_m), reference_source._tuple(),
            reference_observer._tuple(), component, count)
        result = object.__new__(PhysicalResidueFactors)
        relative, state_margin, rank_defect = native.diagnostics()
        for name, value in dict(beta_per_m=complex(beta_per_m), k0_per_m=self.k0_per_m,
                reference_source=reference_source, reference_observer=reference_observer,
                reference_component=component, local_count=count, relative_pivot=relative,
                state_pivot_margin=state_margin, rank_one_defect=rank_defect, _native=native).items():
            object.__setattr__(result, name, value)
        return result


def _local_count(value):
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError("local_count must be a nonnegative integer or None")
    return int(value)


class ResidueFactorRole(Enum):
    SOURCE = "source"
    OBSERVATION = "observation"


@dataclass(frozen=True, eq=False)
class PhysicalResidueFactor:
    point: LayerPoint
    role: ResidueFactorRole
    values: np.ndarray
    evidence: SimplePoleEvidence


def _factor_sample(wire, point, role):
    values, diagnostics, denominator = wire
    return PhysicalResidueFactor(point, role, np.frombuffer(values, dtype=np.complex128),
        SimplePoleEvidence(*diagnostics, complex(*denominator)))


@dataclass(frozen=True, eq=False)
class FactorisedElectricResidue:
    beta_per_m: complex
    k0_per_m: float
    green_residue: np.ndarray
    current_response_residue_ohm_per_m: np.ndarray
    source: PhysicalResidueFactor
    observation: PhysicalResidueFactor


@dataclass(frozen=True, eq=False, init=False)
class PhysicalResidueFactors:
    """Fixed-pole physical R=u v^T with dimensionless factors and explicit chart.

    u=R(z,s0)[:,j]/R(o0,s0)[i,j], v=R(o0,s)[i,:]. This is an electric
    component convention, not power/L2/resolvent normalisation. Source contraction
    is linear, without conjugation. Factor sampling still costs one core pole
    operation per point. project integrates these samples separately; it does
    not accelerate point kernels or the non-pole response.
    """
    beta_per_m: complex
    k0_per_m: float
    reference_source: LayerPoint
    reference_observer: LayerPoint
    reference_component: tuple
    local_count: int
    relative_pivot: float
    state_pivot_margin: float
    rank_one_defect: float
    _native: object = field(repr=False)

    def __init__(self):
        raise TypeError("construct through GuidedBetaGreen.residue_factors")

    def project(self, *, source_basis, observation_basis, pairing, fixed_profiles, settings=None):
        """Separate fixed source/observation coupling integrals; no dense default.

        Multiple poles are a tuple of independently qualified results, e.g.
        tuple(chart.project(...) for chart in charts), not a complete modal sum.
        """
        from . import SourceBasis
        from .projected import ObservationBasis
        if not isinstance(source_basis,SourceBasis) or not isinstance(observation_basis,ObservationBasis):
            raise TypeError("distinct SourceBasis and ObservationBasis required")
        if pairing != "sesquilinear_l2":
            raise ValueError("explicit sesquilinear_l2 pairing required")
        if fixed_profiles is not FixedProfileAssumption.DECLARED_SPECTRALLY_FIXED:
            raise ValueError("explicit fixed source and observation profiles required")
        controls=ResidueFactorSettings() if settings is None else settings
        if not isinstance(controls,ResidueFactorSettings):
            raise TypeError("factor coupling settings required; both absolute tolerances are metres")
        source,observation,se,oe,anchor=self._native.project(source_basis._native,observation_basis._native,
            controls.source._tuple(),controls.observation._tuple(),True)
        return ProjectedResidueFactors(self,source_basis,observation_basis,
            np.frombuffer(source,dtype=np.complex128),np.frombuffer(observation,dtype=np.complex128),
            tuple(ResidueCouplingEvidence(*e) for e in se),tuple(ResidueCouplingEvidence(*e) for e in oe),anchor)

    def source(self, point):
        if not isinstance(point, LayerPoint):
            raise TypeError("point must be a LayerPoint")
        return _factor_sample(self._native.source(point._tuple()), point, ResidueFactorRole.SOURCE)

    def observation(self, point):
        if not isinstance(point, LayerPoint):
            raise TypeError("point must be a LayerPoint")
        return _factor_sample(self._native.observation(point._tuple()), point, ResidueFactorRole.OBSERVATION)

    def residue(self, *, source, observer):
        """Distinct-interior residue; use coincident_residue for the regular diagonal."""
        if not isinstance(source, LayerPoint) or not isinstance(observer, LayerPoint):
            raise TypeError("source and observer must be LayerPoint values")
        g, h, s, o = self._native.residue(source._tuple(), observer._tuple())
        return FactorisedElectricResidue(self.beta_per_m, self.k0_per_m, _matrix(g), _matrix(h),
            _factor_sample(s, source, ResidueFactorRole.SOURCE),
            _factor_sample(o, observer, ResidueFactorRole.OBSERVATION))


    def coincident_residue(self, point):
        """Reconstruct the qualified regular coincident interior pole coefficient."""
        if not isinstance(point, LayerPoint):
            raise TypeError("point must be a LayerPoint")
        g, h, s, o = self._native.coincident_residue(point._tuple())
        return FactorisedElectricResidue(self.beta_per_m, self.k0_per_m, _matrix(g), _matrix(h),
            _factor_sample(s, point, ResidueFactorRole.SOURCE),
            _factor_sample(o, point, ResidueFactorRole.OBSERVATION))


class FixedProfileAssumption(Enum):
    """Caller premise, not a numerical certificate of spectral independence."""
    DECLARED_SPECTRALLY_FIXED = "declared_spectrally_fixed"


@dataclass(frozen=True)
class ResidueIntegralSettings:
    """Absolute units: direct source m, direct observation m²; factor couplings m."""
    relative_tolerance: float = 1e-9
    absolute_tolerance: float = 1e-16
    max_evaluations: int = 5000
    minimum_interval_m: float = 1e-12

    def __post_init__(self):
        for value in (self.relative_tolerance, self.absolute_tolerance, self.minimum_interval_m):
            if not np.isscalar(value) or np.iscomplexobj(value) or not np.isfinite(value):
                raise ValueError("finite real quadrature controls required")
        if min(self.relative_tolerance,self.absolute_tolerance)<0 or max(self.relative_tolerance,self.absolute_tolerance)==0:
            raise ValueError("nonnegative nonzero tolerances required")
        if self.minimum_interval_m<=0 or isinstance(self.max_evaluations,bool) or not isinstance(self.max_evaluations,int) or self.max_evaluations<=0:
            raise ValueError("positive interval and integer budget required")

    def _tuple(self):
        return self.relative_tolerance,self.absolute_tolerance,self.max_evaluations,self.minimum_interval_m


@dataclass(frozen=True)
class ResidueProjectionSettings:
    source: ResidueIntegralSettings = field(default_factory=ResidueIntegralSettings)
    observation: ResidueIntegralSettings = field(default_factory=lambda: ResidueIntegralSettings(absolute_tolerance=1e-20))
    max_point_evaluations_per_pair: int = 1_000_000

    def __post_init__(self):
        if not isinstance(self.source,ResidueIntegralSettings) or not isinstance(self.observation,ResidueIntegralSettings):
            raise TypeError("separate source and observation settings required")
        n=self.max_point_evaluations_per_pair
        if isinstance(n,bool) or not isinstance(n,int) or n<=0:
            raise ValueError("positive integer point budget required")


@dataclass(frozen=True, eq=False)
class ProjectedResidueReference:
    beta_per_m: complex
    k0_per_m: float
    source_basis: object
    observation_basis: object
    green_residue_m2: np.ndarray
    quadrature_evidence: tuple
    local_count: int
    local_assumption: LocalAnalyticAssumption
    pairing: str = field(default="sesquilinear_l2",init=False)
    fixed_profiles: FixedProfileAssumption = field(default=FixedProfileAssumption.DECLARED_SPECTRALLY_FIXED,init=False)

    @property
    def current_response_residue_ohm_m(self):
        with np.errstate(over="ignore",invalid="ignore"):
            result = _array(1j*self.k0_per_m*376.730313412*self.green_residue_m2, np.complex128, self.green_residue_m2.shape)
        if not np.all(np.isfinite(result)):
            raise ModalGreenFailure("nonfinite projected current residue")
        return result

    def apply_current(self, q_fourier_a):
        q=_array(q_fourier_a,np.complex128,(self.green_residue_m2.shape[1],))
        if not np.all(np.isfinite(q)):
            raise ValueError("finite complex source coefficients required")
        result=self.current_response_residue_ohm_m @ q
        if not np.all(np.isfinite(result)):
            raise ModalGreenFailure("nonfinite projected residue application")
        return result


@dataclass(frozen=True)
class ResidueProjectionEvidence:
    observation_error_m2: float
    max_source_error_m: float
    source_error_indicator_m2: float
    observation_evaluations: int
    point_evaluations: int
    source_split_positions_m: tuple
    observation_split_positions_m: tuple
    maximum_boundary_defect: float
    minimum_transversality: float

    def __post_init__(self):
        object.__setattr__(self,"source_split_positions_m",tuple(self.source_split_positions_m))
        object.__setattr__(self,"observation_split_positions_m",tuple(self.observation_split_positions_m))


@dataclass(frozen=True)
class ResidueFactorSettings:
    """Separate source/observation coupling controls; both absolute units are m."""
    source: ResidueIntegralSettings = field(default_factory=ResidueIntegralSettings)
    observation: ResidueIntegralSettings = field(default_factory=ResidueIntegralSettings)

    def __post_init__(self):
        if not isinstance(self.source,ResidueIntegralSettings) or not isinstance(self.observation,ResidueIntegralSettings):
            raise TypeError("separate source and observation coupling settings required")


@dataclass(frozen=True)
class ResidueCouplingEvidence:
    estimated_error_m: float
    evaluations: int
    split_positions_m: tuple
    maximum_boundary_defect: float
    minimum_transversality: float

    def __post_init__(self):
        object.__setattr__(self,"split_positions_m",tuple(self.split_positions_m))


@dataclass(frozen=True,eq=False)
class ProjectedResidueFactors:
    chart: PhysicalResidueFactors
    source_basis: object
    observation_basis: object
    source_couplings_m: np.ndarray
    observation_couplings_m: np.ndarray
    source_evidence: tuple
    observation_evidence: tuple
    anchor_beta_per_m: float
    pairing: str = field(default="sesquilinear_l2",init=False)
    fixed_profiles: FixedProfileAssumption = field(default=FixedProfileAssumption.DECLARED_SPECTRALLY_FIXED,init=False)

    @property
    def beta_per_m(self):return self.chart.beta_per_m

    @property
    def k0_per_m(self):return self.chart.k0_per_m

    @property
    def shape(self):return (len(self.observation_couplings_m),len(self.source_couplings_m))

    def dense_green_residue_m2(self):
        """Explicit optional M×N allocation, square metres."""
        with np.errstate(over="ignore",invalid="ignore"):
            matrix=self.observation_couplings_m[:,None]*self.source_couplings_m[None,:]
        if not np.all(np.isfinite(matrix)):
            raise ModalGreenFailure("nonfinite dense projected residue")
        return _array(matrix,np.complex128,self.shape)

    def apply_current(self,q_fourier_a):
        """O(M+N) complex-linear application in V m, without an M×N matrix."""
        q=_array(q_fourier_a,np.complex128,(self.shape[1],))
        if not np.all(np.isfinite(q)):
            raise ValueError("finite complex source coefficients required")
        with np.errstate(over="ignore",invalid="ignore"):
            amplitude=self.source_couplings_m @ q
            result=1j*self.k0_per_m*376.730313412*self.observation_couplings_m*amplitude
        if not np.isfinite(amplitude) or not np.all(np.isfinite(result)):
            raise ModalGreenFailure("nonfinite factorised residue application")
        return result
