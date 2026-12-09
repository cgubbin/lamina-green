"""Reference pole subtraction on real signed beta, ky=0; no modal summation."""
from dataclasses import dataclass, field
import numpy as np
from . import SourceBasis
from .modal import PhysicalResidueFactors, FixedProfileAssumption, ResidueFactorSettings
from .projected import SpectralGreenStack, ObservationBasis, GreenProjectionSettings
from .vertical import _real_scalar

@dataclass(frozen=True)
class PoleSubtractionSettings:
    """Choose the SI absolute budget from a physical reference before comparing.

    radius_per_m excludes other poles/thresholds by caller premise. Centre
    uncertainty supplements the measured Newton correction and roundoff floor.
    Resolution indicators are diagnostics, not rigorous error bounds.
    """
    radius_per_m: float
    absolute_tolerance_ohm_m2: float
    relative_tolerance: float = 1e-6
    centre_uncertainty_per_m: float = 0.0

    def __post_init__(self):
        for name in ("radius_per_m", "absolute_tolerance_ohm_m2", "relative_tolerance", "centre_uncertainty_per_m"):
            value = _real_scalar(getattr(self, name), name)
            if value < 0 or (name != "centre_uncertainty_per_m" and value == 0):
                raise ValueError("positive budgets/radius and nonnegative centre uncertainty required")
            object.__setattr__(self, name, value)

@dataclass(frozen=True, eq=False)
class PoleSubtractedResponse:
    """Readonly (M,N) complex128 current-response arrays, in ohm m²."""
    beta_per_m: float
    direct_ohm_m2: np.ndarray
    pole_ohm_m2: np.ndarray
    remainder_ohm_m2: np.ndarray
    cancellation_condition: np.ndarray
    resolution_indicator_ohm_m2: np.ndarray
    offset_per_m: float
    centre_uncertainty_per_m: float
    newton_correction_per_m: complex
    direct_quadrature_evidence: tuple

    def apply_remainder(self, q_fourier_a):
        """Coherent source coefficients (N,) A -> paired electric response (M,) V m²."""
        q = np.asarray(q_fourier_a, dtype=np.complex128)
        if q.shape != (self.remainder_ohm_m2.shape[1],) or not np.all(np.isfinite(q)):
            raise ValueError("finite coefficients matching the source count required")
        with np.errstate(over="raise", invalid="raise"):
            result = self.remainder_ohm_m2 @ q
        if not np.all(np.isfinite(result)):
            raise ValueError("nonfinite remainder response")
        return result

@dataclass(frozen=True, eq=False, init=False)
class PoleSubtractedProjection:
    """Bind one qualified real simple pole to the identical fixed direct profiles.

    Full frequency/geometry/material compatibility is checked natively. The
    proper evanescent sheet is retained. D08 is evaluated afresh: this reference
    wrapper does not accelerate the non-pole response or provide a finite part
    at the pole. Complex evaluation and beta-dependent profiles are unsupported.
    """
    shape: tuple
    beta_per_m: float
    stack: SpectralGreenStack
    chart: PhysicalResidueFactors
    source_basis: SourceBasis
    observation_basis: ObservationBasis
    factor_settings: ResidueFactorSettings
    settings: PoleSubtractionSettings
    _native: object = field(repr=False)

    def __init__(self, stack, factors, *, source_basis, observation_basis, pairing,
                 fixed_profiles, settings, factor_settings=None):
        if not isinstance(stack, SpectralGreenStack) or not isinstance(factors, PhysicalResidueFactors):
            raise TypeError("SpectralGreenStack and qualified PhysicalResidueFactors required")
        if not isinstance(source_basis, SourceBasis) or not isinstance(observation_basis, ObservationBasis):
            raise TypeError("distinct SourceBasis and ObservationBasis required")
        if pairing != "sesquilinear_l2":
            raise ValueError("explicit sesquilinear_l2 pairing required")
        if fixed_profiles is not FixedProfileAssumption.DECLARED_SPECTRALLY_FIXED:
            raise ValueError("explicit fixed-profile premise required")
        if not isinstance(settings, PoleSubtractionSettings):
            raise TypeError("PoleSubtractionSettings required")
        controls = ResidueFactorSettings() if factor_settings is None else factor_settings
        if not isinstance(controls, ResidueFactorSettings):
            raise TypeError("ResidueFactorSettings required")
        native = factors._native.pole_subtracted(stack._native, source_basis._native,
            observation_basis._native, controls.source._tuple(), controls.observation._tuple(),
            (settings.relative_tolerance, settings.absolute_tolerance_ohm_m2,
             settings.centre_uncertainty_per_m, settings.radius_per_m), True)
        object.__setattr__(self, "shape", (len(observation_basis), len(source_basis)))
        object.__setattr__(self, "beta_per_m", float(factors.beta_per_m.real))
        object.__setattr__(self, "settings", settings)
        for name, value in (("stack",stack),("chart",factors),("source_basis",source_basis),("observation_basis",observation_basis),("factor_settings",controls)):
            object.__setattr__(self, name, value)
        object.__setattr__(self, "_native", native)

    def evaluate(self, beta_per_m, *, settings=None):
        """One real coordinate with independent source and observation quadrature."""
        beta = _real_scalar(beta_per_m, "beta_per_m")
        controls = GreenProjectionSettings() if settings is None else settings
        if not isinstance(controls, GreenProjectionSettings):
            raise TypeError("GreenProjectionSettings required")
        d,p,r,c,e,centre,quad = self._native.evaluate(beta, controls.source._tuple(),
            controls.observation._tuple(), controls.max_source_evaluations_per_pair)
        matrix = lambda data: np.frombuffer(data, dtype=np.complex128).reshape(self.shape)
        real = lambda data: np.frombuffer(data, dtype=np.float64).reshape(self.shape)
        return PoleSubtractedResponse(beta, matrix(d), matrix(p), matrix(r), real(c), real(e),
            centre[0], centre[1], complex(*centre[2]), tuple(tuple(row) for row in quad))
