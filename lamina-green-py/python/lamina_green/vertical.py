"""Continuous vertical profile mathematics, independent of radiation channels.

Profiles are evaluations at stated reference contexts. They do not assert that a
physical basis is independent of frequency, transverse momentum or direction.
"""
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
import math

import numpy as np
from lamina import _native as _ieee_native


class ProfileKind(Enum):
    ELECTRIC_FIELD = "electric_field"       # V/m
    MAGNETIC_FIELD = "magnetic_field"       # A/m
    ELECTRIC_CURRENT = "electric_current"   # A/m²
    DIMENSIONLESS_VECTOR = "dimensionless_vector"


class BasisRole(Enum):
    REPRESENTATION = "representation"
    SOURCE = "source"
    OBSERVATION = "observation"


def _owned(value, dtype=np.complex128):
    array = np.ascontiguousarray(value, dtype=dtype)
    if not np.isfinite(array).all():
        raise ValueError("profile data must be finite")
    return np.frombuffer(array.tobytes(), dtype=dtype).reshape(array.shape)


def _positions(value):
    if np.iscomplexobj(value):
        raise ValueError("vertical coordinates must be real")
    z = _owned(value, np.float64)
    if z.ndim != 1:
        raise ValueError("vertical coordinates must have shape (M,)")
    return z


def _side(value):
    if value not in ("+z", "-z"):
        raise ValueError("side must be '+z' or '-z'")
    return value


def _real_scalar(value, name, *, positive=False):
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real")
    result = float(value)
    if not math.isfinite(result) or (positive and result <= 0):
        raise ValueError(f"{name} must be finite" + (" and positive" if positive else ""))
    return result


def _freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    if isinstance(value, np.ndarray):
        return _owned(value, value.dtype)
    return value


def _support(value):
    if value is None:
        return None
    z = _positions(value)
    if z.shape != (2,) or z[0] >= z[1] or not np.isfinite(z[1]-z[0]):
        raise ValueError("support must be two finite increasing positions")
    return float(z[0]), float(z[1])


class _Immutable:
    def __setattr__(self, name, value):
        if getattr(self, "_sealed", False):
            raise AttributeError("profile representations are immutable")
        object.__setattr__(self, name, value)


class VerticalProfile(_Immutable):
    """Complex vector profile with a batched continuous evaluator.

    evaluator(z_m, side) returns (M,3) in the quantity's SI units. Finite support
    declares zero extension with directed endpoint limits; None declares no
    compact support. The evaluator retains any additional domain restrictions.
    provenance/reference_context describe the supplied representation, not a
    power, energy or resolvent normalisation inferred by this class.
    """

    def __init__(self, kind, evaluator, *, support_m=None, breakpoints_m=(),
                 provenance=None, reference_context=None):
        self.kind = ProfileKind(kind)
        if not callable(evaluator):
            raise TypeError("evaluator must be callable")
        self.support_m = _support(support_m)
        breaks = _positions(breakpoints_m)
        if len(breaks) > 1 and np.any(np.diff(breaks) <= 0):
            raise ValueError("breakpoints must be strictly increasing")
        self.breakpoints_m = tuple(sorted(set(float(v) for v in breaks) | set(self.support_m or ())))
        self.provenance = _freeze(dict(provenance or {}))
        self.reference_context = _freeze(dict(reference_context or {}))
        self._evaluator = evaluator
        self._piecewise_linear = False
        self._sealed = True

    def evaluate(self, z_m, *, side="+z"):
        z = _positions(z_m)
        side = _side(side)
        active = np.ones(len(z), dtype=bool)
        if self.support_m is not None:
            lower, upper = self.support_m
            active = ((z > lower) | ((z == lower) & (side == "+z"))) & (
                (z < upper) | ((z == upper) & (side == "-z")))
        result = np.zeros((len(z), 3), dtype=np.complex128)
        if active.any():
            value = np.asarray(_ieee_native._with_ieee(self._evaluator, (z[active], side), None), dtype=np.complex128)
            if value.shape != (int(active.sum()), 3) or not np.isfinite(value).all():
                raise ValueError("profile evaluator must return finite (M,3) vectors")
            result[active] = value
        return _owned(result)

    def tabulate(self, *, support_m=None, points_per_interval=33):
        """Explicit linear approximation split at every declared interface.

        Evidence compares the interpolant with continuous midpoint evaluations;
        it is an indicator, not a rigorous interpolation bound.
        """
        domain = _support(support_m) if support_m is not None else self.support_m
        if domain is None:
            raise ValueError("tabulation requires an explicit finite support")
        if isinstance(points_per_interval, bool) or int(points_per_interval) != points_per_interval or points_per_interval < 2:
            raise ValueError("points_per_interval must be an integer >=2")
        lower, upper = domain
        boundaries = [lower, *(v for v in self.breakpoints_m if lower < v < upper), upper]
        pieces = []
        max_error = 0.0
        scale = 0.0
        evaluations = 0
        for a, b in zip(boundaries[:-1], boundaries[1:]):
            z = np.linspace(a, b, int(points_per_interval))
            values = self.evaluate(z, side="+z").copy()
            values[-1] = self.evaluate([b], side="-z")[0]
            midpoint = self.evaluate((z[:-1]+z[1:])/2)
            linear_midpoint = (values[:-1]+values[1:])/2
            max_error = max(max_error, float(np.max(np.abs(midpoint-linear_midpoint), initial=0.0)))
            scale = max(scale, float(np.max(np.abs(values), initial=0.0)),
                        float(np.max(np.abs(midpoint), initial=0.0)))
            evaluations += len(z)+len(midpoint)+1
            pieces.append((z, values))
        sampled = SampledProfile(self.kind, pieces, provenance=self.provenance,
                                 reference_context=self.reference_context)
        evidence = TabulationEvidence(max_error, None if scale == 0 else max_error/scale,
            int(points_per_interval), len(pieces), evaluations, domain)
        return sampled, evidence


@dataclass(frozen=True)
class TabulationEvidence:
    max_absolute_midpoint_error: float
    relative_midpoint_error: float | None
    points_per_interval: int
    intervals: int
    evaluations: int
    support_m: tuple[float, float]
    interpretation: str = "midpoint indicator in the profile's SI units; not an error bound"


class SampledProfile(VerticalProfile):
    """Explicit piecewise-linear vector profile; pieces may jump or have gaps."""

    def __init__(self, kind, pieces, *, provenance=None, reference_context=None):
        frozen = []
        for z_m, values in pieces:
            z = _positions(z_m)
            v = _owned(values)
            if len(z) < 2 or np.any(np.diff(z) <= 0) or v.shape != (len(z), 3):
                raise ValueError("a piece requires increasing knots and (M,3) values")
            if frozen and z[0] < frozen[-1][0][-1]:
                raise ValueError("pieces must be ordered and nonoverlapping")
            frozen.append((z, v))
        if not frozen:
            raise ValueError("pieces must be nonempty")
        self.pieces = tuple(frozen)
        starts = np.array([p[0][0] for p in frozen])

        def evaluate(z, side):
            indices = np.searchsorted(starts, z, side="right" if side == "+z" else "left")-1
            out = np.zeros((len(z), 3), dtype=complex)
            for index in np.unique(indices):
                if index < 0:
                    continue
                knots, value = frozen[index]
                active = (indices == index) & (z <= knots[-1])
                if side == "+z":
                    active &= z < knots[-1]
                for component in range(3):
                    out[active, component] = np.interp(z[active], knots, value[:, component])
            return out

        breaks = sorted(set(float(v) for z, _ in frozen for v in z))
        super().__init__(kind, evaluate, support_m=(breaks[0], breaks[-1]),
            breakpoints_m=breaks, provenance=provenance, reference_context=reference_context)
        object.__setattr__(self, "_piecewise_linear", True)


class ModeProfile(VerticalProfile):
    """Reuse one existing continuous guided mode, without sampling it implicitly.

    Each instance retains its own reference stack/context. Electric and magnetic
    profiles are distinct; the mode's signed-power normalisation is provenance,
    not the numerical L2 metric used by optional basis diagnostics.
    """

    def __init__(self, basis, mode_index, *, kind=ProfileKind.ELECTRIC_FIELD, origin_m=0.0):
        import lamina
        if not isinstance(basis, lamina.GuidedBasis):
            raise TypeError("ModeProfile currently adapts GuidedBasis; use VerticalProfile for other representations")
        kind = ProfileKind(kind)
        if kind not in (ProfileKind.ELECTRIC_FIELD, ProfileKind.MAGNETIC_FIELD):
            raise ValueError("a modal field profile must be electric or magnetic")
        origin = _real_scalar(origin_m, "origin_m")
        mode = next((m for m in basis.modes if m.index == mode_index), None)
        if mode is None:
            raise ValueError("mode_index is not in this basis")
        interfaces = np.asarray(basis.input.stack.interfaces_m, dtype=float)
        registered = interfaces + origin
        if len(registered) > 1 and np.any(np.diff(registered) <= 0):
            raise ValueError("registration loses vertical coordinate resolution")

        def evaluate(z, side):
            local = z-origin
            # Preserve exact native interface coordinates after registration.
            for target, source in zip(registered, interfaces):
                local[z == target] = source
            e, h = basis.field_arrays(local, modes=[mode_index], side=side)
            return e[0] if kind is ProfileKind.ELECTRIC_FIELD else h[0]

        self.mode_basis = basis
        self.mode_index = mode_index
        self.origin_m = origin
        super().__init__(kind, evaluate, breakpoints_m=registered,
            provenance={"kind": "guided_mode", "input_hash": basis.input_hash,
                "mode_index": mode_index, "normalisation": "native unit signed power (W/m)",
                "origin_m": origin},
            reference_context={"wavelength_m": basis.input.request.wavelength_m,
                "parallel_wavevector_per_m": (complex(mode.beta_rad_per_m), 0j),
                "direction": basis.input.request.direction})

    def signed_power_w_per_m(self):
        return float(self.mode_basis.field_integrals(self.mode_index, forms=["power_flux"]).values[0].sum().real)


class PermittivityContrast(_Immutable):
    """Finite ordered constant relative-permittivity tensors over vertical intervals.

    Scalars denote scalar times identity. Zero outside the listed intervals;
    gaps and jumps are explicit. This is a value profile, not a material model,
    geometry mask, fabrication schema or radiation operator.
    """

    def __init__(self, intervals):
        pieces = []
        for lower, upper, tensor in intervals:
            lower, upper = _support((lower, upper))
            array = np.asarray(tensor, dtype=complex)
            if array.ndim == 0:
                array = array*np.eye(3)
            array = _owned(array)
            if array.shape != (3, 3) or (pieces and lower < pieces[-1][1]):
                raise ValueError("contrast requires ordered nonoverlapping (3,3) tensor intervals")
            pieces.append((lower, upper, array))
        if not pieces:
            raise ValueError("contrast intervals must be nonempty")
        self.intervals = tuple(pieces)
        self.support_m = (pieces[0][0], pieces[-1][1])
        self.breakpoints_m = tuple(sorted(set(v for a, b, _ in pieces for v in (a, b))))
        self._sealed = True

    def evaluate(self, z_m, *, side="+z"):
        z = _positions(z_m)
        _side(side)
        values = np.zeros((len(z), 3, 3), dtype=complex)
        for a, b, tensor in self.intervals:
            active = ((z > a) | ((z == a) & (side == "+z"))) & ((z < b) | ((z == b) & (side == "-z")))
            values[active] = tensor
        return _owned(values)

    def polarisation_current(self, electric_field, *, wavelength_m):
        if not isinstance(electric_field, VerticalProfile) or electric_field.kind is not ProfileKind.ELECTRIC_FIELD:
            raise TypeError("polarisation current requires an electric-field profile")
        wavelength = _real_scalar(wavelength_m, "wavelength_m", positive=True)
        omega = 2*np.pi*299_792_458.0/wavelength
        epsilon0 = 1.0/(376.730313412*299_792_458.0)

        def evaluate(z, side):
            contrast = self.evaluate(z, side=side)
            active = np.any(contrast != 0, axis=(1, 2))
            value = np.zeros((len(z), 3), dtype=complex)
            if active.any():
                field = electric_field.evaluate(z[active], side=side)
                value[active] = -1j*omega*epsilon0*np.einsum("zij,zj->zi", contrast[active], field)
            return value

        result = VerticalProfile(ProfileKind.ELECTRIC_CURRENT, evaluate,
            support_m=self.support_m,
            breakpoints_m=sorted(set(self.breakpoints_m+electric_field.breakpoints_m)),
            provenance={"kind": "polarisation_current", "field": dict(electric_field.provenance),
                "definition": "-i omega epsilon0 Delta_epsilon E; A/m2"},
            reference_context={"wavelength_m": wavelength,
                "field_reference_context": dict(electric_field.reference_context)})
        object.__setattr__(result, "_piecewise_linear", electric_field._piecewise_linear)
        return result


class VerticalBasis(_Immutable):
    """Profiles and an explicit role; no implied orthogonality, pairing or dual."""

    def __init__(self, profiles, *, role=BasisRole.REPRESENTATION):
        profiles = tuple(profiles)
        if not profiles or not all(isinstance(p, VerticalProfile) for p in profiles):
            raise TypeError("a basis requires nonempty VerticalProfile objects")
        if len({p.kind for p in profiles}) != 1:
            raise ValueError("one basis cannot mix quantities with different physical units")
        self.profiles = profiles
        self.kind = profiles[0].kind
        self.role = BasisRole(role)
        self._sealed = True

    def reconstruct(self, coefficients, z_m, *, side="+z"):
        coefficients = _owned(coefficients)
        if coefficients.shape != (len(self.profiles),):
            raise ValueError("coefficients must have shape (basis_size,)")
        values = np.array([p.evaluate(z_m, side=side) for p in self.profiles])
        return _owned(np.einsum("n,nzi->zi", coefficients, values))

    def l2_diagnostics(self, *, support_m, points_per_interval=17, rank_tolerance=1e-12):
        """Windowed Hermitian L2 Gram of explicit linear interpolants.

        Sampling refinement is reported, not certified. This metric is not
        power/energy/resolvent normalisation and never constructs an inverse.
        """
        domain = _support(support_m)
        if domain is None or not math.isfinite(rank_tolerance) or not 0 < rank_tolerance < 1:
            raise ValueError("finite diagnostic window and rank tolerance in (0,1) required")
        if isinstance(points_per_interval, bool) or int(points_per_interval) != points_per_interval or points_per_interval < 2:
            raise ValueError("points_per_interval must be integer >=2")
        boundaries = sorted(set((domain[0], domain[1], *(v for p in self.profiles for v in p.breakpoints_m if domain[0] < v < domain[1]))))

        def gram(count):
            value = np.zeros((len(self.profiles), len(self.profiles)), dtype=complex)
            for lower, upper in zip(boundaries[:-1], boundaries[1:]):
                z = np.linspace(lower, upper, count)
                fields = np.array([p.evaluate(z).copy() for p in self.profiles])
                for i, profile in enumerate(self.profiles):
                    fields[i, -1] = profile.evaluate([upper], side="-z")[0]
                a, b = fields[:, :-1], fields[:, 1:]
                d = np.diff(z)/6
                value += np.einsum("s,nsc,msc->nm", d, 2*a.conj(), a)
                value += np.einsum("s,nsc,msc->nm", d, a.conj(), b)
                value += np.einsum("s,nsc,msc->nm", d, b.conj(), a)
                value += np.einsum("s,nsc,msc->nm", d, 2*b.conj(), b)
            return value

        with np.errstate(over="raise", invalid="raise", divide="raise"):
            coarse = gram(int(points_per_interval))
            matrix = gram(2*int(points_per_interval)-1)
            norms = np.sqrt(matrix.diagonal().real)
            normalised = np.zeros_like(matrix)
            mask = norms > 0
            normalised[np.ix_(mask, mask)] = matrix[np.ix_(mask, mask)]/norms[mask, None]/norms[None, mask]
            singular = np.linalg.svd(normalised, compute_uv=False)
            rank = int(np.sum(singular > rank_tolerance*(singular[0] if len(singular) else 0)))
            condition = None if rank < len(self.profiles) else float(singular[0]/singular[-1])
        return dict(gram=_owned(matrix), normalised_gram=_owned(normalised), rank=rank,
            condition_number=condition, zero_norm_indices=tuple(int(i) for i in np.flatnonzero(~mask)),
            refinement_change=float(np.linalg.norm(matrix-coarse)), rank_tolerance=rank_tolerance,
            support_m=domain, points_per_interval=2*int(points_per_interval)-1,
            gram_unit={ProfileKind.ELECTRIC_FIELD: "V^2/m", ProfileKind.MAGNETIC_FIELD: "A^2/m",
                ProfileKind.ELECTRIC_CURRENT: "A^2/m^3", ProfileKind.DIMENSIONLESS_VECTOR: "m"}[self.kind],
            metric="Hermitian L2 on declared finite window of linear interpolants; no physical normalisation or completeness claim")

    def l2_reconstruction_residual(self, target, coefficients, *, support_m, points_per_interval=17):
        """Evaluate a supplied reconstruction, without solving for coefficients.

        This is a windowed representation diagnostic, not a discrete-grid
        projection, an optimiser policy or an electromagnetic error bound.
        """
        if not isinstance(target, VerticalProfile) or target.kind is not self.kind:
            raise TypeError("target and basis must describe the same quantity")
        coefficients = _owned(coefficients)
        if coefficients.shape != (len(self.profiles),):
            raise ValueError("coefficients must have shape (basis_size,)")
        difference = VerticalProfile(self.kind,
            lambda z, side: target.evaluate(z, side=side)-self.reconstruct(coefficients, z, side=side),
            breakpoints_m=sorted(set(target.breakpoints_m).union(*(p.breakpoints_m for p in self.profiles))))
        diagnostic = VerticalBasis((target, difference)).l2_diagnostics(
            support_m=support_m, points_per_interval=points_per_interval)
        reference, residual = diagnostic["gram"].diagonal().real
        return dict(squared_l2_residual=float(residual),
            relative_l2_residual=None if reference == 0 else float(np.sqrt(residual/reference)),
            zero_reference=bool(reference == 0), gram_unit=diagnostic["gram_unit"],
            refinement_change=diagnostic["refinement_change"], support_m=diagnostic["support_m"],
            metric=diagnostic["metric"])
