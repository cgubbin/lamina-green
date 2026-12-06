"""Public-API slab-mode -> contrast current -> factorised exterior radiation.

Install the exact released versions listed in the integration handoff. No planar
simulation grid, proprietary solver or repository import path is used here.
The planar Gaussian/carrier is an analytic prescribed-source example, not a
self-consistent device-loss calculation. Returned powers are spectral densities.
"""
import argparse
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import lamina
import lamina_green as green

WAVELENGTH_M = 1.55e-6
C_M_PER_S = 299_792_458.0
Z0_OHM = 376.730313412
EPSILON0_F_PER_M = 1.0 / (Z0_OHM * C_M_PER_S)
REFERENCE_CURRENT_A_PER_M2 = 1.0  # explicit shape/coefficient factorisation


def make_sources(modes, mode_index, knots_per_interval):
    # Generic vertical contrast intervals; no fabrication-specific semantics.
    contrast = ((0.0, 200e-9, 0.12), (200e-9, 400e-9, -0.08))
    omega = 2*np.pi*C_M_PER_S/WAVELENGTH_M
    sources = []
    current_peaks = []
    normal_field_peak = 0.0
    for lower, upper, delta_epsilon in contrast:
        z = np.linspace(lower, upper, knots_per_interval)
        e, _ = modes.field_arrays(z, modes=[mode_index], side="+z")
        electric = e[0].copy()
        # The upper endpoint belongs to this interval's -z limit. In particular,
        # do not interpolate the normal electric field across a material jump.
        e_end, _ = modes.field_arrays([upper], modes=[mode_index], side="-z")
        electric[-1] = e_end[0, 0]
        normal_field_peak = max(normal_field_peak, float(abs(electric[:, 2]).max()))
        delta_tensor = delta_epsilon*np.eye(3)
        current = -1j*omega*EPSILON0_F_PER_M*(electric @ delta_tensor.T)
        # Current is A/m²; SourceProfile is dimensionless. q(rho) therefore
        # contains REFERENCE_CURRENT_A_PER_M2 times the dimensionless envelope.
        sources.append(green.SourceProfile(z, current/REFERENCE_CURRENT_A_PER_M2))
        current_peaks.append(float(np.linalg.norm(current, axis=1).max()))
    return green.SourceBasis(sources), current_peaks, normal_field_peak


def run():
    stack = lamina.Stack(1.0, [(4.0, 400e-9)], 2.25)
    modes = lamina.enumerate_guided_modes(
        stack, lamina.GuidedRequest(WAVELENGTH_M, family="TM"), strict=True,
    )
    mode = max(modes.modes, key=lambda m: m.beta_rad_per_m.real)
    flux = modes.field_integrals(mode.index, forms=["power_flux"])
    signed_power = float(flux.values[0].sum().real)
    assert abs(signed_power-1.0) < 1e-8
    k0 = 2*np.pi/WAVELENGTH_M
    coordinates = k0*np.array([[0.0, 0.0], [.3, .2], [.8, -.1], [1.2, .15]])
    radiation = green.RadiationStack(
        stack, WAVELENGTH_M, backend="scatter4",
        reference_planes_m=(-200e-9, 600e-9),
    )
    # Fourier transform of exp(-(x²+y²)/(2 sigma²)) exp(i beta x).
    # This includes a finite travelling-source window. It must not be interpreted
    # as loss of an infinite ideal straight guide.
    sigma_m = 350e-9
    shifted_k = coordinates - np.array([mode.beta_rad_per_m.real, 0.0])
    envelope_hat_m2 = 2*np.pi*sigma_m**2*np.exp(-.5*sigma_m**2*np.sum(shifted_k**2, axis=1))
    q_hat_a = REFERENCE_CURRENT_A_PER_M2*envelope_hat_m2[:, None]*np.ones((1, 2))
    controls = green.QuadratureSettings(
        relative_tolerance=1e-9, absolute_tolerance_v_m=1e-14, max_evaluations=10000,
    )
    refinements = []
    for knots in [17, 33, 65]:
        sources, peaks, normal_peak = make_sources(modes, mode.index, knots)
        batch = radiation.evaluate(coordinates, sources, settings=controls)
        result = batch.apply(q_hat_a)
        native = result.channel_power_w_m2
        factored = batch.W_per_ohm*abs(np.einsum("kcn,kn->kc", batch.T_ohm_m, q_hat_a))**2
        np.testing.assert_allclose(native, factored, rtol=1e-12, atol=0.0)
        assert normal_peak > 0.0
        refinements.append(dict(knots_per_interval=knots, channel_power_w_m2=native.tolist()))
    totals = np.array([case["channel_power_w_m2"] for case in refinements])
    changes = np.max(abs(np.diff(totals, axis=0)), axis=(1, 2))
    assert changes[1] < changes[0]
    return dict(
        packages={name: importlib.metadata.version(name) for name in ["lamina-py", "lamina-green", "numpy"]},
        wavelength_m=WAVELENGTH_M, beta_rad_per_m=mode.beta_rad_per_m.real,
        effective_index=mode.beta_rad_per_m.real/k0, mode_signed_power_w_per_m=signed_power,
        mode_completeness=modes.completeness, mode_count=modes.found,
        normal_electric_field_peak_v_per_m=normal_peak, current_peaks_a_per_m2=peaks,
        reference_current_a_per_m2=REFERENCE_CURRENT_A_PER_M2,
        k_parallel_per_m=coordinates.tolist(), T_shape=list(batch.T_ohm_m.shape),
        q_shape=list(q_hat_a.shape), array_dtype=str(batch.T_ohm_m.dtype),
        channel_order=["lower_TE", "lower_TM", "upper_TE", "upper_TM"],
        channel_power_w_m2=result.channel_power_w_m2.tolist(),
        lower_power_w_m2=result.lower_power_w_m2.tolist(), upper_power_w_m2=result.upper_power_w_m2.tolist(),
        propagating=batch.propagating.tolist(), refinements=refinements,
        source_refinement_max_changes_w_m2=changes.tolist(),
        conventions={"time": "exp(-i omega t)", "planar_forward": "exp(-i k.rho)",
            "inverse_measure": "d2k/(2pi)^2", "current": "-i omega epsilon0 Delta_epsilon E",
            "mode_fields": "unit forward power 1 W/m", "shape": "dimensionless", "q_hat": "A",
            "returned_power": "W m2; caller supplies spectral integration weights"},
        friction=["Explicit current-density scale converts physical current profiles to dimensionless source shapes.",
            "Separate interval profiles and directed modal limits prevent interpolation across field/contrast jumps.",
            "No production contrast-product helper is assumed in this released-API example."],
        limitation="Prescribed approximate source with a finite travelling Gaussian window; not device loss or self-consistent back-action.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run()
    encoded = json.dumps(report, indent=2)+"\n"
    if args.output:
        args.output.write_text(encoded)
    else:
        print(encoded, end="")
