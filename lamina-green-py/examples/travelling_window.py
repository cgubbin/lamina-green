"""Finite travelling-source windows: radiation broadening, not straight-guide loss.

Isotropic rotational covariance reduces expensive vertical projections to radial
coordinates. It is checked against direct arbitrary-angle calculations; this
example-only factorisation must not be applied to an anisotropic background.
All planar quadrature is example infrastructure, not a Lamina simulation grid.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import lamina
import lamina_green as green

WAVELENGTH = 1.55e-6
K0 = 2*np.pi/WAVELENGTH
WIDTH_Y = 350e-9
LENGTHS = 1e-6*np.array([.3, .5, 1., 2., 4., 8., 16.])


def angular_amplitudes(t, phi):
    out = np.empty((len(t), len(phi), 4), dtype=complex)
    for te, tm in [(0, 1), (2, 3)]:
        out[:, :, te] = -np.sin(phi)[None, :]*t[:, te, 1, None]
        out[:, :, tm] = np.cos(phi)[None, :]*t[:, tm, 0, None]+t[:, tm, 2, None]
    return out


def radial_rule(order):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    theta = (nodes+1)*np.pi/4
    dtheta = weights*np.pi/4
    q, measure = [], []
    for upper_only in [False, True]:
        scale = (1.5**2-1)*K0**2 if upper_only else K0**2
        radius = np.sqrt(K0**2+scale*np.sin(theta)**2) if upper_only else K0*np.sin(theta)
        q.extend(radius)
        measure.extend(scale*np.sin(theta)*np.cos(theta)*dtheta)
    return np.array(q), np.array(measure)


def run():
    start = time.perf_counter()
    stack = lamina.Stack(1., [(4., 400e-9)], 2.25)
    modes = lamina.enumerate_guided_modes(stack, lamina.GuidedRequest(WAVELENGTH, family="TM"), strict=True)
    mode = modes.modes[0]
    beta = float(mode.beta_rad_per_m.real)
    assert beta > 1.5*K0
    field = green.ModeProfile(modes, mode.index)
    current = green.PermittivityContrast([(0., 400e-9, .1)]).polarisation_current(field, wavelength_m=WAVELENGTH)

    def component_profile(index):
        def evaluate(z, side):
            j = current.evaluate(z, side=side)
            result = np.zeros_like(j)
            result[:, index] = j[:, 0 if index < 2 else 2]
            return result
        return green.VerticalProfile(green.ProfileKind.ELECTRIC_CURRENT, evaluate,
            support_m=current.support_m, breakpoints_m=current.breakpoints_m,
            provenance={"representation": "Cartesian component probe", "parent": dict(current.provenance)})

    components = green.source_basis_from_currents([component_profile(i) for i in range(3)],
        reference_current_a_per_m2=1., points_per_interval=33)
    whole = green.source_basis_from_currents([current], reference_current_a_per_m2=1., points_per_interval=33)
    radiation = green.RadiationStack(stack, WAVELENGTH, reference_planes_m=(-200e-9, 600e-9), backend="scatter2")
    controls = green.QuadratureSettings(relative_tolerance=1e-9, absolute_tolerance_v_m=1e-13, max_evaluations=20000)
    preparation_seconds = time.perf_counter()-start
    radii = K0*np.array([.35, 1.2])
    proof_phis = np.array([.37, 1.1])
    q_proof = np.repeat(radii, 2)
    phi_proof = np.tile(proof_phis, 2)
    direct = radiation.evaluate(np.stack([q_proof*np.cos(phi_proof), q_proof*np.sin(phi_proof)], axis=1), whole.basis, settings=controls)
    axial = radiation.evaluate(np.stack([q_proof, np.zeros_like(q_proof)], axis=1), components.basis, settings=controls)
    predicted = np.array([angular_amplitudes(axial.T_ohm_m[i:i+1], [phi_proof[i]])[0, 0] for i in range(4)])
    covariance_error = float(np.max(abs(predicted-direct.T_ohm_m[:, :, 0]))/np.max(abs(direct.T_ohm_m)))
    assert covariance_error < 1e-8
    fourier_checks = {}
    test_coordinates = K0*np.array([[1.45, .05], [1.49, .01], [1.499, 0.]])
    for count in [48, 96, 192]:
        nodes, weights = np.polynomial.legendre.leggauss(count)
        scaled_errors = []
        for length in LENGTHS:
            x, y = nodes*8*length, nodes*8*WIDTH_Y
            fx = np.exp(-1j*(test_coordinates[:, 0, None]-beta)*x) @ (weights*8*length*np.exp(-.5*(x/length)**2))
            fy = np.exp(-1j*test_coordinates[:, 1, None]*y) @ (weights*8*WIDTH_Y*np.exp(-.5*(y/WIDTH_Y)**2))
            scale = 2*np.pi*length*WIDTH_Y
            exact = scale*np.exp(-.5*(length**2*(test_coordinates[:, 0]-beta)**2+WIDTH_Y**2*test_coordinates[:, 1]**2))
            scaled_errors.append(float(np.max(abs(fx*fy-exact))/scale))
        fourier_checks[str(count)] = max(scaled_errors)
    assert fourier_checks["96"] < 1e-9 and fourier_checks["192"] < 1e-9
    cases = []
    for order in [16, 32, 64]:
        begin = time.perf_counter()
        q, radial_measure = radial_rule(order)
        nodes, weights = np.polynomial.legendre.leggauss(2*order)
        phi = (nodes+1)*np.pi/2
        # Reflection about ky=0 is exact for this x/z source and isotropic stack.
        angular_measure = weights*np.pi  # twice the integral from 0 to pi
        batch = radiation.evaluate(np.stack([q, np.zeros_like(q)], axis=1), components.basis, settings=controls)
        amplitudes = angular_amplitudes(batch.T_ohm_m, phi)
        response = batch.W_per_ohm[:, None, :]*abs(amplitudes)**2
        kx = q[:, None]*np.cos(phi)[None, :]
        ky = q[:, None]*np.sin(phi)[None, :]
        powers = []
        for length in LENGTHS:
            # qhat is A: reference density 1 A/m² times Gaussian transform m².
            spectrum = 2*np.pi*length*WIDTH_Y*np.exp(-.5*(length**2*(kx-beta)**2+WIDTH_Y**2*ky**2))
            power = np.einsum("q,p,qpc,qp->c", radial_measure, angular_measure,
                response, abs(spectrum)**2)/(2*np.pi)**2
            powers.append(power)
        cases.append(dict(radial_order=order, angular_order=2*order,
            channel_power_w=np.array(powers).tolist(), seconds=time.perf_counter()-begin,
            native_coordinate_count=len(q), factor_bytes=batch.T_ohm_m.nbytes+batch.W_per_ohm.nbytes))
    values = np.array([c["channel_power_w"] for c in cases])
    scale = float(values[-1].sum(axis=1).max())
    convergence = float(np.max(abs(values[-1]-values[-2]))/scale)
    assert convergence < 1e-5
    assert float(values[-1, -1].sum()) < 1e-8*scale
    return dict(wavelength_m=WAVELENGTH, beta_rad_per_m=beta, max_light_line_per_m=1.5*K0,
        lengths_x_m=LENGTHS.tolist(), width_y_m=WIDTH_Y, cases=cases,
        rotational_covariance_scaled_error=covariance_error,
        numerical_fourier_errors_over_transform_scale=fourier_checks,
        refinement_change_over_peak=convergence, peak_power_scale_w=scale,
        preparation_seconds=preparation_seconds,
        convention="exp(-i omega t); forward exp(-i k.rho); power integral d2k/(2pi)^2; peak phasors",
        caveat="Prescribed finite travelling source, not intrinsic guide loss. Large-window powers tend to zero because its carrier is outside both exterior light cones. No guided/work/absorption accounting; no self-consistent feedback. Tiny-power errors are scaled by the peak, not divided by a nearly zero tail.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run()
    args.output.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps({k:report[k] for k in ["rotational_covariance_scaled_error", "refinement_change_over_peak", "peak_power_scale_w", "preparation_seconds"]}))
