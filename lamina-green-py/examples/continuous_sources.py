"""T05 candidate: two modal references, tensor contrast and coherent radiation."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
import numpy as np
import lamina
import lamina_green as green


def run():
    wavelength = 1.55e-6
    k0 = 2*np.pi/wavelength
    start = time.perf_counter()
    stacks = [lamina.Stack(1., [(4., width)], 2.25) for width in [400e-9, 450e-9]]
    modes = [lamina.enumerate_guided_modes(s, lamina.GuidedRequest(wavelength, family="TM"), strict=True) for s in stacks]
    enumeration_seconds = time.perf_counter()-start
    start = time.perf_counter()
    fields = [green.ModeProfile(b, b.modes[0].index, origin_m=origin) for b, origin in zip(modes, [0., 20e-9])]
    field_basis = green.VerticalBasis(fields, role=green.BasisRole.REPRESENTATION)
    tensor = np.array([[.08, .03, .01], [.03, -.02, .02], [.01, .02, .04]])
    contrast = green.PermittivityContrast([(0., 160e-9, .12), (160e-9, 500e-9, tensor)])
    currents = [contrast.polarisation_current(f, wavelength_m=wavelength) for f in fields]
    source_family = green.VerticalBasis(currents, role=green.BasisRole.SOURCE)
    profile_seconds = time.perf_counter()-start
    start = time.perf_counter()
    coarse = green.source_basis_from_currents(source_family, reference_current_a_per_m2=1., points_per_interval=17)
    fine = green.source_basis_from_currents(source_family, reference_current_a_per_m2=1., points_per_interval=33)
    tabulation_seconds = time.perf_counter()-start
    assert max(e.max_absolute_midpoint_error for e in fine.tabulation_evidence) < .35*max(e.max_absolute_midpoint_error for e in coarse.tabulation_evidence)
    radiation = green.RadiationStack(stacks[0], wavelength, reference_planes_m=(-200e-9, 700e-9), backend="scatter4")
    coordinates = k0*np.array([[.25, .1], [.7, -.2], [1.2, .1]])
    controls = green.QuadratureSettings(relative_tolerance=1e-9, absolute_tolerance_v_m=1e-13, max_evaluations=50000)
    start = time.perf_counter()
    batch = radiation.evaluate(coordinates, fine.basis, settings=controls)
    projection_seconds = time.perf_counter()-start
    q = np.array([1e-12, .8e-12*np.exp(.4j)])
    coarse_power = radiation.evaluate(coordinates, coarse.basis, settings=controls).apply(q).channel_power_w_m2
    reference_power = batch.apply(q).channel_power_w_m2
    refinement = float(np.max(abs(coarse_power-reference_power))/np.max(reference_power))
    phases = np.linspace(0., 2*np.pi, 33)
    phase_power = []
    formula_error = 0.0
    a = batch.T_ohm_m[:, :, 0]*q[0]
    b = batch.T_ohm_m[:, :, 1]*abs(q[1])
    start = time.perf_counter()
    for phase in phases:
        values = batch.apply([q[0], abs(q[1])*np.exp(1j*phase)]).channel_power_w_m2
        predicted = batch.W_per_ohm*(abs(a)**2+abs(b)**2+2*np.real(a.conj()*b*np.exp(1j*phase)))
        formula_error = max(formula_error, float(np.max(abs(values-predicted))))
        phase_power.append(values)
    phase_seconds = time.perf_counter()-start
    phase_power = np.array(phase_power)
    assert formula_error < 1e-12*np.max(phase_power)
    direction = np.array([(.2+.1j)*1e-12, (-.3+.2j)*1e-12])
    gradient = batch.power_gradient_q_conjugate(q)
    h = 1e-5
    objective = lambda coefficients: float(batch.apply(coefficients).channel_power_w_m2.sum())
    finite = (objective(q+h*direction)-objective(q-h*direction))/(2*h)
    derivative = float(2*np.vdot(np.broadcast_to(direction, gradient.shape), gradient).real)
    assert abs(finite-derivative) < 1e-6*max(abs(derivative), objective(q))
    diagnostics = field_basis.l2_diagnostics(support_m=(-200e-9, 700e-9))
    z = np.linspace(-200e-9, 700e-9, 181)
    return dict(wavelength_m=wavelength,
        reference_modes=[dict(beta_rad_per_m=float(b.modes[0].beta_rad_per_m.real),
            effective_index=float(b.modes[0].beta_rad_per_m.real/k0),
            signed_power_w_per_m=f.signed_power_w_per_m(), provenance=dict(f.provenance)) for b, f in zip(modes, fields)],
        source_count=len(fine.basis), T_shape=list(batch.T_ohm_m.shape),
        profile_conversion=[asdict(e) for e in fine.tabulation_evidence],
        profile_refinement_max_change_over_power_scale=refinement,
        field_l2_diagnostic={k:v for k,v in diagnostics.items() if k not in ["gram", "normalised_gram"]},
        field_z_m=z.tolist(), electric_field_magnitudes=[abs(f.evaluate(z)).tolist() for f in fields],
        phases_rad=phases.tolist(), phase_channel_power_w_m2=phase_power.tolist(),
        interference_error_over_peak=formula_error/float(np.max(phase_power)),
        fixed_kernel_directional_derivative_w_m2=derivative,
        finite_difference_w_m2=finite,
        costs_seconds=dict(mode_enumeration=enumeration_seconds, profile_construction=profile_seconds,
            two_tabulations=tabulation_seconds, projection=projection_seconds, phase_applications=phase_seconds),
        factor_array_bytes=batch.T_ohm_m.nbytes+batch.W_per_ohm.nbytes,
        caveat="Prescribed multi-reference sources; phase powers are spectral W m2, not integrated device loss. L2 metric is not power or resolvent normalisation.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run()
    args.output.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps({key:report[key] for key in ["source_count", "T_shape", "profile_refinement_max_change_over_power_scale", "interference_error_over_peak", "costs_seconds"]}))
