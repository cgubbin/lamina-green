"""Prescribed current from a finite-distance SOI field; not a device-loss model."""
import json
import numpy as np
import lamina
import lamina_green as green

wavelength=1.55e-6
si,ox=lamina.Material(3.476**2),lamina.Material(1.444**2)
core=lamina.Layer(si,220e-9)
reference=lamina.enumerate_guided_modes(
    lamina.Stack(ox,[core],ox),lamina.GuidedRequest(wavelength_m=wavelength,family='TE'))
beta=float(reference.beta_rad_per_m[0].real)
stack=lamina.Stack(si,[lamina.Layer(ox,1.49e-6),core],ox)
window,_=lamina.chart_window_covering(
    stack,wavelength,((beta*.995,beta*1.005),(1e-6,5e3)),('improper','proper'))
basis=lamina.modal_basis(stack,wavelength,'TE',window,finite_distance_fields=True)
qualification=basis.modes[0].field_qualification
assert qualification['leakage_accuracy']=='not_established'

# ModeProfile remains a signed-power GuidedBasis adapter. A finite-distance
# ModalBasis uses the existing generic continuous profile without claiming
# a signed-power or resolvent normalisation.
def electric(z,side):
    return basis.profile(0,z,side=side).electric_v_per_m
field=green.VerticalProfile(
    green.ProfileKind.ELECTRIC_FIELD,electric,
    breakpoints_m=stack.interfaces_m,
    provenance={'kind':'finite_distance_mode','field_qualification':qualification},
    reference_context={'wavelength_m':wavelength,
        'parallel_wavevector_per_m':(complex(basis.beta_rad_per_m[0]),0j)})
contrast=green.PermittivityContrast([(1.49e-6,1.49e-6+220e-9,.02)])
current=contrast.polarisation_current(field,wavelength_m=wavelength)
source=green.source_basis_from_currents(
    green.VerticalBasis([current],role=green.BasisRole.SOURCE),
    reference_current_a_per_m2=1.,points_per_interval=33)
k0=2*np.pi/wavelength
coordinates=k0*np.array([[.2,.1],[.7,-.1]])
operator=green.RadiationStack(stack,wavelength,backend='scatter4',reference_planes_m=(-.5e-6,2.21e-6))
batch=operator.evaluate(coordinates,source.basis)
# Supplied planar Fourier coefficient, in A; no FFT/grid is assumed here.
qhat=np.array([1e-12+0j])
power=batch.apply(qhat).channel_power_w_m2
factorised=batch.W_per_ohm*abs(np.einsum('kcn,n->kc',batch.T_ohm_m,qhat))**2
np.testing.assert_allclose(power,factorised,rtol=1e-12,atol=0.)
assert np.isfinite(power).all() and (power>=0).all()
print(json.dumps({'field_qualification':qualification,'T_shape':list(batch.T_ohm_m.shape),
    'channel_power_w_m2':power.tolist(),
    'meaning':'Prescribed compact contrast current; spectral power density, not self-consistent device loss.'},indent=2))
