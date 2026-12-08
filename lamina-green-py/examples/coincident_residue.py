"""Candidate P02: regular interior modal coefficient, not coincident full Green."""
import json
import numpy as np
import lamina
import lamina_green as green

scale=1e5
k0=240.*scale
beta=304.7937680487596*scale
stack=lamina.Stack(1.,[lamina.Layer(4.,.006/scale)],1.)
context=green.GuidedBetaGreen(stack,2*np.pi/k0,beta,
    local_assumption=green.LocalAnalyticAssumption.DECLARED_LOCALLY_ANALYTIC)
point=green.LayerPoint(0,.0039/scale)
residue=context.coincident_residue(beta,point=point,local_count=1)
source,observer=green.LayerPoint(0,.0025/scale),green.LayerPoint(0,.0017/scale)
reference=context.residue(beta,source=source,observer=observer,local_count=1)
component=tuple(np.unravel_index(np.argmax(abs(reference.green_residue)),(3,3)))
factors=context.residue_factors(beta,reference_source=source,reference_observer=observer,
    reference_component=component,local_count=1)
product=factors.coincident_residue(point)
np.testing.assert_allclose(product.green_residue,residue.green_residue,rtol=1e-8,atol=1e-10)
np.testing.assert_allclose(residue.current_response_residue_ohm_per_m,
    1j*k0*376.730313412*residue.green_residue,rtol=1e-13,atol=1e-8)
try:
    context.at(beta+1j,source=point,observer=point)
except green.ModalGreenFailure as error:
    assert error.kind == 'source_response'
    assert 'coincident source/observation' in str(error)
else:
    raise AssertionError('off-pole coincidence must remain unsupported')
pairs=lambda a:np.stack([a.real,a.imag],axis=-1).tolist()
print(json.dumps({'wavelength_m':2*np.pi/k0,'beta_per_m':beta,'point_depth_m':point.depth_m,
    'green_residue_dimensionless':pairs(residue.green_residue),
    'current_response_residue_ohm_per_m':pairs(residue.current_response_residue_ohm_per_m),
    'meaning':'Unique regular modal residue; analytic contact has zero beta residue but remains in the complete Green distribution.'},indent=2))
