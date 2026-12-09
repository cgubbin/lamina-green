"""One local fixed-profile TM remainder; synthetic dielectric slab, SI units."""
import json
import time
import numpy as np
import lamina
import lamina_green as g

beta = 304.7937680487596408599974247197857624
wavelength = 2*np.pi/240
stack = lamina.Stack(1., [lamina.Layer(4., .006)], 1.)
analytic = g.GuidedBetaGreen(stack, wavelength, beta,
    local_assumption=g.LocalAnalyticAssumption.DECLARED_LOCALLY_ANALYTIC)
chart = analytic.residue_factors(beta, local_count=1,
    reference_source=g.LayerPoint(0, .0039),
    reference_observer=g.LayerPoint(0, .0017), reference_component=(2,2))
z = np.array([.0007, .0053])
values = np.array([[0,0,1], [0,0,1]], dtype=np.complex128)
sources = g.SourceBasis([g.SourceProfile(z, values)])
observations = g.ObservationBasis((g.SampledProfile(
    g.ProfileKind.DIMENSIONLESS_VECTOR, [(z, values)]),))
# Homogeneous reference chosen before comparing values, ohm m².
length = z[-1]-z[0]
reference = 376.730313412*(240*length**3 + length/(4*240))
operator = g.PoleSubtractedProjection(g.SpectralGreenStack(stack, wavelength), chart,
    source_basis=sources, observation_basis=observations,
    pairing="sesquilinear_l2",
    fixed_profiles=g.FixedProfileAssumption.DECLARED_SPECTRALLY_FIXED,
    settings=g.PoleSubtractionSettings(radius_per_m=8,
        absolute_tolerance_ohm_m2=1e-10*reference))
rows = []
for offset in [4., 2., 1., .5]:
    started = time.perf_counter()
    result = operator.evaluate(beta+offset)
    elapsed = time.perf_counter()-started
    assert np.allclose(result.remainder_ohm_m2+result.pole_ohm_m2,
        result.direct_ohm_m2, rtol=1e-8, atol=1e-10*reference)
    rows.append(dict(offset_per_m=offset, evaluation_seconds=elapsed,
        direct_imag_ohm_m2=float(result.direct_ohm_m2[0,0].imag),
        remainder_imag_ohm_m2=float(result.remainder_ohm_m2[0,0].imag),
        cancellation_condition=float(result.cancellation_condition[0,0]),
        resolution_indicator_ohm_m2=float(result.resolution_indicator_ohm_m2[0,0])))
print(json.dumps(rows, indent=2))
