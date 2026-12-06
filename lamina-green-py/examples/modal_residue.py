"""A physical Green pole from an independent analytic slab dispersion relation.

This example uses a0.6-micrometre epsilon4 film in vacuum at k0=2.4e6/m.
The supplied TE beta pole is independently solved, not discovered by this API.
"""
import json
import numpy as np
import lamina
import lamina_green as green

scale = 1e-4
k0 = 240./scale
beta = 390.8154005915595/scale
stack = lamina.Stack(1., [lamina.Layer(4., .006*scale)], 1.)
operator = green.GuidedBetaGreen(stack, 2*np.pi/k0, beta,
    local_assumption=green.LocalAnalyticAssumption.DECLARED_LOCALLY_ANALYTIC)
source = green.LayerPoint(0, .0039*scale)
observer = green.LayerPoint(0, .0017*scale)
residue = operator.residue(beta, source=source, observer=observer, local_count=1)
offset = complex(6e-6,8e-6)/scale
response = operator.at(beta+offset, source=source, observer=observer)
error = np.linalg.norm(offset*response.regular_m-residue.green_residue)/np.linalg.norm(residue.green_residue)
assert error < 1e-6
print(json.dumps(dict(k0_per_m=k0,beta_per_m=beta,green_residue_yy=[residue.green_residue[1,1].real,residue.green_residue[1,1].imag],
    near_pole_scaled_error=float(error),relative_boundary_defect=residue.evidence.relative_boundary_defect,
    units="G:m; Res_betaSI G:dimensionless; contact coefficient:m^2"),indent=2))
