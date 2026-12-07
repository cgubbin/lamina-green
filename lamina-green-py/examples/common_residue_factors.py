"""Common physical point factors; candidate P01 API, not projected residues."""
import json
import numpy as np
import lamina
import lamina_green as green

beta = 390.8154005915595
op = green.GuidedBetaGreen(lamina.Stack(1.,[lamina.Layer(4.,.006)],1.),2*np.pi/240.,beta,
    local_assumption=green.LocalAnalyticAssumption.DECLARED_LOCALLY_ANALYTIC)
f = op.residue_factors(beta, reference_source=green.LayerPoint(0,.0039),
    reference_observer=green.LayerPoint(0,.0017), reference_component=(1,1), local_count=1)
s,o = green.LayerPoint(0,.0025),green.LayerPoint(0,.0045)
u,v = f.observation(o),f.source(s)
direct = op.residue(beta,source=s,observer=o,local_count=1)
error = np.linalg.norm(np.outer(u.values,v.values)-direct.green_residue)
assert error < 1e-10
print(json.dumps(dict(beta_per_m=beta,relative_pivot=f.relative_pivot,
    state_pivot_margin=f.state_pivot_margin,rank_one_defect=f.rank_one_defect,
    reconstruction_absolute_error=float(error),factor_units='dimensionless',
    coordinate='signed beta=kx at fixed real frequency and ky=0',
    contact='excluded from isolated residue; retained in full direct Green'),indent=2))
