"""Candidate P03: continuous weak residue; not a radiation-power operator."""
import json,time
import numpy as np
import lamina
import lamina_green as green

beta=304.7937680487596
z=np.array([.0007,.0053])
start=time.perf_counter()
sources=green.SourceBasis([
    green.SourceProfile(z,np.array([[1.,.2j,.4],[.8,.3j,.7]],complex)),
    green.SourceProfile(z,np.array([[.2,.7j,1.],[.4,.5j,.9]],complex)),
])
observations=green.ObservationBasis((green.SampledProfile(
    green.ProfileKind.DIMENSIONLESS_VECTOR,[(z,np.array([[1.,.2,.3j],[.4,.6,.7j]],complex))]),))
stack=lamina.Stack(1.,[lamina.Layer(4.,.006)],1.)
context=green.GuidedBetaGreen(stack,2*np.pi/240,beta,
    local_assumption=green.LocalAnalyticAssumption.DECLARED_LOCALLY_ANALYTIC)
construction=time.perf_counter()-start
start=time.perf_counter()
r=context.project_residue(beta,source_basis=sources,observation_basis=observations,
    pairing='sesquilinear_l2',fixed_profiles=green.FixedProfileAssumption.DECLARED_SPECTRALLY_FIXED,
    local_count=1)
integration=time.perf_counter()-start
q=np.array([.2+.3j,-.4+.1j])
start=time.perf_counter()
for _ in range(1000):response=r.apply_current(q)
application=(time.perf_counter()-start)/1000
print(json.dumps(dict(shape=list(r.green_residue_m2.shape),matrix_storage_bytes=r.green_residue_m2.nbytes,
    profile_and_context_construction_s=construction,integration_s=integration,
    mean_cached_application_s=application,point_calls=[e.point_evaluations for e in r.quadrature_evidence],
    weak_current_residue_v_m=np.stack([response.real,response.imag],axis=-1).tolist(),
    meaning='Fixed-profile isolated guided-beta residue; no contact, continuum or complete Green claim.'),indent=2))
