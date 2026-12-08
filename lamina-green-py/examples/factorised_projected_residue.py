"""Candidate P04: measured separate-coupling construction and application.

Only N=1,2 also construct the expensive direct reference. Larger cases measure
the factorised representation alone; no unmeasured direct speedup is asserted.
"""
import json,time
import numpy as np
import lamina
import lamina_green as g

beta=304.7937680487596
start=time.perf_counter()
op=g.GuidedBetaGreen(lamina.Stack(1.,[lamina.Layer(4.,.006)],1.),2*np.pi/240,beta,
    local_assumption=g.LocalAnalyticAssumption.DECLARED_LOCALLY_ANALYTIC)
s,o=g.LayerPoint(0,.0039),g.LayerPoint(0,.0017)
seed=op.residue(beta,source=s,observer=o,local_count=1)
component=tuple(np.unravel_index(np.argmax(abs(seed.green_residue)),(3,3)))
chart=op.residue_factors(beta,reference_source=s,reference_observer=o,reference_component=component,local_count=1)
preparation=time.perf_counter()-start
z=np.array([.0007,.0053]);results=[]
for n in [1,2,4,8,16]:
    start=time.perf_counter()
    source=[];observation=[]
    for k in range(n):
        source.append(g.SourceProfile(z,np.array([[1+.02j*k,.2j,.4+.1*k],[.8,.3j+.01*k,.7]],complex)))
        observation.append(g.SampledProfile(g.ProfileKind.DIMENSIONLESS_VECTOR,
            [(z,np.array([[.2+.01*k,.3j,1.],[.4,.7j,.6+.02j*k]],complex))]))
    sources=g.SourceBasis(source);observations=g.ObservationBasis(tuple(observation))
    construction=time.perf_counter()-start
    start=time.perf_counter()
    factor=chart.project(source_basis=sources,observation_basis=observations,pairing='sesquilinear_l2',
        fixed_profiles=g.FixedProfileAssumption.DECLARED_SPECTRALLY_FIXED)
    coupling=time.perf_counter()-start
    q=(np.arange(n)+1)*(.2+.3j)
    start=time.perf_counter()
    for _ in range(1000):answer=factor.apply_current(q)
    application=(time.perf_counter()-start)/1000
    row=dict(shape=list(factor.shape),profile_construction_s=construction,coupling_construction_s=coupling,
        mean_application_s=application,coupling_storage_bytes=factor.source_couplings_m.nbytes+factor.observation_couplings_m.nbytes,
        optional_dense_storage_bytes=n*n*16,factor_evaluations=sum(e.evaluations for e in factor.source_evidence+factor.observation_evidence))
    if n<=2:
        start=time.perf_counter()
        direct=op.project_residue(beta,source_basis=sources,observation_basis=observations,pairing='sesquilinear_l2',
            fixed_profiles=g.FixedProfileAssumption.DECLARED_SPECTRALLY_FIXED,local_count=1)
        row['direct_construction_s']=time.perf_counter()-start
        row['direct_point_evaluations']=sum(e.point_evaluations for e in direct.quadrature_evidence)
        row['direct_matrix_storage_bytes']=direct.green_residue_m2.nbytes
        start=time.perf_counter()
        for _ in range(1000):direct_answer=direct.apply_current(q)
        row['direct_mean_application_s']=(time.perf_counter()-start)/1000
        np.testing.assert_allclose(factor.dense_green_residue_m2(),direct.green_residue_m2,rtol=1e-7,atol=1e-10*np.ptp(z)**2)
        np.testing.assert_allclose(answer,direct.apply_current(q),rtol=1e-7,atol=1e-10*np.ptp(z)**2*240*376.730313412*sum(abs(q)))
    results.append(row)
print(json.dumps(dict(pole_chart_preparation_s=preparation,cases=results,
    limitations='Single-host measurements; matrix/coupling arrays only, excluding profiles, evidence and native peak memory. No continuum/remainder acceleration.'),indent=2))
