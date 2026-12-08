"""Separated couplings against the unchanged direct nested reference."""
from dataclasses import replace
from pathlib import Path
import json
import numpy as np
import pytest
import lamina
import lamina_green as g
from test_modal_green import context,WAVELENGTH,PREMISE
from test_projected_residue import bases,profiles,expected,S,O,Z,FIXED,project
from test_residue_factors import factors

def chart(op,beta,alternate=False):
    s,o=(.0011,.0049) if alternate else (.0039,.0017)
    return factors(op,beta,g.LayerPoint(0,s),g.LayerPoint(0,o))
def projected(f,s,o,settings=None):
    return f.project(source_basis=s,observation_basis=o,pairing='sesquilinear_l2',fixed_profiles=FIXED,settings=settings)

@pytest.mark.parametrize('backend',['scatter4','transfer4'])
@pytest.mark.parametrize('beta,tensor',[(390.8154005915595,False),(304.7937680487596,False),(449.45071613062333,True)])
def test_separated_complex_vector_couplings_against_direct_reference(beta,tensor,backend):
    op=context(beta,backend,tensor)
    s,o=bases() if backend=='scatter4' else bases(profiles(S)[:1],profiles(O)[:1])
    direct=project(op,beta,s,o);f=chart(op,beta);r=projected(f,s,o)
    np.testing.assert_allclose(r.dense_green_residue_m2(),direct.green_residue_m2,rtol=1e-7,atol=1e-10*np.ptp(Z)**2)
    if backend=='scatter4':
        if tensor:
            fixture=json.loads((Path(__file__).resolve().parents[2]/'tests/fixtures/projected_tensor.json').read_text())
            np.testing.assert_allclose(r.dense_green_residue_m2()[0,0],complex(*fixture['fine']),rtol=1e-7,atol=1e-10*np.ptp(Z)**2)
        else:
            np.testing.assert_allclose(r.dense_green_residue_m2(),expected(0 if beta>350 else 1),rtol=1e-7,atol=1e-10*np.ptp(Z)**2)
    q=np.arange(len(s))*.2+(.3-.4j)
    np.testing.assert_allclose(r.apply_current(q),direct.apply_current(q),rtol=1e-7,atol=1e-10*np.ptp(Z)**2*240*376.730313412*np.sum(abs(q)))
    assert r.shape==direct.green_residue_m2.shape and r.beta_per_m==beta
    assert r.chart is f and r.source_basis is s and r.observation_basis is o
    for array in [r.source_couplings_m,r.observation_couplings_m]:
        assert array.dtype==np.complex128 and not array.flags.writeable
    assert sum(e.evaluations for e in r.source_evidence+r.observation_evidence)<sum(e.point_evaluations for e in direct.quadrature_evidence)
    # Both coupling tolerances have units m, in contrast to direct outer m².
    for e in r.source_evidence+r.observation_evidence:
        assert e.estimated_error_m>=0 and e.minimum_transversality>0

def test_chart_changes_complex_gauge_covariance_and_redundant_basis():
    beta=449.45071613062333;op=context(beta,tensor=True);s,o=bases()
    a=projected(chart(op,beta),s,o);b=projected(chart(op,beta,True),s,o)
    np.testing.assert_allclose(a.dense_green_residue_m2(),b.dense_green_residue_m2(),rtol=1e-8,atol=1e-10*np.ptp(Z)**2)
    gamma=-.37+.81j
    changed=replace(a,source_couplings_m=a.source_couplings_m/gamma,observation_couplings_m=a.observation_couplings_m*gamma)
    np.testing.assert_allclose(a.dense_green_residue_m2(),changed.dense_green_residue_m2(),rtol=1e-13,atol=1e-20)
    beta=304.7937680487596;op=context(beta)
    A=np.array([[1+.3j,.2j],[-.2,1-.1j],[.4+.2j,.7]])
    B=np.array([[1+.2j,.3j,1+.2j],[.4,1-.3j,.4]])
    s,o=bases(np.einsum('nsj,nk->ksj',profiles(S),B),np.einsum('msj,mk->ksj',profiles(O),A))
    r=projected(chart(op,beta),s,o)
    np.testing.assert_allclose(r.dense_green_residue_m2(),A.conj().T@expected(1)@B,rtol=1e-8,atol=1e-10*np.ptp(Z)**2)
    assert np.linalg.norm(r.apply_current([1+.4j,0,-1-.4j]))<1e-10
    assert np.linalg.norm(r.dense_green_residue_m2()-A.T@expected(1)@B)>1e-8

def test_multiple_individually_qualified_poles_and_independent_controls():
    s,o=bases(profiles(S)[:1],profiles(O)[:1])
    results=tuple(projected(chart(context(beta),beta),s,o) for beta in [390.8154005915595,304.7937680487596])
    assert len(results)==2 and results[0].beta_per_m != results[1].beta_per_m
    for i,result in enumerate(results):
        np.testing.assert_allclose(result.dense_green_residue_m2()[0,0],expected(i)[0,0],rtol=1e-7,atol=1e-10*np.ptp(Z)**2)
    f=chart(context(304.7937680487596),304.7937680487596)
    controls=g.ResidueFactorSettings()
    for role in ['source','observation']:
        for tolerance in [1e-5,1e-7,1e-9]:
            settings=replace(controls,**{role:replace(getattr(controls,role),relative_tolerance=tolerance)})
            r=projected(f,s,o,settings)
            np.testing.assert_allclose(r.dense_green_residue_m2()[0,0],expected(1)[0,0],rtol=1e-7,atol=1e-10*np.ptp(Z)**2)

def test_cross_layer_directed_profiles_against_direct_and_independent_scale():
    beta=272.50016698349395
    op=g.GuidedBetaGreen(lamina.Stack(1.,[lamina.Layer(4.,.0025),lamina.Layer(2.25,.0035)],1.),
        WAVELENGTH,beta,local_assumption=PREMISE)
    pieces=[np.array([Z[0],.0025]),np.array([.0025,Z[1]])]
    src=g.PiecewiseSourceProfile([g.SourceProfile(z,profiles(S,z)[0]*(1 if i==0 else .4+.3j)) for i,z in enumerate(pieces)])
    s=g.SourceBasis([src]);o=g.ObservationBasis((g.SampledProfile(g.ProfileKind.DIMENSIONLESS_VECTOR,
        [(z,profiles(O,z)[0]*(1 if i==0 else -.2+.7j)) for i,z in enumerate(pieces)]),))
    f=factors(op,beta,g.LayerPoint(0,.0007),g.LayerPoint(1,.0029))
    r=projected(f,s,o);d=project(op,beta,s,o)
    np.testing.assert_allclose(r.dense_green_residue_m2(),d.green_residue_m2,rtol=1e-7,atol=1e-10*np.ptp(Z)**2)
    assert .0025 in r.source_evidence[0].split_positions_m and .0025 in r.observation_evidence[0].split_positions_m
    beta=304.7937680487596;scale=1e5
    s,o=bases(profiles(S)[:1],profiles(O)[:1],z=Z/scale)
    op=g.GuidedBetaGreen(lamina.Stack(1.,[lamina.Layer(4.,.006/scale)],1.),WAVELENGTH/scale,beta*scale,local_assumption=PREMISE)
    f=factors(op,beta*scale,g.LayerPoint(0,.0039/scale),g.LayerPoint(0,.0017/scale))
    r=projected(f,s,o)
    np.testing.assert_allclose(r.dense_green_residue_m2()[0,0],expected(1)[0,0]/scale**2,rtol=1e-7,atol=1e-10*(np.ptp(Z)/scale)**2)

def test_factor_contract_and_numeric_failures():
    beta=390.8154005915595;s,o=bases();f=chart(context(beta),beta)
    with pytest.raises(TypeError):projected(f,s,o,g.ResidueProjectionSettings())
    with pytest.raises(g.GreenProjectionFailure):projected(f,s,o,g.ResidueFactorSettings(source=g.ResidueIntegralSettings(max_evaluations=1)))
    with pytest.raises(ValueError):f.project(source_basis=s,observation_basis=o,pairing='sesquilinear_l2',fixed_profiles=None)
    with pytest.raises(TypeError):projected(f,o,s)
    r=projected(f,s,o)
    with pytest.raises(ValueError):r.apply_current([np.nan,0])
    with pytest.raises(ValueError):r.apply_current([1])
    poisoned=replace(r,source_couplings_m=np.full(2,1e308),observation_couplings_m=np.full(3,1e308))
    with pytest.raises(g.ModalGreenFailure):poisoned.dense_green_residue_m2()
    with pytest.raises(g.ModalGreenFailure):poisoned.apply_current([1.,1.])

def test_zero_overlap_uses_absolute_budget_and_complex_coefficient_linearity():
    beta=390.8154005915595;op=context(beta)
    source=g.SourceBasis([g.SourceProfile(Z,np.array([[0,Z[0]-.003,0],[0,Z[1]-.003,0]],complex))])
    observation=g.ObservationBasis((g.SampledProfile(g.ProfileKind.DIMENSIONLESS_VECTOR,
        [(Z,np.array([[0,1,0],[0,1,0]],complex))]),))
    r=projected(chart(op,beta),source,observation)
    assert np.linalg.norm(r.dense_green_residue_m2())<1e-10*np.ptp(Z)**2
    s,o=bases();r=projected(chart(op,beta),s,o)
    q=np.array([.2+.3j,-.4+.1j]);gamma=-.37+.81j
    np.testing.assert_allclose(r.apply_current(gamma*q),gamma*r.apply_current(q),rtol=1e-13,atol=1e-13)
