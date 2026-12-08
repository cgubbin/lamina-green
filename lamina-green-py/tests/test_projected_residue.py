"""Fixed-profile weak residues: independent closed forms, covariance and limits."""
import csv,json
from pathlib import Path
from dataclasses import replace
import numpy as np
import pytest
import lamina
import lamina_green as g
from test_modal_green import context, WAVELENGTH, PREMISE

FIXED=g.FixedProfileAssumption.DECLARED_SPECTRALLY_FIXED
Z=np.array([.0007,.0053])
S=[([.2+.3j,1-.2j,.4j],.3+.2j),([1-.5j,.3j,.7+.1j],-.4+.1j)]
O=[([1+.2j,.2-.1j,.6j],.2-.4j),([.4j,1+.3j,.2],-.7+.2j),([.3,.4+.1j,1-.2j],.1+.3j)]
def profiles(items,z=Z):
    return np.array([[(1+w*x/.006)*np.array(v) for x in z] for v,w in items])
def bases(s=None,o=None,z=Z):
    s=profiles(S,z) if s is None else np.asarray(s)
    o=profiles(O,z) if o is None else np.asarray(o)
    source=g.SourceBasis([g.SourceProfile(z,v) for v in s])
    obs=g.ObservationBasis(tuple(g.SampledProfile(g.ProfileKind.DIMENSIONLESS_VECTOR,[(z,v)]) for v in o))
    return source,obs
def project(op,beta,s,o,settings=None):
    return op.project_residue(beta,source_basis=s,observation_basis=o,pairing='sesquilinear_l2',
        fixed_profiles=FIXED,local_count=1,settings=settings)
def expected(tm):
    out=np.zeros((3,2),complex)
    path=Path(__file__).resolve().parents[2]/'tests/fixtures/projected_residue.csv'
    for r in csv.DictReader(path.open()):
        if int(r['tm'])==tm:out[int(r['row']),int(r['column'])]=complex(float(r['real_m2']),float(r['imag_m2']))
    return out

@pytest.mark.parametrize('tm,beta',[(0,390.8154005915595),(1,304.7937680487596)])
def test_complex_rectangular_projection_against_analytic_integrals(tm,beta):
    s,o=bases();r=project(context(beta),beta,s,o)
    np.testing.assert_allclose(r.green_residue_m2,expected(tm),rtol=1e-7,atol=1e-10*np.ptp(Z)**2)
    contour_path=Path(__file__).resolve().parents[2]/'tests/fixtures/projected_scalar_contour.json'
    contour=json.loads(contour_path.read_text())[tm]
    np.testing.assert_allclose(r.green_residue_m2[0,0],complex(*contour['fine']),rtol=1e-6,atol=1e-10*np.ptp(Z)**2)
    assert r.green_residue_m2.shape==(3,2) and r.green_residue_m2.dtype==np.complex128
    assert not r.green_residue_m2.flags.writeable
    assert r.source_basis is s and r.observation_basis is o
    q=np.array([.2+.3j,-.4+.2j])
    np.testing.assert_allclose(r.apply_current(q),r.current_response_residue_ohm_m@q,rtol=1e-13,atol=1e-13)
    with pytest.raises(ValueError):r.apply_current([np.nan,0])
    with pytest.raises(g.ModalGreenFailure):
        replace(r,k0_per_m=1e308).current_response_residue_ohm_m
    for e in r.quadrature_evidence:
        assert e.point_evaluations>e.observation_evaluations>0
        assert e.maximum_boundary_defect<1e-8 and e.minimum_transversality>0
        assert e.source_error_indicator_m2>=0

def test_complex_basis_covariance_with_redundant_rectangular_sources():
    beta=304.7937680487596
    a=np.array([[1+.3j,.2j],[-.2,1-.1j],[.4+.2j,.7]])
    b=np.array([[1+.2j,.3j,1+.2j],[.4,1-.3j,.4]])
    # Columns represent transformed basis functions. Last source duplicates first.
    s,o=bases(np.einsum('nsj,nk->ksj',profiles(S),b),np.einsum('msj,mk->ksj',profiles(O),a))
    r=project(context(beta),beta,s,o)
    np.testing.assert_allclose(r.green_residue_m2,a.conj().T@expected(1)@b,rtol=1e-8,atol=1e-10*np.ptp(Z)**2)
    q=np.array([1+.4j,0,-1-.4j])
    assert np.linalg.norm(r.apply_current(q))<1e-9
    # Wrong bilinear observation transformation is a negative control.
    assert np.linalg.norm(r.green_residue_m2-a.T@expected(1)@b)>1e-8

def test_independent_inner_and_outer_refinements():
    beta=304.7937680487596;s,o=bases(profiles(S)[:1],profiles(O)[:1])
    base=g.ResidueProjectionSettings()
    target=expected(1)[0,0]
    for role in ['source','observation']:
        errors=[]
        for tolerance in [1e-5,1e-7,1e-9]:
            controls=replace(base,**{role:replace(getattr(base,role),relative_tolerance=tolerance)})
            r=project(context(beta),beta,s,o,controls)
            errors.append(abs(r.green_residue_m2[0,0]-target))
        assert max(errors)<1e-10*np.ptp(Z)**2+1e-7*abs(target),errors

def test_explicit_fixed_profile_role_support_and_budget_failures():
    beta=390.8154005915595;s,o=bases(profiles(S)[:1],profiles(O)[:1]);op=context(beta)
    for premise in [None,True,'fixed']:
        with pytest.raises(ValueError):op.project_residue(beta,source_basis=s,observation_basis=o,
            pairing='sesquilinear_l2',fixed_profiles=premise,local_count=1)
    with pytest.raises(TypeError):op.project_residue(beta,source_basis=o,observation_basis=s,
        pairing='sesquilinear_l2',fixed_profiles=FIXED,local_count=1)
    with pytest.raises(g.GreenProjectionFailure):project(op,beta,s,o,g.ResidueProjectionSettings(max_point_evaluations_per_pair=1))
    with pytest.raises(g.GreenProjectionFailure):project(op,beta+1,s,o)
    bad,_=bases(profiles(S)[:1],profiles(O)[:1],z=np.array([-.0001,.005]))
    with pytest.raises(g.GreenProjectionFailure):project(op,beta,bad,o)
    for kwargs in [dict(relative_tolerance=np.nan),dict(absolute_tolerance=-1),dict(max_evaluations=True)]:
        with pytest.raises(ValueError):g.ResidueIntegralSettings(**kwargs)

@pytest.mark.parametrize('backend',['scatter4','transfer4'])
def test_tensor_against_independent_projected_offpole_contour(backend):
    import json
    p=Path(__file__).resolve().parents[2]/'tests/fixtures/projected_tensor.json'
    fixture=json.loads(p.read_text());beta=complex(*fixture['beta'])
    s,o=bases(profiles(S)[:1],profiles(O)[:1])
    r=project(context(beta,backend,tensor=True),beta,s,o)
    np.testing.assert_allclose(r.green_residue_m2[0,0],complex(*fixture['fine']),rtol=1e-7,atol=1e-10*np.ptp(Z)**2)

def test_cross_layer_directed_piecewise_profiles_and_independent_gauss_rule():
    beta=272.50016698349395
    op=g.GuidedBetaGreen(lamina.Stack(1.,[lamina.Layer(4.,.0025),lamina.Layer(2.25,.0035)],1.),
        WAVELENGTH,beta,local_assumption=PREMISE)
    def values(item,z,factor=1):
        v,w=item
        return np.array([np.array(v)*(1+w*x/.006)*factor for x in z])
    source_pieces=[(np.array([Z[0],.0025]),1),(np.array([.0025,Z[1]]),.4+.3j)]
    obs_pieces=[(np.array([Z[0],.0031]),1),(np.array([.0031,Z[1]]),-.2+.7j)]
    s=g.SourceBasis([g.PiecewiseSourceProfile([g.SourceProfile(z,values(S[0],z,f)) for z,f in source_pieces])])
    o=g.ObservationBasis((g.SampledProfile(g.ProfileKind.DIMENSIONLESS_VECTOR,
        [(z,values(O[0],z,f)) for z,f in obs_pieces]),))
    r=project(op,beta,s,o)
    e=r.quadrature_evidence[0]
    assert .0025 in e.source_split_positions_m and .0025 in e.observation_split_positions_m
    assert .0031 in e.observation_split_positions_m
    def point(z):return g.LayerPoint(0,z) if z<.0025 else g.LayerPoint(1,z-.0025)
    def gauss(n):
        x,w=np.polynomial.legendre.leggauss(n);xo,wo=np.polynomial.legendre.leggauss(n+1)
        total=0j
        # Explicit material/profile splitting, with independent fixed Gauss rules.
        for sl,sh in [(Z[0],.0025),(.0025,Z[1])]:
            for ol,oh in [(Z[0],.0025),(.0025,.0031),(.0031,Z[1])]:
                for zs,ws in zip(sl+(x+1)*(sh-sl)/2,w*(sh-sl)/2):
                    psi=values(S[0],[zs],1 if zs<.0025 else .4+.3j)[0]
                    for zo,ww in zip(ol+(xo+1)*(oh-ol)/2,wo*(oh-ol)/2):
                        phi=values(O[0],[zo],1 if zo<.0031 else -.2+.7j)[0]
                        kernel=op.residue(beta,source=point(zs),observer=point(zo),local_count=1).green_residue
                        total+=ws*ww*np.vdot(phi,kernel@psi)
        return total
    a,b=gauss(6),gauss(10)
    budget=1e-10*np.ptp(Z)**2+1e-7*abs(b)
    assert abs(a-b)<budget and abs(r.green_residue_m2[0,0]-b)<budget


def test_independent_optical_length_and_current_residue_scaling():
    beta=304.7937680487596;scale=1e5
    # Shape values stay dimensionless and fixed; only physical coordinates scale.
    s,o=bases(profiles(S)[:1],profiles(O)[:1],z=Z/scale)
    op=g.GuidedBetaGreen(lamina.Stack(1.,[lamina.Layer(4.,.006/scale)],1.),WAVELENGTH/scale,
        beta*scale,local_assumption=PREMISE)
    r=project(op,beta*scale,s,o)
    target=expected(1)[0,0]/scale**2
    np.testing.assert_allclose(r.green_residue_m2[0,0],target,rtol=1e-7,atol=1e-10*(np.ptp(Z)/scale)**2)
    np.testing.assert_allclose(r.current_response_residue_ohm_m[0,0],
        1j*240*376.730313412*expected(1)[0,0]/scale,rtol=1e-7,atol=1e-15)
