"""Fixed-profile remainder against independent scalar Robin reference."""
import json
from pathlib import Path
import numpy as np
import pytest
import lamina
import lamina_green as g

DATA=json.loads((Path(__file__).resolve().parents[2]/'tests/fixtures/pole_subtracted.json').read_text())
BETA=float(DATA['pole'])
WAVELENGTH=2*np.pi/240

def operator(*,epsilon=4., centre=BETA, settings=None):
    stack=lamina.Stack(1.,[lamina.Layer(epsilon,.006)],1.)
    context=g.GuidedBetaGreen(lamina.Stack(1.,[lamina.Layer(4.,.006)],1.),WAVELENGTH,centre,
        local_assumption=g.LocalAnalyticAssumption.DECLARED_LOCALLY_ANALYTIC)
    chart=context.residue_factors(centre,local_count=1,reference_source=g.LayerPoint(0,.0039),
        reference_observer=g.LayerPoint(0,.0017),reference_component=(2,2))
    z=np.array([.0007,.0053]);v=np.array([[0,0,1],[0,0,1]],dtype=complex)
    sources=g.SourceBasis([g.SourceProfile(z,v)])
    observations=g.ObservationBasis((g.SampledProfile(g.ProfileKind.DIMENSIONLESS_VECTOR,[(z,v)]),))
    policy=g.PoleSubtractionSettings(radius_per_m=8.,absolute_tolerance_ohm_m2=DATA['absolute_budget_ohm_m2']) if settings is None else settings
    return g.PoleSubtractedProjection(g.SpectralGreenStack(stack,WAVELENGTH),chart,
        source_basis=sources,observation_basis=observations,pairing='sesquilinear_l2',
        fixed_profiles=g.FixedProfileAssumption.DECLARED_SPECTRALLY_FIXED,settings=policy)

def test_public_remainder_reconstructs_physical_reference_and_keeps_evidence():
    op=operator()
    for row in DATA['real'][:4]:
        result=op.evaluate(BETA+row['offset'][0])
        np.testing.assert_allclose(result.direct_ohm_m2,complex(*row['direct']),rtol=1e-8,atol=DATA['absolute_budget_ohm_m2'])
        np.testing.assert_allclose(result.remainder_ohm_m2,complex(*row['remainder']),rtol=1e-8,atol=DATA['absolute_budget_ohm_m2'])
        np.testing.assert_allclose(result.remainder_ohm_m2+result.pole_ohm_m2,result.direct_ohm_m2,rtol=1e-8,atol=DATA['absolute_budget_ohm_m2'])
        assert result.resolution_indicator_ohm_m2.shape==(1,1)
        assert len(result.direct_quadrature_evidence)==1
        for a in [result.direct_ohm_m2,result.pole_ohm_m2,result.remainder_ohm_m2]:
            assert a.dtype==np.complex128 and not a.flags.writeable
        np.testing.assert_allclose(result.apply_remainder([.3+.2j]),result.remainder_ohm_m2[:,0]*(.3+.2j))
        with pytest.raises(ValueError):result.apply_remainder([])

def test_reference_context_and_resolution_refusals():
    with pytest.raises(g.GreenProjectionFailure,match='context differs'):operator(epsilon=4.01)
    with pytest.raises(g.GreenProjectionFailure,match='pole centre'):operator(centre=304.793768)
    op=operator()
    with pytest.raises(g.GreenProjectionFailure,match='offset unresolved'):op.evaluate(BETA)
    with pytest.raises(g.GreenProjectionFailure,match='outside'):op.evaluate(BETA+9)
    with pytest.raises((ValueError,TypeError)):op.evaluate(BETA+1j)
    with pytest.raises(ValueError):g.PoleSubtractionSettings(radius_per_m=0,absolute_tolerance_ohm_m2=1e-12)
    strict=operator(settings=g.PoleSubtractionSettings(radius_per_m=8,absolute_tolerance_ohm_m2=1e-30,relative_tolerance=1e-16))
    with pytest.raises(g.GreenProjectionFailure,match='unresolved subtraction'):strict.evaluate(BETA+1)

def test_rectangular_complex_basis_covariance():
    from test_projected_residue import bases,profiles,S,O
    from test_factorised_projected_residue import chart
    from test_modal_green import context
    stack=g.SpectralGreenStack(lamina.Stack(1.,[lamina.Layer(4.,.006)],1.),WAVELENGTH)
    f=chart(context(BETA),BETA)
    def build(s,o):
        return g.PoleSubtractedProjection(stack,f,source_basis=s,observation_basis=o,
            pairing='sesquilinear_l2',fixed_profiles=g.FixedProfileAssumption.DECLARED_SPECTRALLY_FIXED,
            settings=g.PoleSubtractionSettings(radius_per_m=8,absolute_tolerance_ohm_m2=1e-12))
    original=build(*bases()).evaluate(BETA+1.)
    A=np.array([[1+.3j,.2j],[-.2,1-.1j],[.4+.2j,.7]])
    B=np.array([[1+.2j,.3j,1+.2j],[.4,1-.3j,.4]])
    transformed=build(*bases(np.einsum('nsj,nk->ksj',profiles(S),B),np.einsum('msj,mk->ksj',profiles(O),A))).evaluate(BETA+1.)
    assert transformed.remainder_ohm_m2.shape==(2,3)
    np.testing.assert_allclose(transformed.remainder_ohm_m2,A.conj().T@original.remainder_ohm_m2@B,rtol=1e-8,atol=1e-12)
    assert np.linalg.norm(transformed.apply_remainder([1+.4j,0,-1-.4j]))<1e-12

# Reuse the native control harness; no external solver dependency.
from test_floating_environment import controls
@pytest.mark.parametrize('mode',[0,0x8000,0x40,0x8040])
def test_remainder_ieee_boundary_restores_caller(controls,mode):
    import platform
    if platform.machine().lower()not in {'x86_64','amd64'}:pytest.skip('qualified x86-64 boundary')
    op=operator();coordinate=BETA+1.
    expected=op.evaluate(coordinate).remainder_ohm_m2.tobytes()
    original=controls.fenv_get()
    try:
        saved=0x1FA1|mode;controls.fenv_set(saved)
        result=op.evaluate(coordinate)
        assert controls.fenv_get()==saved
        assert result.remainder_ohm_m2.tobytes()==expected
        with pytest.raises(g.GreenProjectionFailure):op.evaluate(BETA)
        assert controls.fenv_get()==saved
    finally:controls.fenv_set(original)
