"""Common physical factors; published point residue remains the reference."""
import numpy as np
import pytest
import lamina
import lamina_green as green
from test_modal_green import context, tensor_stack, WAVELENGTH, PREMISE


def factors(operator, beta, s, o):
    reference = operator.residue(beta, source=s, observer=o, local_count=1).green_residue
    component = np.unravel_index(np.argmax(abs(reference)), (3,3))
    return operator.residue_factors(beta, reference_source=s, reference_observer=o,
                                   reference_component=component, local_count=1)


@pytest.mark.parametrize('backend', ['scatter4', 'transfer4'])
@pytest.mark.parametrize('beta,tensor', [(390.8154005915595,False),
    (304.7937680487596,False), (449.45071613062333,True)])
def test_common_factor_arrays_and_all_physical_components(backend, beta, tensor):
    op = context(beta, backend, tensor)
    points = [green.LayerPoint(0,z) for z in [.0011,.0049,.0021,.0039]]
    f = factors(op, beta, points[0], points[1])
    assert f.relative_pivot >= 1e-4
    assert f.state_pivot_margin >= 1e-4
    assert f.rank_one_defect < 1e-8
    assert abs(f.observation(points[1]).values[f.reference_component[0]]-1) < 1e-12
    for s in points:
        for o in points:
            if s == o:
                continue
            actual = f.residue(source=s, observer=o)
            expected = op.residue(beta, source=s, observer=o, local_count=1)
            np.testing.assert_allclose(actual.green_residue, expected.green_residue, rtol=1e-8, atol=1e-10)
            np.testing.assert_allclose(actual.current_response_residue_ohm_per_m,
                expected.current_response_residue_ohm_per_m, rtol=1e-8, atol=1e-10*240*376.730313412)
            assert actual.source.role is green.ResidueFactorRole.SOURCE
            assert actual.observation.role is green.ResidueFactorRole.OBSERVATION
            for sample in (actual.source, actual.observation):
                assert sample.values.shape == (3,)
                assert sample.values.dtype == np.complex128
                assert sample.values.flags.c_contiguous
                assert not sample.values.flags.writeable
                assert sample.evidence.relative_boundary_defect < 1e-8
            a = -.37+.81j
            np.testing.assert_allclose(np.outer(a*actual.observation.values, actual.source.values/a),
                expected.green_residue, rtol=1e-8, atol=1e-10)
    with pytest.raises(green.ModalGreenFailure) as error:
        f.residue(source=points[0], observer=points[0])
    assert error.value.kind == 'unsupported'


@pytest.mark.parametrize('beta', [335.6101849996917,272.50016698349395])
def test_distinct_material_cross_layer_factor_contract(beta):
    op = green.GuidedBetaGreen(lamina.Stack(1., [lamina.Layer(4.,.0025),lamina.Layer(2.25,.0035)],1.),
        WAVELENGTH, beta, local_assumption=PREMISE)
    s,o = green.LayerPoint(0,.0007),green.LayerPoint(1,.0029)
    f = factors(op,beta,s,o)
    for source,observer in [(o,s),(green.LayerPoint(1,.0007),green.LayerPoint(0,.0018))]:
        np.testing.assert_allclose(f.residue(source=source,observer=observer).green_residue,
            op.residue(beta,source=source,observer=observer,local_count=1).green_residue,rtol=1e-8,atol=1e-10)


@pytest.mark.parametrize('count', [None,0,2])
def test_factor_eligibility_remains_explicit(count):
    op = context(390.8154005915595)
    with pytest.raises(green.ModalGreenFailure) as error:
        op.residue_factors(390.8154005915595,reference_source=green.LayerPoint(0,.0039),
            reference_observer=green.LayerPoint(0,.0017),reference_component=(1,1),local_count=count)
    assert error.value.kind == 'pole_order'


def test_total_node_refusal_and_unchanged_published_point_api():
    beta = 324.3131905593683
    op = green.GuidedBetaGreen(lamina.Stack(1.,[lamina.Layer(4.,.012)],1.),WAVELENGTH,beta,local_assumption=PREMISE)
    for source, observer in [(green.LayerPoint(0,.004),green.LayerPoint(0,.006)),
                             (green.LayerPoint(0,.006),green.LayerPoint(0,.004))]:
        with pytest.raises(green.ModalGreenFailure) as error:
            op.residue_factors(beta,reference_source=source,reference_observer=observer,
                              reference_component=(1,1),local_count=1)
        assert error.value.kind == 'factor_reference'
    f = op.residue_factors(beta,reference_source=green.LayerPoint(0,.003),
        reference_observer=green.LayerPoint(0,.009),reference_component=(1,1),local_count=1)
    u = f.observation(green.LayerPoint(0,.006)).values
    assert np.linalg.norm(u) < 1e-10
    with pytest.raises(ValueError):
        u[0] = 1
    with pytest.raises(green.ModalGreenFailure):
        op.residue(beta,source=green.LayerPoint(0,.006),observer=green.LayerPoint(0,.006),local_count=1)
    with pytest.raises(TypeError):
        green.PhysicalResidueFactors()


@pytest.mark.parametrize('component', [(True,1),(1.,1),(3,0),(1,)])
def test_reference_components_do_not_silently_coerce(component):
    op = context(390.8154005915595)
    with pytest.raises(ValueError):
        op.residue_factors(390.8154005915595,reference_source=green.LayerPoint(0,.0039),
            reference_observer=green.LayerPoint(0,.0017),reference_component=component,local_count=1)
