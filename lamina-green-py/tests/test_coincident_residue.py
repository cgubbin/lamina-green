"""Regular interior pole limits, distinct from full Green traces and contact."""
import csv
from pathlib import Path
import numpy as np
import pytest
import lamina
import lamina_green as green
from test_modal_green import context, K0, WAVELENGTH, PREMISE
from test_residue_factors import factors

FIXTURES=Path(__file__).resolve().parents[2]/'tests/fixtures'

@pytest.mark.parametrize('backend',['scatter4','transfer4'])
def test_independent_scalar_and_tensor_diagonal_components(backend):
    groups={}
    with (FIXTURES/'modal_diagonal.csv').open() as stream:
        for r in csv.DictReader(stream):
            key=(float(r['width_m']),float(r['beta_per_m']),float(r['z_m']))
            groups.setdefault(key,np.zeros((3,3),complex))[int(r['row']),int(r['column'])]=complex(float(r['real']),float(r['imag']))
    for (width,beta,z),expected in groups.items():
        op=green.GuidedBetaGreen(lamina.Stack(1.,[lamina.Layer(4.,width)],1.),WAVELENGTH,beta,backend=backend,local_assumption=PREMISE)
        p=green.LayerPoint(0,z)
        actual=op.coincident_residue(beta,point=p,local_count=1)
        np.testing.assert_allclose(actual.green_residue,expected,rtol=1e-7,atol=1e-10)
        np.testing.assert_allclose(actual.current_response_residue_ohm_per_m,1j*K0*376.730313412*actual.green_residue,rtol=1e-13,atol=1e-10)
        assert actual.source==actual.observer==p
        assert actual.green_residue.dtype==np.complex128 and actual.green_residue.flags.c_contiguous
        assert not actual.green_residue.flags.writeable
        assert actual.evidence.relative_boundary_defect<1e-8
    expected=np.zeros((3,3),complex)
    with (FIXTURES/'modal_diagonal_tensor.csv').open() as stream:
        for r in csv.DictReader(stream):
            beta=complex(float(r['beta_real_per_m']),float(r['beta_imag_per_m']))
            z=float(r['z_m']);expected[int(r['row']),int(r['column'])]=complex(float(r['real']),float(r['imag']))
    op=context(beta,backend,tensor=True)
    actual=op.coincident_residue(beta,point=green.LayerPoint(0,z),local_count=1)
    np.testing.assert_allclose(actual.green_residue,expected,rtol=1e-7,atol=1e-10)

@pytest.mark.parametrize('beta,tensor',[(390.8154005915595,False),(304.7937680487596,False),(449.45071613062333,True)])
@pytest.mark.parametrize('backend',['scatter4','transfer4'])
def test_four_directed_limits_and_common_factors(beta,tensor,backend):
    op=context(beta,backend,tensor)
    p=green.LayerPoint(0,.0039)
    diagonal=op.coincident_residue(beta,point=p,local_count=1)
    f=factors(op,beta,green.LayerPoint(0,.0011),green.LayerPoint(0,.0049))
    product=f.coincident_residue(p)
    np.testing.assert_allclose(product.green_residue,diagonal.green_residue,rtol=1e-8,atol=1e-10)
    assert product.source.point==product.observation.point==p
    assert product.source.role is green.ResidueFactorRole.SOURCE
    assert product.observation.role is green.ResidueFactorRole.OBSERVATION
    budget=1e-10+1e-6*np.linalg.norm(diagonal.green_residue)
    errors=np.zeros((7,4))
    for level,h in enumerate(1e-4*10.**-np.arange(7)):
        plus,minus=green.LayerPoint(0,p.depth_m+h),green.LayerPoint(0,p.depth_m-h)
        for j,(s,o) in enumerate([(p,plus),(p,minus),(plus,p),(minus,p)]):
            value=op.residue(beta,source=s,observer=o,local_count=1).green_residue
            errors[level,j]=np.linalg.norm(value-diagonal.green_residue)
    assert np.all(errors[-2:]<=budget),errors
    q=np.array([.2+.3j,-.4+.1j,.3-.6j])
    np.testing.assert_allclose(diagonal.electric_from_moment(q),product.current_response_residue_ohm_per_m@q,rtol=1e-8,atol=1e-8)
    # Legacy distinct and complete off-pole coincidence remain explicit refusals.
    with pytest.raises(green.ModalGreenFailure):op.residue(beta,source=p,observer=p,local_count=1)
    with pytest.raises(green.ModalGreenFailure):f.residue(source=p,observer=p)
    with pytest.raises(green.ModalGreenFailure):op.at(beta+1j,source=p,observer=p)

@pytest.mark.parametrize('count',[None,0,2])
def test_coincident_requires_resolved_simple_order(count):
    op=context(390.8154005915595)
    with pytest.raises(green.ModalGreenFailure) as e:
        op.coincident_residue(390.8154005915595,point=green.LayerPoint(0,.003),local_count=count)
    assert e.value.kind=='pole_order'


def test_regular_offpole_jump_is_analytic_and_contact_has_zero_pole():
    beta=304.7937680487596
    op=context(beta)
    p=green.LayerPoint(0,.0039)
    off=beta+1j
    expected_jump=np.zeros((3,3),complex)
    expected_jump[0,2]=expected_jump[2,0]=-1j*off/(4*K0*K0)
    for h in [1e-6,1e-8,1e-10,1e-12]:
        below=op.at(off,source=p,observer=green.LayerPoint(0,p.depth_m-h))
        above=op.at(off,source=p,observer=green.LayerPoint(0,p.depth_m+h))
        jump=above.regular_m-below.regular_m
    assert np.linalg.norm(jump)>1e-4
    np.testing.assert_allclose(jump,expected_jump,rtol=1e-6,atol=1e-10)
    expected_contact=np.zeros((3,3),complex);expected_contact[2,2]=-1/(K0*K0*4)
    np.testing.assert_allclose(above.contact_coefficient_m2,expected_contact,rtol=1e-13,atol=1e-20)
    contour=np.zeros((3,3),complex)
    for unit in np.exp(2j*np.pi*np.arange(32)/32):
        value=op.at(beta+.1*unit,source=p,observer=green.LayerPoint(0,p.depth_m+1e-8))
        np.testing.assert_array_equal(value.contact_coefficient_m2,above.contact_coefficient_m2)
        contour+=.1*unit*value.contact_coefficient_m2/32
    assert np.linalg.norm(contour)<1e-20
    residue=op.coincident_residue(beta,point=p,local_count=1)
    assert abs(residue.green_residue[2,2])>1e-3


def test_optical_scaling_and_node_use_the_correct_units_and_absolute_budget():
    beta=304.7937680487596
    op=context(beta)
    base=op.coincident_residue(beta,point=green.LayerPoint(0,.0039),local_count=1)
    scale=1e5
    optical=green.GuidedBetaGreen(lamina.Stack(1.,[lamina.Layer(4.,.006/scale)],1.),WAVELENGTH/scale,beta*scale,local_assumption=PREMISE)
    actual=optical.coincident_residue(beta*scale,point=green.LayerPoint(0,.0039/scale),local_count=1)
    np.testing.assert_allclose(actual.green_residue,base.green_residue,rtol=1e-8,atol=1e-10)
    np.testing.assert_allclose(actual.current_response_residue_ohm_per_m/scale,base.current_response_residue_ohm_per_m,rtol=1e-8,atol=1e-8)
    odd=324.3131905593683
    node=green.GuidedBetaGreen(lamina.Stack(1.,[lamina.Layer(4.,.012)],1.),WAVELENGTH,odd,local_assumption=PREMISE)
    assert np.linalg.norm(node.coincident_residue(odd,point=green.LayerPoint(0,.006),local_count=1).green_residue)<1e-10


def test_invalid_points_and_offpole_fail_explicitly():
    beta=390.8154005915595;op=context(beta)
    for p in [green.LayerPoint(0,.006),green.LayerPoint(9,.003)]:
        with pytest.raises(green.ModalGreenFailure):op.coincident_residue(beta,point=p,local_count=1)
    with pytest.raises(green.ModalGreenFailure):op.coincident_residue(beta+1,point=green.LayerPoint(0,.003),local_count=1)
    with pytest.raises(TypeError):op.coincident_residue(beta,point=(0,.003),local_count=1)

@pytest.mark.parametrize('backend',['scatter4','transfer4'])
def test_geometric_two_polarisation_degeneracy_is_not_a_simple_residue(backend):
    # Dual core epsilon=mu=2 gives identical TE/TM Robin problems.
    # Find their common guided beta with an independent scalar bisection.
    import math
    lo,hi=math.nextafter(K0,math.inf),math.nextafter(2*K0,-math.inf)
    for _ in range(100):
        middle=(lo+hi)/2
        q=math.sqrt(4*K0*K0-middle*middle)
        f=q*math.tan(q*.006/2)/2-math.sqrt(middle*middle-K0*K0)
        if f>0:lo=middle
        else:hi=middle
    beta=(lo+hi)/2
    stack=lamina.Stack(1.,[lamina.Layer(lamina.Material(2.,2.),.006)],1.)
    op=green.GuidedBetaGreen(stack,WAVELENGTH,beta,backend=backend,local_assumption=PREMISE)
    with pytest.raises(green.ModalGreenFailure) as e:
        op.coincident_residue(beta,point=green.LayerPoint(0,.0039),local_count=1)
    assert e.value.kind=='geometric_degeneracy'

@pytest.mark.parametrize('beta,tensor',[(304.7937680487596,False),(449.45071613062333,True)])
def test_coincident_signed_reciprocity_uses_transpose_and_residue_minus(beta,tensor):
    p=green.LayerPoint(0,.0039)
    plus=context(beta,tensor=tensor).coincident_residue(beta,point=p,local_count=1)
    minus=context(-beta,tensor=tensor).coincident_residue(-beta,point=p,local_count=1)
    np.testing.assert_allclose(plus.green_residue,-minus.green_residue.T,rtol=1e-8,atol=1e-10)
    assert np.linalg.norm(plus.green_residue+minus.green_residue.conj().T)>1e-3
