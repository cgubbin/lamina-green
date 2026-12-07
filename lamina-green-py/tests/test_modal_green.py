"""Physical residue tests against independent scalar/tensor reference calculations."""
import csv
from pathlib import Path

import lamina
import lamina_green as green
import numpy as np
import pytest

K0 = 240.
WAVELENGTH = 2*np.pi/K0
PREMISE = green.LocalAnalyticAssumption.DECLARED_LOCALLY_ANALYTIC
SOURCE = green.LayerPoint(0, .0039)
OBSERVERS = (green.LayerPoint(0, .0017), green.LayerPoint(0, .0047))
FIXTURES = Path(__file__).resolve().parents[2]/"tests"/"fixtures"


def tensor_stack():
    sx, cx = np.sin(.45), np.cos(.45)
    sz, cz = np.sin(.3), np.cos(.3)
    r = [[cz, -sz*cx, sz*sx], [sz, cz*cx, -cz*sx], [0., sx, cx]]
    material = lamina.TensorMaterial(np.diag([4., 5., 6.]), rotation=lamina.Rotation.from_matrix(r))
    return lamina.Stack(1., [lamina.Layer(material, .006)], 1.)


def context(beta, backend="scatter4", tensor=False):
    stack = tensor_stack() if tensor else lamina.Stack(1., [lamina.Layer(4., .006)], 1.)
    return green.GuidedBetaGreen(stack, WAVELENGTH, float(np.real(beta)), local_assumption=PREMISE, backend=backend)


@pytest.mark.parametrize("backend", ["scatter4", "transfer4"])
@pytest.mark.parametrize("tensor", [False, True])
def test_physical_residue_all_nine_components_and_independent_fixtures(backend, tensor):
    name = "modal_tensor.csv" if tensor else "modal_slab.csv"
    with (FIXTURES/name).open() as stream:
        for row in csv.DictReader(stream):
            beta = (complex(float(row["beta_real_per_m"]), float(row["beta_imag_per_m"]))
                    if tensor else complex(float(row["beta_per_m"])))
            operator = context(beta, backend, tensor)
            observer = green.LayerPoint(0, float(row["observer_m"]))
            result = operator.residue(beta, source=SOURCE, observer=observer, local_count=1)
            i, j = int(row["row"]), int(row["column"])
            expected = complex(float(row["real"]), float(row["imag"]))
            np.testing.assert_allclose(result.green_residue[i,j], expected, rtol=1e-7, atol=1e-10)
            np.testing.assert_allclose(result.current_response_residue_ohm_per_m,
                                       1j*K0*376.730313412*result.green_residue, rtol=1e-13, atol=1e-10)
            assert result.green_residue.shape == (3,3)
            assert result.green_residue.dtype == np.complex128
            assert not result.green_residue.flags.writeable
            assert result.evidence.relative_boundary_defect < 1e-8
            assert result.evidence.second_singular_ratio > 1e-8
            assert result.evidence.relative_transversality > 1e-10
            assert result.local_count == 1


@pytest.mark.parametrize("beta,tensor", [(390.8154005915595,False), (304.7937680487596,False),
                                         (449.45071613062333,True)])
def test_physical_contour_and_refined_near_pole_limit(beta, tensor):
    operator = context(beta, tensor=tensor)
    observer = OBSERVERS[0]
    residue = operator.residue(beta, source=SOURCE, observer=observer, local_count=1)
    for radius, count in ((.2,32),(.1,64)):
        integral = np.zeros((3,3), dtype=complex)
        for unit in np.exp(2j*np.pi*np.arange(count)/count):
            integral += radius*unit*operator.at(beta+radius*unit, source=SOURCE, observer=observer).regular_m/count
        np.testing.assert_allclose(integral, residue.green_residue, rtol=1e-6, atol=1e-10)
    offset = complex(6e-6, 8e-6)
    direct = operator.at(beta+offset, source=SOURCE, observer=observer)
    # Matrix-scaled limit budget: finite regular background in a zero residue
    # channel is O(offset), not an error relative to that zero component.
    assert np.linalg.norm(offset*direct.regular_m-residue.green_residue)/np.linalg.norm(residue.green_residue) < 1e-6
    assert direct.minimum_matching_margin > 0
    contact = np.zeros((3,3), dtype=complex)
    if not tensor:
        contact[2,2] = -1/(K0*K0*4.)
        np.testing.assert_allclose(direct.contact_coefficient_m2, contact, atol=1e-16)
    p = np.array([.2+.3j, -.4+.1j, .3-.6j])
    expected_field = residue.electric_from_moment(p)
    assert np.linalg.norm(offset*direct.regular_electric_from_moment(p)-expected_field)/np.linalg.norm(expected_field) < 1e-6
    np.testing.assert_allclose(residue.effective_index_green_residue_m*K0, residue.green_residue, rtol=1e-13, atol=1e-14)


def test_signed_beta_reciprocity_uses_transpose_and_residue_minus():
    beta = 449.45071613062333
    plus, minus = context(beta,tensor=True), context(-beta,tensor=True)
    r = plus.residue(beta, source=SOURCE, observer=OBSERVERS[0], local_count=1)
    reversed_r = minus.residue(-beta, source=OBSERVERS[0], observer=SOURCE, local_count=1)
    np.testing.assert_allclose(r.green_residue, -reversed_r.green_residue.T, rtol=1e-8, atol=1e-12)
    assert np.linalg.norm(r.green_residue+reversed_r.green_residue.conj().T) > 1e-3


@pytest.mark.parametrize("count", [None, 0, 2])
def test_unresolved_or_multiple_order_is_explicitly_refused(count):
    operator = context(390.8154005915595)
    with pytest.raises(green.ModalGreenFailure) as error:
        operator.residue(390.8154005915595, source=SOURCE, observer=OBSERVERS[0], local_count=count)
    assert error.value.kind == "pole_order"


def test_input_sheet_and_trace_failures_are_not_zero_responses():
    operator = context(390.8154005915595)
    with pytest.raises(TypeError):
        operator.residue(390.8154005915595, source=SOURCE, observer=OBSERVERS[0])
    with pytest.raises(green.ModalGreenFailure) as error:
        operator.at(0., source=SOURCE, observer=OBSERVERS[0])
    assert error.value.kind == "analytic_sheet"
    with pytest.raises(green.ModalGreenFailure):
        operator.at(390.8154005915595, source=SOURCE, observer=SOURCE)
    with pytest.raises(green.ModalGreenFailure):
        operator.at(391., source=SOURCE, observer=green.LayerPoint(0,.006))
    with pytest.raises(green.ModalGreenFailure) as error:
        operator.at(complex(np.nan,0), source=SOURCE, observer=OBSERVERS[0])
    assert error.value.kind == "input"
    with pytest.raises(ValueError):
        green.LayerPoint(-1,.003)
    with pytest.raises(ValueError):
        green.LayerPoint(0,0.)
    with pytest.raises(ValueError):
        green.GuidedBetaGreen(lamina.Stack(1.,[lamina.Layer(4.,.006)],1.), WAVELENGTH, 390.,local_assumption=True)


def test_optical_ulp_geometry_preserves_independent_scalar_residue():
    # Must fail against the reproduced core0.2.4 defect; no xfail/regularisation.
    beta, k0 = 3908154.005915595, 2400000.
    for width in [np.nextafter(6e-7,0.),6e-7,np.nextafter(6e-7,np.inf)]:
        stack = lamina.Stack(1.,[lamina.Layer(4.,float(width))],1.)
        operator = green.GuidedBetaGreen(stack,2*np.pi/k0,beta,local_assumption=PREMISE)
        result = operator.residue(beta,source=green.LayerPoint(0,3.9e-7),
            observer=green.LayerPoint(0,1.7e-7),local_count=1)
        np.testing.assert_allclose(result.green_residue[1,1],0.18565857778270825,rtol=0.,atol=1e-8)
