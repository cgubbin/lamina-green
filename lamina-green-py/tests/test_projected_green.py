"""Independent analytic/contact and basis-covariance controls for D08."""
import numpy as np
import pytest
import lamina
import lamina_green as green

WAVELENGTH = 1.55e-6
K0 = 2*np.pi/WAVELENGTH
Z0 = 376.730313412


def profile(vector, lo=0., hi=.3e-6, *, kind=green.ProfileKind.DIMENSIONLESS_VECTOR):
    return green.SampledProfile(kind, [(np.array([lo, hi]), np.tile(vector, (2, 1)))])


def observers(vectors, lo=.4e-6, hi=.6e-6):
    return green.ObservationBasis(tuple(profile(v, lo, hi) for v in vectors))


def sources(vectors, lo=0., hi=.3e-6):
    return green.SourceBasis([green.SourceProfile([lo, hi], np.tile(v, (2, 1))) for v in vectors])


def operator(backend="scatter4"):
    return green.SpectralGreenStack(lamina.Stack(2.25, [], 2.25), WAVELENGTH, backend=backend)


def test_observations_require_kind_role_scale_and_preserve_directed_pieces():
    e = profile([2., 3j, 4.], kind=green.ProfileKind.ELECTRIC_FIELD)
    with pytest.raises(ValueError):
        green.observation_basis_from_profiles([e])
    with pytest.raises(TypeError):
        green.ObservationBasis((e,))
    with pytest.raises(ValueError):
        green.observation_basis_from_profiles(green.VerticalBasis([e], role=green.BasisRole.SOURCE), reference_field_v_per_m=2.)
    converted = green.observation_basis_from_profiles(
        green.VerticalBasis([e], role=green.BasisRole.OBSERVATION), reference_field_v_per_m=2., points_per_interval=2)
    np.testing.assert_array_equal(converted.basis.profiles[0].evaluate([.1e-6]), [[1., 1.5j, 2.]])
    assert converted.reference_field_v_per_m == 2.
    assert converted.basis.profiles[0].provenance["physical_kind"] == "electric_field"
    with pytest.raises(TypeError):
        green.observation_basis_from_profiles([profile([1.,0.,0.], kind=green.ProfileKind.MAGNETIC_FIELD)])
    with pytest.raises(ValueError):
        green.observation_basis_from_profiles([profile([1.,0.,0.])], reference_field_v_per_m=2.)
    jumped = green.SampledProfile(green.ProfileKind.DIMENSIONLESS_VECTOR,
        [([0., .2e-6], [[1.,0.,0.]]*2), ([.2e-6,.3e-6], [[2.,0.,0.]]*2)])
    result = green.observation_basis_from_profiles([jumped], points_per_interval=3)
    np.testing.assert_array_equal(result.basis.profiles[0].evaluate([.2e-6], side="-z"), [[1.,0.,0.]])
    np.testing.assert_array_equal(result.basis.profiles[0].evaluate([.2e-6], side="+z"), [[2.,0.,0.]])


@pytest.mark.parametrize("backend", ["scatter2", "transfer2", "scatter4", "transfer4"])
def test_homogeneous_contact_analytic_projection_and_unit_conversion(backend):
    phi, psi = -.2+.9j, .7+.3j
    src = sources([[0., 0., psi]], hi=.4e-6)
    obs = observers([[0., 0., phi]], lo=.1e-6, hi=.6e-6)
    compiled = operator(backend).project_electric(source_basis=src, observation_basis=obs, pairing="sesquilinear_l2")
    batch = compiled.evaluate([[0., 0.]])
    exact_g = -.3e-6*phi.conjugate()*psi/(2.25*K0*K0)
    exact_k = 1j*K0*Z0*exact_g
    np.testing.assert_allclose(batch.green_matrix_m3[0,0,0], exact_g, rtol=1e-10, atol=1e-35)
    np.testing.assert_allclose(batch.current_response_ohm_m2[0,0,0], exact_k, rtol=1e-10, atol=1e-26)
    np.testing.assert_allclose(batch.apply([.2+.7j]), [[exact_k*(.2+.7j)]], rtol=1e-10, atol=1e-26)
    # Omitting the contact predicts zero here and fails this physical reference.
    assert abs(exact_k) > 1e-15
    assert not batch.green_matrix_m3.flags.writeable
    assert batch.green_matrix_m3 is batch.green_matrix_m3
    assert batch.minimum_matching_margin is None
    assert batch.contact_accounting == "included_once_in_profile_response"
    with pytest.raises(ValueError):
        batch.apply([1., 2.])
    with pytest.raises(green.GreenProjectionFailure):
        batch.apply([np.nan])


def test_transverse_closed_form_rectangular_basis_covariance_and_coherent_apply():
    av = np.array([[.7+.4j, -.3+.8j]])
    ov = np.array([[.2-.7j, .9+.1j]])
    src = sources([[0., a, 0.] for a in av[0]])
    obs = observers([[0., v, 0.] for v in ov[0]])
    stack = operator()
    p = stack.project_electric(source_basis=src, observation_basis=obs, pairing="sesquilinear_l2").evaluate([[0.,0.]])
    kappa = 1.5*K0
    integrate = lambda a,b,s: (np.exp(1j*s*kappa*b)-np.exp(1j*s*kappa*a))/(1j*s*kappa)
    scalar = -K0*Z0/(2*kappa)*integrate(.4e-6,.6e-6,1)*integrate(0.,.3e-6,-1)
    expected = ov.conj().T@av*scalar
    np.testing.assert_allclose(p.current_response_ohm_m2[0], expected, rtol=1e-8, atol=1e-26)
    a = np.array([[.2+.1j],[-.3+.7j]])
    b = np.array([[.7, .2j, .4], [.1j, -.3, .2+.1j]])
    transformed = stack.project_electric(source_basis=sources([[0.,v,0.] for v in (av@b)[0]]),
        observation_basis=observers([[0.,v,0.] for v in (ov@a)[0]]), pairing="sesquilinear_l2").evaluate([[0.,0.]])
    np.testing.assert_allclose(transformed.current_response_ohm_m2[0], a.conj().T@expected@b, rtol=1e-8, atol=1e-26)
    q = np.array([.2+.7j, -.4+.1j])
    np.testing.assert_allclose(p.apply(q)[0], expected@q, rtol=1e-8, atol=1e-26)
    streamed=stack.project_electric(source_basis=src,observation_basis=obs,pairing="sesquilinear_l2").apply([[0.,0.]],q)
    np.testing.assert_allclose(streamed.electric_v_m2[0],expected@q,rtol=1e-8,atol=1e-26)
    assert not streamed.electric_v_m2.flags.writeable
    # Explicitly complex, non-Hermitian weak matrices are not power kernels.
    assert not np.allclose(expected, expected.conj().T, atol=1e-26, rtol=1e-4)


def test_projection_failure_has_coordinate_and_pair_indices_and_never_returns_zero_rows():
    src = sources([[0., 1., 0.]])
    obs = observers([[0., 1., 0.]])
    controls = green.GreenProjectionSettings(max_source_evaluations_per_pair=1)
    p = operator().project_electric(source_basis=src, observation_basis=obs, pairing="sesquilinear_l2", settings=controls)
    with pytest.raises(green.GreenBatchEvaluationError) as caught:
        p.evaluate([[0.,0.]])
    assert caught.value.index == 0 and caught.value.source_index == 0 and caught.value.observation_index == 0
    with pytest.raises(ValueError):
        operator().project_electric(source_basis=src, observation_basis=obs, pairing="bilinear")
    with pytest.raises(TypeError):
        operator().project_electric(source_basis=src, observation_basis=src, pairing="sesquilinear_l2")
    with pytest.raises(ValueError):
        p.evaluate([[1j,0.]])


def test_rotated_tensor_reciprocity_between_distinct_source_and_observation_supports():
    material=lamina.TensorMaterial([[3.,.3,.2],[.3,4.,.15],[.2,.15,5.]], rotation=lamina.Rotation.from_optic_axis(.43,.71))
    stack=lamina.Stack(1., [(material,.4e-6)], 2.25)
    a=[.3+.2j, .7, .1j];b=[.2, -.4j, .5]
    # Real-vector versions avoid conflating reciprocity transpose with L2 conjugation.
    a=np.real(a);b=np.real(b)
    k=np.array([[.2,.1]])*K0
    settings=green.GreenProjectionSettings(source=green.QuadratureSettings(relative_tolerance=1e-9,absolute_tolerance_v_m=1e-17))
    values=[]
    for backend in ["scatter4", "transfer4"]:
        op=green.SpectralGreenStack(stack,WAVELENGTH,backend=backend)
        left=op.project_electric(source_basis=sources([a],lo=.03e-6,hi=.08e-6), observation_basis=observers([b],lo=.2e-6,hi=.3e-6),pairing="sesquilinear_l2",settings=settings).evaluate(k).green_matrix_m3[0,0,0]
        right=op.project_electric(source_basis=sources([b],lo=.2e-6,hi=.3e-6), observation_basis=observers([a],lo=.03e-6,hi=.08e-6),pairing="sesquilinear_l2",settings=settings).evaluate(-k).green_matrix_m3[0,0,0]
        np.testing.assert_allclose(left,right,rtol=1e-7,atol=1e-34)
        values.append(left)
    np.testing.assert_allclose(values[0],values[1],rtol=1e-7,atol=1e-34)


def test_streaming_per_coordinate_coefficients_and_empty_batches():
    src=sources([[0.,0.,1.]],hi=.4e-6)
    obs=observers([[0.,0.,1.]],lo=.1e-6,hi=.6e-6)
    p=operator().project_electric(source_basis=src,observation_basis=obs,pairing="sesquilinear_l2")
    q=np.array([[.2+.7j],[.1-.3j]])
    expected=-1j*Z0/(2.25*K0)*.3e-6*q
    streamed=p.apply([[0.,0.],[0.,0.]],q)
    np.testing.assert_allclose(streamed.electric_v_m2,expected,rtol=1e-10,atol=1e-26)
    assert streamed.evaluation_counts.dtype==np.uint64
    assert streamed.quadrature_evidence.shape==(2,1,3)
    assert p.apply(np.empty((0,2)),np.empty((0,1))).electric_v_m2.shape==(0,1)
    assert p.evaluate(np.empty((0,2))).apply(np.array([1.])).shape==(0,1)
