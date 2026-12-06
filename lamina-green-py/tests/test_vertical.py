"""Independent continuous-profile/current and fixed-kernel derivative checks."""
import numpy as np
import pytest
import lamina
import lamina_green as green

LAMBDA = 1.55e-6
K0 = 2*np.pi/LAMBDA


def constant(kind, vector):
    v = np.asarray(vector, dtype=complex)
    return green.VerticalProfile(kind, lambda z, side: np.broadcast_to(v, (len(z), 3)))


@pytest.fixture(scope="module")
def references():
    return [lamina.enumerate_guided_modes(lamina.Stack(1., [(4., d)], 2.25),
        lamina.GuidedRequest(LAMBDA, family="TM"), strict=True) for d in [400e-9, 450e-9]]


def test_quantity_roles_and_context_keep_distinct_native_modal_references(references):
    profiles = [green.ModeProfile(b, b.modes[0].index) for b in references]
    assert profiles[0].provenance["input_hash"] != profiles[1].provenance["input_hash"]
    assert profiles[0].reference_context["parallel_wavevector_per_m"] != profiles[1].reference_context["parallel_wavevector_per_m"]
    for basis, profile in zip(references, profiles):
        np.testing.assert_allclose(profile.signed_power_w_per_m(), 1., rtol=1e-8)
        for side in ["+z", "-z"]:
            z = np.array([0., 150e-9, 400e-9, 450e-9])
            e, h = basis.field_arrays(z, modes=[basis.modes[0].index], side=side)
            np.testing.assert_array_equal(profile.evaluate(z, side=side), e[0])
            magnetic = green.ModeProfile(basis, basis.modes[0].index, kind=green.ProfileKind.MAGNETIC_FIELD)
            np.testing.assert_array_equal(magnetic.evaluate(z, side=side), h[0])
    q = np.array([.3+.7j, -.2+.4j])
    observer = green.VerticalBasis(profiles, role=green.BasisRole.OBSERVATION)
    z = np.array([-10e-9, 81e-9, 413e-9])
    expected = sum(c*p.evaluate(z) for c, p in zip(q, profiles))
    np.testing.assert_allclose(observer.reconstruct(q, z), expected, rtol=1e-14)
    with pytest.raises(ValueError):
        green.VerticalBasis((profiles[0], magnetic))
    with pytest.raises(AttributeError):
        profiles[0].kind = green.ProfileKind.MAGNETIC_FIELD


def test_registered_modal_interface_limits(references):
    basis = references[0]
    origin = 23e-9
    profile = green.ModeProfile(basis, basis.modes[0].index, origin_m=origin)
    for side in ["+z", "-z"]:
        e, _ = basis.field_arrays(basis.input.stack.interfaces_m, modes=[basis.modes[0].index], side=side)
        np.testing.assert_array_equal(profile.evaluate(basis.input.stack.interfaces_m+origin, side=side), e[0])


def test_sampled_profile_directed_jumps_gaps_and_owned_input():
    values = np.array([[1., 1j, 0.], [2., 2j, 1.]])
    profile = green.SampledProfile(green.ProfileKind.ELECTRIC_FIELD,
        [([0., 1.], values), ([1., 2.], values*3), ([3., 4.], values*5)])
    values[:] = 999.
    np.testing.assert_array_equal(profile.evaluate([1.], side="-z")[0], [2., 2j, 1.])
    np.testing.assert_array_equal(profile.evaluate([1.], side="+z")[0], [3., 3j, 0.])
    np.testing.assert_array_equal(profile.evaluate([2., 2.5, 3.], side="+z"), [[0., 0., 0.], [0., 0., 0.], [5., 5j, 0.]])
    np.testing.assert_array_equal(profile.evaluate([0.], side="-z"), [[0., 0., 0.]])
    assert not profile.pieces[0][1].flags.writeable
    with pytest.raises(ValueError):
        green.SampledProfile(green.ProfileKind.ELECTRIC_FIELD,
            [([0., 2.], np.zeros((2, 3))), ([1., 3.], np.zeros((2, 3)))])


def test_complex_tensor_contrast_current_and_kind_failure():
    def electric(z, side):
        t = z/1e-6
        return np.stack([1+2j*t, 2-3*t, .4+.2j+t*t], axis=1)
    field = green.VerticalProfile(green.ProfileKind.ELECTRIC_FIELD, electric,
        reference_context={"parallel_wavevector_per_m": (2+3j, 4j)})
    tensor = np.array([[.2, .03j, .05], [-.04, .1, .02j], [.06, .01, -.08]])
    contrast = green.PermittivityContrast([(0., .2e-6, tensor), (.2e-6, .4e-6, -.07)])
    current = contrast.polarisation_current(field, wavelength_m=LAMBDA)
    z = np.array([.1e-6, .2e-6, .35e-6])
    factor = -1j*(2*np.pi*299_792_458./LAMBDA)/(376.730313412*299_792_458.)
    expected = np.array([factor*tensor@electric(z[:1], "+z")[0],
        factor*(-.07)*electric(z[1:2], "+z")[0], factor*(-.07)*electric(z[2:], "+z")[0]])
    np.testing.assert_allclose(current.evaluate(z), expected, rtol=1e-14)
    np.testing.assert_allclose(current.evaluate([.2e-6], side="-z")[0],
        factor*tensor@electric(z[1:2], "+z")[0], rtol=1e-14)
    assert current.kind is green.ProfileKind.ELECTRIC_CURRENT
    assert current.reference_context["field_reference_context"]["parallel_wavevector_per_m"] == (2+3j, 4j)
    magnetic = constant(green.ProfileKind.MAGNETIC_FIELD, [1., 0., 0.])
    with pytest.raises(TypeError):
        contrast.polarisation_current(magnetic, wavelength_m=LAMBDA)


def test_tabulation_error_indicator_refines_without_smoothing_contrast_jumps():
    field = green.VerticalProfile(green.ProfileKind.ELECTRIC_FIELD,
        lambda z, side: np.stack([(z/1e-6)**2, np.ones(len(z)), 1j*z/1e-6], axis=1))
    current = green.PermittivityContrast([(0., .2e-6, .3), (.2e-6, .5e-6, -.1)]).polarisation_current(field, wavelength_m=LAMBDA)
    coarse, ec = current.tabulate(points_per_interval=5)
    fine, ef = current.tabulate(points_per_interval=9)
    assert ef.max_absolute_midpoint_error < .26*ec.max_absolute_midpoint_error
    for side in ["+z", "-z"]:
        np.testing.assert_array_equal(fine.evaluate([.2e-6], side=side), current.evaluate([.2e-6], side=side))
    assert ef.interpretation.endswith("not an error bound")


def test_l2_metric_gram_rank_and_reconstruction_are_not_power_normalisation():
    a = np.array([1., 1j, 0.])
    b = np.array([.3+.4j, 1.2, 1j])
    pa = constant(green.ProfileKind.DIMENSIONLESS_VECTOR, a)
    pb = constant(green.ProfileKind.DIMENSIONLESS_VECTOR, b)
    basis = green.VerticalBasis([pa, pb])
    diagnostic = basis.l2_diagnostics(support_m=(0., 2.))
    expected = 2*np.array([[np.vdot(a, a), np.vdot(a, b)], [np.vdot(b, a), np.vdot(b, b)]])
    np.testing.assert_allclose(diagnostic["gram"], expected, rtol=1e-14, atol=1e-15)
    assert diagnostic["rank"] == 2 and diagnostic["gram_unit"] == "m"
    q = np.array([.2+.3j, -.7+.2j])
    target = constant(green.ProfileKind.DIMENSIONLESS_VECTOR, q[0]*a+q[1]*b)
    residual = basis.l2_reconstruction_residual(target, q, support_m=(0., 2.))
    assert residual["relative_l2_residual"] < 1e-14
    zero = constant(green.ProfileKind.DIMENSIONLESS_VECTOR, [0., 0., 0.])
    dependent = green.VerticalBasis([pa, constant(green.ProfileKind.DIMENSIONLESS_VECTOR, (1+.7j)*a), zero])
    condition = dependent.l2_diagnostics(support_m=(0., 2.))
    assert condition["rank"] == 1 and condition["condition_number"] is None
    assert condition["zero_norm_indices"] == (2,)
    empty_reference = basis.l2_reconstruction_residual(zero, q, support_m=(0., 2.))
    assert empty_reference["relative_l2_residual"] is None and empty_reference["squared_l2_residual"] > 0


@pytest.mark.parametrize("backend", ["scatter2", "transfer2", "scatter4", "transfer4"])
def test_one_piecewise_source_matches_direct_interval_superposition_and_scale(backend):
    wavelength = LAMBDA
    field = constant(green.ProfileKind.ELECTRIC_FIELD, [1+.2j, .3, .4j])
    contrast = green.PermittivityContrast([(.03e-6, .1e-6, .2), (.13e-6, .19e-6, -.1)])
    current = contrast.polarisation_current(field, wavelength_m=wavelength)
    converted = green.source_basis_from_currents([current], reference_current_a_per_m2=1., points_per_interval=3)
    rescaled = green.source_basis_from_currents([current], reference_current_a_per_m2=7., points_per_interval=3)
    radiation = green.RadiationStack(lamina.Stack(1., [(4., .22e-6)], 2.25), wavelength,
        reference_planes_m=(-.2e-6, .4e-6), backend=backend)
    coordinates = K0*np.array([[.3, .2], [1.2, .1]])
    settings = green.QuadratureSettings(relative_tolerance=1e-10, absolute_tolerance_v_m=1e-15)
    batch = radiation.evaluate(coordinates, converted.basis, settings=settings)
    pieces = green.SourceBasis(converted.basis.profiles[0].segments)
    direct = radiation.evaluate(coordinates, pieces, settings=settings)
    q = np.array([1e-12+.3e-12j])
    result = batch.apply(q)
    split = direct.apply(np.repeat(q, len(pieces)))
    np.testing.assert_allclose(result.amplitudes_v_m, split.amplitudes_v_m, rtol=1e-10, atol=1e-24)
    np.testing.assert_allclose(radiation.evaluate(coordinates, rescaled.basis, settings=settings).apply(7*q).channel_power_w_m2,
        result.channel_power_w_m2, rtol=1e-10, atol=1e-40)
    assert batch.T_ohm_m.shape == (2, 4, 1)
    assert converted.tabulation_evidence[0].relative_midpoint_error < 1e-14
    with pytest.raises(ValueError):
        green.source_basis_from_currents(green.VerticalBasis([current], role=green.BasisRole.OBSERVATION),
            reference_current_a_per_m2=1.)


@pytest.mark.parametrize("backend", ["scatter2", "transfer2", "scatter4", "transfer4"])
def test_fixed_kernel_complex_derivative_duality_and_directional_finite_difference(backend):
    profile = green.SourceProfile([.03e-6, .17e-6], [[.2, 1., .4j], [.3, .2j, .1]])
    second = green.SourceProfile([.05e-6, .2e-6], [[.1j, .3, .5], [.2, 1., .4]])
    stack = green.RadiationStack(lamina.Stack(1., [(4., .22e-6)], 2.25), LAMBDA,
        reference_planes_m=(-.2e-6, .4e-6), backend=backend)
    batch = stack.evaluate(K0*np.array([[.2, .1], [1.2, .1]]), green.SourceBasis([profile, second]))
    q = np.array([[.7+.2j, -.4+.3j], [.2-.1j, .9+.4j]])
    direction = np.array([[.1+.3j, .4-.2j], [-.2+.1j, .3+.4j]])
    weights = np.array([.7, -.2, .9, 1.3])
    gradient = batch.power_gradient_q_conjugate(q, channel_weights=weights)
    b = np.einsum("kcn,kn->kc", batch.T_ohm_m, q)
    expected = np.einsum("kcn,kc->kn", batch.T_ohm_m.conj(), batch.W_per_ohm*weights*b)
    np.testing.assert_allclose(gradient, expected, rtol=2e-14, atol=1e-28)
    step = 1e-5
    objective = lambda x: np.sum(batch.apply(x).channel_power_w_m2*weights)
    finite = (objective(q+step*direction)-objective(q-step*direction))/(2*step)
    dual = 2*np.vdot(direction, gradient).real
    assert abs(finite-dual) <= 1e-7*max(abs(dual), abs(objective(q)))
    np.testing.assert_array_equal(batch.power_gradient_q_conjugate(np.zeros_like(q)), np.zeros_like(q))
    assert not gradient.flags.writeable


def test_failure_paths_do_not_drop_complex_coordinates_or_accept_wrong_kinds():
    with pytest.raises(ValueError):
        green.SourceProfile(np.array([0.+1j, 1.+0j]), np.zeros((2, 3)))
    with pytest.raises(ValueError):
        green.VerticalProfile(green.ProfileKind.ELECTRIC_FIELD, lambda z, s: np.ones((len(z), 3))).evaluate([1j])
    with pytest.raises(TypeError):
        green.source_basis_from_currents([constant(green.ProfileKind.MAGNETIC_FIELD, [1., 0., 0.])],
            reference_current_a_per_m2=1.)
    with pytest.raises(ValueError):
        green.source_basis_from_currents([constant(green.ProfileKind.ELECTRIC_CURRENT, [1., 0., 0.])],
            reference_current_a_per_m2=1.)  # unbounded source requires explicit support
