use lamina_core::{Stack, material::Constant};
use lamina_green::{
    AngularFrequency, Complex as C, DrivenProblem, GreenProjectionQuadrature, Length,
    ObservationBasis, ObservationProfile, Pairing, PlanarBackend, SourceBasis, SourceProfile,
};
fn z(x: f64) -> Length<f64> {
    Length::centimetres(x * 100.)
}
fn source(a: f64, b: f64, v: [C; 3]) -> SourceProfile {
    SourceProfile::piecewise_linear(vec![z(a), z(b)], vec![v; 2]).unwrap()
}
fn background(backend: PlanarBackend) -> lamina_green::CompiledBackground {
    let stack =
        Stack::from_materials(Constant::dielectric(2.25), Constant::dielectric(2.25)).finalise();
    DrivenProblem::new(
        stack,
        AngularFrequency::radians_per_second(2. * std::f64::consts::PI / 1.55e-6 * 299_792_458.),
        [0., 0.],
    )
    .unwrap()
    .compile(backend)
    .unwrap()
}
#[test]
fn observation_role_has_directed_interfaces_and_zero_gaps() {
    use lamina_green::LimitSide::{Above, Below};
    let v = |a| [C::new(a, 0.); 3];
    let obs = ObservationProfile::piecewise_linear_segments(vec![
        (vec![z(0.), z(1e-6)], vec![v(1.); 2]),
        (vec![z(1e-6), z(2e-6)], vec![v(2.); 2]),
        (vec![z(3e-6), z(4e-6)], vec![v(3.); 2]),
    ])
    .unwrap();
    for (at, side, expected) in [
        (0., Below, 0.),
        (0., Above, 1.),
        (1e-6, Below, 1.),
        (1e-6, Above, 2.),
        (2.5e-6, Above, 0.),
        (4e-6, Above, 0.),
    ] {
        assert_eq!(obs.evaluate(z(at), side).unwrap(), v(expected));
    }
}
#[test]
fn homogeneous_longitudinal_contact_is_integrated_once_on_all_backends() {
    let psi = [C::new(0., 0.), C::new(0., 0.), C::new(0.7, 0.3)];
    let phi = [C::new(0., 0.), C::new(0., 0.), C::new(-0.2, 0.9)];
    let sources = SourceBasis::new(vec![source(0., 0.4e-6, psi)]).unwrap();
    let obs = ObservationBasis::new(vec![ObservationProfile::from_dimensionless_shape(source(
        0.1e-6, 0.6e-6, phi,
    ))])
    .unwrap();
    let k0 = 2. * std::f64::consts::PI / 1.55e-6;
    let exact = -C::i() * lamina_green::Z0_OHM / (k0 * 2.25) * 0.3e-6 * phi[2].conj() * psi[2];
    for backend in [
        PlanarBackend::Scatter2,
        PlanarBackend::Transfer2,
        PlanarBackend::Scatter4,
        PlanarBackend::Transfer4,
    ] {
        let bg = background(backend);
        let p = bg
            .project_electric_green(
                &sources,
                &obs,
                Pairing::SesquilinearL2,
                GreenProjectionQuadrature::default(),
            )
            .unwrap();
        assert!((p.current_response_ohm_m2()[0] - exact).norm() < exact.norm() * 1e-10);
        // Dropping contact predicts zero at normal incidence: the independent analytic reference rejects it.
        assert!(exact.norm() > 1e-15);
        let g = p.green_matrix_m3().unwrap()[0];
        assert!((g + 0.3e-6 * phi[2].conj() * psi[2] / (2.25 * k0 * k0)).norm() < g.norm() * 1e-10);
        let q = C::new(0.2, 0.7);
        assert!((p.apply(&[q]).unwrap()[0] - exact * q).norm() < exact.norm() * 1e-10);
        assert!(p.apply(&[]).is_err());
        assert!(p.evidence[0].minimum_matching_margin.is_none());
    }
}
#[test]
fn transverse_projection_agrees_with_closed_form_and_complex_basis_covariance() {
    let zero = C::new(0., 0.);
    let a = C::new(0.7, 0.4);
    let b = C::new(-0.3, 0.8);
    let sources = SourceBasis::new(vec![
        source(0., 0.3e-6, [zero, a, zero]),
        source(0., 0.3e-6, [zero, b, zero]),
    ])
    .unwrap();
    let weights = [C::new(0.2, -0.7), C::new(0.9, 0.1)];
    let obs = ObservationBasis::new(
        weights
            .map(|v| {
                ObservationProfile::from_dimensionless_shape(source(
                    0.4e-6,
                    0.6e-6,
                    [zero, v, zero],
                ))
            })
            .to_vec(),
    )
    .unwrap();
    let k0 = 2. * std::f64::consts::PI / 1.55e-6;
    let kappa = 1.5 * k0;
    let integral = |lo: f64, hi: f64, sign: f64| {
        ((C::i() * sign * kappa * hi).exp() - (C::i() * sign * kappa * lo).exp())
            / (C::i() * sign * kappa)
    };
    let exact = -k0 * lamina_green::Z0_OHM / (2. * kappa)
        * integral(0.4e-6, 0.6e-6, 1.)
        * integral(0., 0.3e-6, -1.);
    let bg = background(PlanarBackend::Scatter4);
    let p = bg
        .project_electric_green(
            &sources,
            &obs,
            Pairing::SesquilinearL2,
            GreenProjectionQuadrature::default(),
        )
        .unwrap();
    for (m, weight) in weights.iter().enumerate() {
        for n in 0..2 {
            let expected = weight.conj() * [a, b][n] * exact;
            assert!(
                (p.current_response_ohm_m2()[m * 2 + n] - expected).norm() < 1e-8 * expected.norm()
            );
        }
    }
    assert!(p.evidence[2].reused_field_samples > 0);
    let mixing = [C::new(0.1, 0.4), C::new(-0.6, 0.2)];
    let transformed = SourceBasis::new(vec![source(
        0.,
        0.3e-6,
        [zero, a * mixing[0] + b * mixing[1], zero],
    )])
    .unwrap();
    let single = bg
        .project_electric_green(
            &transformed,
            &obs,
            Pairing::SesquilinearL2,
            GreenProjectionQuadrature::default(),
        )
        .unwrap();
    let direct = p.apply(&mixing).unwrap();
    let streamed = bg
        .apply_electric_projected(
            &sources,
            &obs,
            &mixing,
            Pairing::SesquilinearL2,
            GreenProjectionQuadrature::default(),
        )
        .unwrap();
    for (a, b) in direct.iter().zip(streamed.electric_v_m2) {
        assert!((*a - b).norm() < a.norm() * 1e-8);
    }
    for (i, v) in direct.iter().enumerate() {
        assert!((*v - single.current_response_ohm_m2()[i]).norm() < v.norm() * 1e-8);
    }
    let invalid = GreenProjectionQuadrature {
        max_source_evaluations_per_pair: 1,
        ..Default::default()
    };
    assert!(
        bg.project_electric_green(&sources, &obs, Pairing::SesquilinearL2, invalid)
            .is_err()
    );
}
