use lamina_core::{MaterialStack, Stack, material::Constant};
use lamina_green::{
    AngularFrequency, Complex as C, DrivenError, DrivenProblem, Length, LimitSide, PlanarBackend,
    ProfileQuadrature, VerticalCurrent, Z0_OHM,
};
const K0: f64 = 2. * std::f64::consts::PI / 1.55e-6;
const BACKENDS: [PlanarBackend; 4] = [
    PlanarBackend::Transfer2,
    PlanarBackend::Scatter2,
    PlanarBackend::Transfer4,
    PlanarBackend::Scatter4,
];
#[test]
fn threshold_refusal_and_resolved_one_sided_green_values() {
    let threshold = 1.5 * K0;
    for backend in BACKENDS {
        assert!(
            DrivenProblem::new(homogeneous(), omega(), [threshold, 0.])
                .unwrap()
                .compile(backend)
                .is_err(),
            "{backend:?} accepted exact threshold"
        );
        for delta in [-1e-3, -1e-4, 1e-4, 1e-3] {
            let q = threshold * (1. + delta);
            let background = DrivenProblem::new(homogeneous(), omega(), [q, 0.])
                .unwrap()
                .compile(backend)
                .unwrap();
            let g = background.spectral_green().at(z(0.2), z(0.6)).unwrap();
            let kz = c(2.25 * K0 * K0 - q * q).sqrt();
            let expected = C::i() * (C::i() * kz * 0.4e-6).exp() / (2. * kz);
            assert!(
                (g.regular_m[1][1] - expected).norm() / expected.norm() < 1e-10,
                "{backend:?} delta={delta}"
            );
        }
    }
}
fn c(x: f64) -> C {
    C::new(x, 0.)
}
fn z(x: f64) -> Length<f64> {
    Length::micrometres(x)
}
fn omega() -> AngularFrequency<f64> {
    AngularFrequency::radians_per_second(K0 * 299_792_458.)
}
fn homogeneous() -> MaterialStack<C> {
    Stack::from_materials(Constant::dielectric(2.25), Constant::dielectric(2.25)).finalise()
}

#[test]
fn homogeneous_dyad_matches_independent_analytic_tensor_and_contact() {
    for k in [[0., 0.], [0.4 * K0, 0.3 * K0], [2. * K0, 1.5 * K0]] {
        let kz = c(2.25 * K0 * K0 - k[0] * k[0] - k[1] * k[1]).sqrt();
        for backend in BACKENDS {
            let bg = DrivenProblem::new(homogeneous(), omega(), k)
                .unwrap()
                .compile(backend)
                .unwrap();
            let green = bg.spectral_green();
            for observation in [-0.3, 0.6] {
                let dyad = green.at(z(0.2), z(observation)).unwrap();
                let sign = if observation > 0.2 { 1. } else { -1. };
                let wave = [c(k[0]), c(k[1]), kz * sign];
                let scalar = C::i() * (C::i() * kz * ((observation - 0.2_f64).abs() * 1e-6)).exp()
                    / (2. * kz);
                for i in 0..3 {
                    for j in 0..3 {
                        let expected = scalar
                            * (c(if i == j { 1. } else { 0. })
                                - wave[i] * wave[j] / (2.25 * K0 * K0));
                        assert!((dyad.regular_m[i][j] - expected).norm() * K0 < 1e-10);
                        let contact = if i == 2 && j == 2 {
                            -1. / (2.25 * K0 * K0)
                        } else {
                            0.
                        };
                        assert!(
                            (dyad.contact_coefficient_m2[i][j] - contact).norm() * K0 * K0 < 1e-10
                        );
                    }
                }
                assert!(dyad.minimum_matching_margin > 0.);
            }
        }
    }
}

#[test]
fn dyad_action_matches_driven_response_for_complex_moments() {
    let stack: MaterialStack<C> =
        Stack::from_materials(Constant::dielectric(1.), Constant::dielectric(2.25))
            .material_layer(Constant::dielectric(4.), z(0.23))
            .finalise();
    let moment = [C::new(0.2, 0.7), C::new(-0.1, 0.4), C::new(0.8, -0.3)];
    for backend in BACKENDS {
        let bg = DrivenProblem::new(stack.clone(), omega(), [0.4 * K0, 0.3 * K0])
            .unwrap()
            .compile(backend)
            .unwrap();
        let dyad = bg.spectral_green().at(z(0.1), z(0.4)).unwrap();
        let actual = dyad.regular_electric_from_moment(moment).unwrap();
        let expected = bg
            .electric_point(z(0.1), moment)
            .unwrap()
            .field_at(z(0.4))
            .unwrap();
        for (a, b) in actual.into_iter().zip(expected.electric_fourier_v_m) {
            assert!((a - b).norm() / Z0_OHM < 1e-10);
        }
        assert!(matches!(
            dyad.regular_electric_from_moment([c(f64::NAN); 3]),
            Err(DrivenError::InvalidInput(_))
        ));
    }
}

#[test]
fn reciprocal_dyad_and_explicit_interface_limits() {
    let stack: MaterialStack<C> =
        Stack::from_materials(Constant::dielectric(1.), Constant::dielectric(2.25))
            .material_layer(Constant::dielectric(4.), z(0.23))
            .finalise();
    for backend in BACKENDS {
        let a = DrivenProblem::new(stack.clone(), omega(), [0.4 * K0, 0.3 * K0])
            .unwrap()
            .compile(backend)
            .unwrap();
        let b = DrivenProblem::new(stack.clone(), omega(), [-0.4 * K0, -0.3 * K0])
            .unwrap()
            .compile(backend)
            .unwrap();
        let g = a.spectral_green().at(z(0.1), z(0.4)).unwrap();
        let h = b.spectral_green().at(z(0.4), z(0.1)).unwrap();
        for i in 0..3 {
            for j in 0..3 {
                assert!((g.regular_m[i][j] - h.regular_m[j][i]).norm() * K0 < 1e-9);
            }
        }
        let green = a.spectral_green();
        assert!(matches!(
            green.at(z(0.1), z(0.)),
            Err(DrivenError::InterfaceLimitRequired)
        ));
        assert!(matches!(
            green.at(z(0.), z(0.4)),
            Err(DrivenError::InterfaceLimitRequired)
        ));
        let upper = green.at_limit(z(0.1), z(0.), LimitSide::Above).unwrap();
        let lower = green.at_limit(z(0.1), z(0.), LimitSide::Below).unwrap();
        for j in 0..3 {
            for i in 0..2 {
                assert!((upper.regular_m[i][j] - lower.regular_m[i][j]).norm() * K0 < 1e-10);
            }
            assert!((4. * upper.regular_m[2][j] - lower.regular_m[2][j]).norm() * K0 < 1e-10);
        }
    }
}

#[test]
fn coincident_regular_limits_are_distinct_from_contact_distribution() {
    for backend in BACKENDS {
        let k = [0.4 * K0, 0.3 * K0];
        let bg = DrivenProblem::new(homogeneous(), omega(), k)
            .unwrap()
            .compile(backend)
            .unwrap();
        let green = bg.spectral_green();
        assert!(matches!(
            green.at(z(0.2), z(0.2)),
            Err(DrivenError::SourceLimitRequired)
        ));
        let upper = green.at_limit(z(0.2), z(0.2), LimitSide::Above).unwrap();
        let lower = green.at_limit(z(0.2), z(0.2), LimitSide::Below).unwrap();
        for (i, ki) in k.into_iter().enumerate() {
            let jump = Z0_OHM * ki / (K0 * 2.25) / green.electric_prefactor();
            assert!((upper.regular_m[i][2] - lower.regular_m[i][2] - jump).norm() * K0 < 1e-10);
        }
        assert_eq!(upper.contact_coefficient_m2, lower.contact_coefficient_m2);
    }
}

#[test]
fn green_profile_action_preserves_the_driven_contact_and_quadrature_contract() {
    let bg = DrivenProblem::new(homogeneous(), omega(), [0.4 * K0, 0.3 * K0])
        .unwrap()
        .compile(PlanarBackend::Scatter4)
        .unwrap();
    let sample = |_: Length<f64>, _: LimitSide| Ok([C::new(0.2, 0.1), c(0.4), c(0.8)]);
    let profile = VerticalCurrent {
        support: [z(-0.1), z(0.3)],
        discontinuities: &[],
        sample: &sample,
    };
    let settings = ProfileQuadrature::default();
    let expected = bg.apply_profile(&profile, z(0.1), settings).unwrap();
    let actual = bg
        .spectral_green()
        .apply_current_profile(&profile, z(0.1), settings)
        .unwrap();
    assert_eq!(
        actual.fields.electric_fourier_v_m,
        expected.fields.electric_fourier_v_m
    );
    assert_eq!(
        actual.contact_electric_fourier_v_m,
        expected.contact_electric_fourier_v_m
    );
    assert_eq!(
        actual.quadrature_evaluations,
        expected.quadrature_evaluations
    );
    assert!(actual.contact_electric_fourier_v_m[2].norm() > 0.);
}
