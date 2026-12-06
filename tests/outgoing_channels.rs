use lamina_core::{MaterialStack, Stack, material::Constant};
use lamina_green::{
    AngularFrequency, ChannelRegime, Complex as C, DrivenProblem, Length, LimitSide, PlanarBackend,
    ProfileQuadrature, VerticalCurrent, Z0_OHM,
};
const K0: f64 = 2. * std::f64::consts::PI / 1.55e-6;
const BACKENDS: [PlanarBackend; 4] = [
    PlanarBackend::Scatter2,
    PlanarBackend::Transfer2,
    PlanarBackend::Scatter4,
    PlanarBackend::Transfer4,
];
fn c(v: f64) -> C {
    C::new(v, 0.)
}
fn z(v: f64) -> Length<f64> {
    Length::micrometres(v)
}
fn omega() -> AngularFrequency<f64> {
    AngularFrequency::radians_per_second(K0 * 299_792_458.)
}
fn homogeneous() -> MaterialStack<C> {
    Stack::from_materials(Constant::dielectric(2.25), Constant::dielectric(2.25)).finalise()
}
fn close(a: C, b: C, scale: f64) {
    assert!((a - b).norm() / scale < 1e-10, "{a:?} != {b:?}");
}

#[test]
fn homogeneous_dipoles_match_analytic_angular_response_and_basis_fields() {
    let mut comparisons = 0;
    for q_ratio in [0., 0.4, 1.49, 1.51, 2.5] {
        for angle in [0_f64, 0.7] {
            let q = q_ratio * K0;
            let k = [q * angle.cos(), q * angle.sin()];
            let p = if q == 0. {
                [1., 0.]
            } else {
                [angle.cos(), angle.sin()]
            };
            let s = [-p[1], p[0], 0.];
            let kz = c(2.25 * K0 * K0 - q * q).sqrt();
            for backend in BACKENDS {
                let bg = DrivenProblem::new(homogeneous(), omega(), k)
                    .unwrap()
                    .compile(backend)
                    .unwrap();
                let op = bg.outgoing_channels(z(-0.6), z(0.8)).unwrap();
                for moment in [
                    [c(1.), c(0.), c(0.)],
                    [c(0.), c(1.), c(0.)],
                    [c(0.), c(0.), c(1.)],
                    [C::new(0.3, 0.2), C::new(-0.4, 0.1), C::new(0.7, -0.2)],
                ] {
                    let actual = op.electric_point(z(0.2), moment).unwrap();
                    for (side, observation, sign) in [(0, -0.6, -1.), (1, 0.8, 1.)] {
                        let wave = [c(k[0]), c(k[1]), sign * kz];
                        let dot: C = (0..3).map(|i| wave[i] * moment[i]).sum();
                        let factor = -K0 * Z0_OHM / (2. * kz)
                            * (C::i() * kz * ((observation - 0.2_f64).abs() * 1e-6)).exp();
                        let electric: [C; 3] = std::array::from_fn(|i| {
                            factor * (moment[i] - wave[i] * dot / (2.25 * K0 * K0))
                        });
                        let h = [
                            (wave[1] * electric[2] - wave[2] * electric[1]) / K0,
                            (wave[2] * electric[0] - wave[0] * electric[2]) / K0,
                            (wave[0] * electric[1] - wave[1] * electric[0]) / K0,
                        ];
                        let te: C = (0..3).map(|i| s[i] * electric[i]).sum();
                        let tm: C = (0..3).map(|i| s[i] * h[i]).sum();
                        close(actual.amplitudes_v_m[2 * side], te, Z0_OHM);
                        close(actual.amplitudes_v_m[2 * side + 1], tm, Z0_OHM);
                        for i in 0..3 {
                            let e = actual.amplitudes_v_m[2 * side]
                                * actual.channels[2 * side].electric_basis[i]
                                + actual.amplitudes_v_m[2 * side + 1]
                                    * actual.channels[2 * side + 1].electric_basis[i];
                            let hh = actual.amplitudes_v_m[2 * side]
                                * actual.channels[2 * side].impedance_scaled_magnetic_basis[i]
                                + actual.amplitudes_v_m[2 * side + 1]
                                    * actual.channels[2 * side + 1].impedance_scaled_magnetic_basis
                                        [i];
                            close(e, electric[i], Z0_OHM);
                            close(hh, h[i], Z0_OHM);
                        }
                        assert_eq!(
                            actual.channels[2 * side].regime,
                            if q_ratio < 1.5 {
                                ChannelRegime::Propagating
                            } else {
                                ChannelRegime::Evanescent
                            }
                        );
                        comparisons += 1;
                    }
                }
            }
        }
    }
    println!("homogeneous channel angular response: {comparisons} analytic six-field comparisons");
}

#[test]
fn asymmetric_interface_matches_independent_te_tm_fresnel_amplitudes() {
    let stack: MaterialStack<C> =
        Stack::from_materials(Constant::dielectric(1.), Constant::dielectric(2.25)).finalise();
    for q_ratio in [0.3, 0.9999, 1.0001, 1.2, 1.4999, 1.5001] {
        let q = q_ratio * K0;
        let ku = c(2.25 * K0 * K0 - q * q).sqrt();
        let kl = c(K0 * K0 - q * q).sqrt();
        for backend in BACKENDS {
            let bg = DrivenProblem::new(stack.clone(), omega(), [q, 0.])
                .unwrap()
                .compile(backend)
                .unwrap();
            let op = bg.outgoing_channels(z(-0.4), z(0.8)).unwrap();
            for moment in [
                [c(1.), c(0.), c(0.)],
                [c(0.), c(1.), c(0.)],
                [c(0.), c(0.), c(1.)],
            ] {
                let a = op.electric_point(z(0.3), moment).unwrap();
                let down_te = -K0 * Z0_OHM * moment[1] / (2. * ku);
                let up_te = down_te;
                let down_tm = Z0_OHM / 2. * (moment[0] + q / ku * moment[2]);
                let up_tm = Z0_OHM / 2. * (-moment[0] + q / ku * moment[2]);
                let rte = (ku - kl) / (ku + kl);
                let rtm = (ku / 2.25 - kl) / (ku / 2.25 + kl);
                for (j, down, up, r) in [(0, down_te, up_te, rte), (1, down_tm, up_tm, rtm)] {
                    let lower = down * (c(1.) + r) * (C::i() * (ku * 0.3e-6 + kl * 0.4e-6)).exp();
                    let upper =
                        up * (C::i() * ku * 0.5e-6).exp() + r * down * (C::i() * ku * 1.1e-6).exp();
                    close(a.amplitudes_v_m[j], lower, Z0_OHM + lower.norm());
                    close(a.amplitudes_v_m[2 + j], upper, Z0_OHM + upper.norm());
                }
                assert_eq!(
                    a.channels[0].regime,
                    if q_ratio < 1. {
                        ChannelRegime::Propagating
                    } else {
                        ChannelRegime::Evanescent
                    }
                );
                assert_eq!(
                    a.channels[2].regime,
                    if q_ratio < 1.5 {
                        ChannelRegime::Propagating
                    } else {
                        ChannelRegime::Evanescent
                    }
                );
            }
        }
    }
}

#[test]
fn continuous_profiles_match_independent_integrals_at_common_planes() {
    let angle = 0.7_f64;
    let q = 0.5 * K0;
    let k = [q * angle.cos(), q * angle.sin()];
    let current = [C::new(0.3, 0.2), C::new(-0.4, 0.1), C::new(0.7, -0.2)];
    let p = [angle.cos(), angle.sin()];
    let js = -p[1] * current[0] + p[0] * current[1];
    let jp = p[0] * current[0] + p[1] * current[1];
    let kz = (2.25 * K0 * K0 - q * q).sqrt();
    let sample = |_: Length<f64>, _: LimitSide| Ok(current);
    let profile = VerticalCurrent {
        support: [z(-0.15), z(0.25)],
        discontinuities: &[],
        sample: &sample,
    };
    for backend in BACKENDS {
        let bg = DrivenProblem::new(homogeneous(), omega(), k)
            .unwrap()
            .compile(backend)
            .unwrap();
        let op = bg.outgoing_channels(z(-0.6), z(0.8)).unwrap();
        let settings = ProfileQuadrature {
            relative_tolerance: 1e-10,
            absolute_tolerance_v_m: 1e-17,
            ..Default::default()
        };
        let a = op.apply_current_profile(&profile, settings).unwrap();
        for (side, observation, sign) in [(0, -0.6e-6, -1.), (1, 0.8e-6, 1.)] {
            let integral = if sign > 0. {
                ((C::i() * kz * (observation + 0.15e-6)).exp()
                    - (C::i() * kz * (observation - 0.25e-6)).exp())
                    / (C::i() * kz)
            } else {
                ((C::i() * kz * (0.25e-6 - observation)).exp()
                    - (C::i() * kz * (-0.15e-6 - observation)).exp())
                    / (C::i() * kz)
            };
            close(
                a.amplitudes_v_m[2 * side],
                -K0 * Z0_OHM * js / (2. * kz) * integral,
                Z0_OHM * 0.4e-6,
            );
            close(
                a.amplitudes_v_m[2 * side + 1],
                Z0_OHM / 2. * (-sign * jp + q / kz * current[2]) * integral,
                Z0_OHM * 0.4e-6,
            );
        }
        assert!(a.quadrature.as_ref().unwrap().evaluations <= settings.max_evaluations);
        assert!(
            op.apply_current_profile(
                &profile,
                ProfileQuadrature {
                    max_evaluations: 100,
                    ..settings
                }
            )
            .is_err()
        );
        assert!(
            bg.outgoing_channels(z(-0.1), z(0.8))
                .unwrap()
                .apply_current_profile(&profile, settings)
                .is_err()
        );
    }
}

#[test]
fn exterior_reference_shifts_are_outward_and_preserve_phase_and_decay() {
    for q in [0.5 * K0, 2. * K0] {
        let bg = DrivenProblem::new(homogeneous(), omega(), [q, 0.])
            .unwrap()
            .compile(PlanarBackend::Scatter4)
            .unwrap();
        let a = bg
            .outgoing_channels(z(-0.6), z(0.8))
            .unwrap()
            .electric_point(z(0.2), [c(0.3), c(0.7), c(0.2)])
            .unwrap();
        let b = bg
            .outgoing_channels(z(-0.9), z(1.1))
            .unwrap()
            .electric_point(z(0.2), [c(0.3), c(0.7), c(0.2)])
            .unwrap();
        for i in 0..4 {
            let delta = if i < 2 { -0.3e-6 } else { 0.3e-6 };
            close(
                b.amplitudes_v_m[i],
                a.amplitudes_v_m[i]
                    * (C::i() * a.channels[i].normal_wavevector_per_m * delta).exp(),
                Z0_OHM,
            );
        }
        assert!(
            bg.outgoing_channels(z(-0.6), z(0.1))
                .unwrap()
                .electric_point(z(0.2), [c(1.); 3])
                .is_err()
        );
    }
}

#[test]
fn finite_slab_amplitudes_match_independent_multiple_reflection_sum() {
    let d = 0.22e-6;
    let source = 0.08e-6;
    let q = 0.4 * K0;
    let inner = (4. * K0 * K0 - q * q).sqrt();
    let outer = (K0 * K0 - q * q).sqrt();
    let r = (inner - outer) / (inner + outer);
    let t = 2. * inner / (inner + outer);
    let phase = |distance: f64| (C::i() * inner * distance).exp();
    let denominator = c(1.) - r * r * phase(2. * d);
    let amplitude = -K0 * Z0_OHM / (2. * inner);
    let up = amplitude * (c(1.) + r * phase(2. * source)) / denominator;
    let down = amplitude * (c(1.) + r * phase(2. * (d - source))) / denominator;
    let expected_upper = up * t * phase(d - source) * (C::i() * outer * 0.18e-6).exp();
    let expected_lower = down * t * phase(source) * (C::i() * outer * 0.2e-6).exp();
    let stack: MaterialStack<C> =
        Stack::from_materials(Constant::dielectric(1.), Constant::dielectric(1.))
            .material_layer(Constant::dielectric(4.), z(0.22))
            .finalise();
    for backend in BACKENDS {
        let bg = DrivenProblem::new(stack.clone(), omega(), [q, 0.])
            .unwrap()
            .compile(backend)
            .unwrap();
        let response = bg
            .outgoing_channels(z(-0.2), z(0.4))
            .unwrap()
            .electric_point(z(0.08), [c(0.), c(1.), c(0.)])
            .unwrap();
        close(response.amplitudes_v_m[0], expected_lower, Z0_OHM);
        close(response.amplitudes_v_m[2], expected_upper, Z0_OHM);
        close(response.amplitudes_v_m[1], c(0.), Z0_OHM);
        close(response.amplitudes_v_m[3], c(0.), Z0_OHM);
    }
}

#[test]
fn profile_callback_failures_and_invalid_planes_remain_explicit() {
    use lamina_green::{ChannelProfileError, DrivenError, ProfileError, ProfileIntegrandError};
    let bg = DrivenProblem::new(homogeneous(), omega(), [0.4 * K0, 0.3 * K0])
        .unwrap()
        .compile(PlanarBackend::Scatter4)
        .unwrap();
    assert!(bg.outgoing_channels(z(0.1), z(0.8)).is_err());
    assert!(bg.outgoing_channels(z(-0.6), z(f64::NAN)).is_err());
    let failure = |_: Length<f64>, _: LimitSide| {
        Err(DrivenError::InvalidInput(
            "synthetic channel callback failure",
        ))
    };
    let profile = VerticalCurrent {
        support: [z(-0.15), z(0.25)],
        discontinuities: &[],
        sample: &failure,
    };
    let error = bg
        .outgoing_channels(z(-0.6), z(0.8))
        .unwrap()
        .apply_current_profile(&profile, ProfileQuadrature::default())
        .unwrap_err();
    match error {
        ChannelProfileError::Profile(ProfileError::Quadrature(e)) => assert!(matches!(
            *e,
            quad_rs::IntegratorError::User(ProfileIntegrandError::Source(
                DrivenError::InvalidInput("synthetic channel callback failure")
            ))
        )),
        e => panic!("lost source failure: {e:?}"),
    }
}

#[test]
fn magnetic_exterior_te_amplitude_and_basis_keep_mu_factors() {
    let epsilon = 2.25;
    let mu = 1.5;
    let q = 0.4 * K0;
    let kz = (epsilon * mu * K0 * K0 - q * q).sqrt();
    let stack: MaterialStack<C> =
        Stack::from_materials(Constant::new(epsilon, mu), Constant::new(epsilon, mu)).finalise();
    for backend in BACKENDS {
        let bg = DrivenProblem::new(stack.clone(), omega(), [q, 0.])
            .unwrap()
            .compile(backend)
            .unwrap();
        let a = bg
            .outgoing_channels(z(-0.6), z(0.8))
            .unwrap()
            .electric_point(z(0.2), [c(0.), c(1.), c(0.)])
            .unwrap();
        let expected = -K0 * Z0_OHM * mu / (2. * kz) * (C::i() * kz * 0.6e-6).exp();
        close(a.amplitudes_v_m[2], expected, Z0_OHM);
        close(
            a.channels[2].impedance_scaled_magnetic_basis[0],
            c(-kz / (K0 * mu)),
            1.,
        );
        close(
            a.channels[2].impedance_scaled_magnetic_basis[2],
            c(q / (K0 * mu)),
            1.,
        );
    }
}
