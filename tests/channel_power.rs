use lamina_core::{MaterialStack, Stack, material::Constant};
use lamina_green::{
    AngularFrequency, ChannelRegime, Complex as C, DrivenError, DrivenProblem, Length, LimitSide,
    PlanarBackend, PowerAccounting, ProfileQuadrature, VerticalCurrent, Z0_OHM,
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
fn homogeneous(mu: f64) -> MaterialStack<C> {
    Stack::from_materials(Constant::new(2.25, mu), Constant::new(2.25, mu)).finalise()
}
fn flux(e: [C; 3], h: [C; 3]) -> f64 {
    (e[0] * h[1].conj() - e[1] * h[0].conj()).re / 2.
}
fn close(a: f64, b: f64, scale: f64) {
    assert!(
        (a - b).abs() <= 1e-9 * scale,
        "{a:e} != {b:e}, scale={scale:e}"
    );
}

#[test]
fn exterior_power_matches_direct_poynting_with_asymmetric_light_cones() {
    let stack: MaterialStack<C> =
        Stack::from_materials(Constant::dielectric(1.), Constant::dielectric(2.25))
            .material_layer(Constant::dielectric(4.), z(0.22))
            .finalise();
    let mut comparisons = 0;
    for q in [
        0.,
        0.8 * K0,
        0.9999 * K0,
        1.0001 * K0,
        1.2 * K0,
        1.4999 * K0,
        1.5001 * K0,
        2.5 * K0,
    ] {
        for backend in BACKENDS {
            let bg = DrivenProblem::new(stack.clone(), omega(), [0.8 * q, 0.6 * q])
                .unwrap()
                .compile(backend)
                .unwrap();
            let channels = bg.outgoing_channels(z(-0.2), z(0.4)).unwrap();
            let power = channels.power_operator().unwrap();
            let moment = [C::new(0.2, 0.1), C::new(0.7, -0.3), C::new(-0.1, 0.5)];
            let result = power.electric_point(z(0.1), moment).unwrap();
            let point = bg.electric_point(z(0.1), moment).unwrap();
            for (index, position, side, sign) in [
                (0, -0.2, LimitSide::Below, -1.),
                (1, 0.4, LimitSide::Above, 1.),
            ] {
                let field = point.field_limit(z(position), side).unwrap();
                let expected = sign * flux(field.electric_fourier_v_m, field.magnetic_fourier_a_m);
                let actual = if index == 0 {
                    result.exterior_power.lower_w_m2()
                } else {
                    result.exterior_power.upper_w_m2()
                };
                close(actual, expected, Z0_OHM + expected.abs());
                for j in 2 * index..2 * index + 2 {
                    assert!(result.exterior_power.channel_w_m2[j] >= 0.);
                    if result.response.channels[j].regime == ChannelRegime::Evanescent {
                        assert_eq!(power.flux_weights_per_ohm()[j], 0.);
                        assert_eq!(result.exterior_power.channel_w_m2[j], 0.);
                    }
                }
                comparisons += 1;
            }
            assert_eq!(
                result.exterior_power.accounting,
                PowerAccounting::LowerUpperPropagatingExteriorsOnly
            );
        }
    }
    println!("power versus direct Poynting: {comparisons} exterior comparisons");
}

#[test]
fn complex_moment_scaling_and_flux_mu_factors_are_physical() {
    for backend in BACKENDS {
        let bg = DrivenProblem::new(homogeneous(1.5), omega(), [0.4 * K0, 0.3 * K0])
            .unwrap()
            .compile(backend)
            .unwrap();
        let channels = bg.outgoing_channels(z(-0.2), z(0.4)).unwrap();
        let power = channels.power_operator().unwrap();
        let kappa = (2.25 * 1.5 * K0 * K0 - 0.25 * K0 * K0).sqrt();
        let w = power.flux_weights_per_ohm();
        close(w[0], kappa / (2. * K0 * Z0_OHM * 1.5), 1. / Z0_OHM);
        close(w[1], kappa / (2. * K0 * Z0_OHM * 2.25), 1. / Z0_OHM);
        let moment = [c(0.2), c(0.7), c(0.3)];
        let a = power.electric_point(z(0.1), moment).unwrap();
        for alpha in [C::new(-2., 3.), C::new(0., 1.), c(1e-12)] {
            let b = power
                .electric_point(z(0.1), moment.map(|v| alpha * v))
                .unwrap();
            for i in 0..4 {
                close(
                    b.exterior_power.channel_w_m2[i],
                    alpha.norm_sqr() * a.exterior_power.channel_w_m2[i],
                    alpha.norm_sqr() * Z0_OHM,
                );
            }
        }
        assert!(matches!(
            power.evaluate_amplitudes([c(f64::NAN); 4]),
            Err(DrivenError::InvalidInput(_))
        ));
        assert!(matches!(
            power.evaluate_amplitudes([c(f64::MAX); 4]),
            Err(DrivenError::NonFiniteResult)
        ));
    }
}

#[test]
fn lossless_slab_tangential_source_work_matches_total_outward_power() {
    let stack: MaterialStack<C> =
        Stack::from_materials(Constant::dielectric(1.), Constant::dielectric(1.))
            .material_layer(Constant::dielectric(4.), z(0.22))
            .finalise();
    for backend in BACKENDS {
        let bg = DrivenProblem::new(stack.clone(), omega(), [0.4 * K0, 0.3 * K0])
            .unwrap()
            .compile(backend)
            .unwrap();
        let channels = bg.outgoing_channels(z(-0.2), z(0.4)).unwrap();
        let power = channels.power_operator().unwrap();
        // Tangential sheet work is unambiguous: no normal contact self-product.
        let moment = [C::new(0.2, 0.1), C::new(0.7, -0.3), c(0.)];
        let result = power.electric_point(z(0.1), moment).unwrap();
        let source = bg.electric_point(z(0.1), moment).unwrap();
        let field = source.field_limit(z(0.1), LimitSide::Above).unwrap();
        let work = -0.5
            * (0..2)
                .map(|i| field.electric_fourier_v_m[i] * moment[i].conj())
                .sum::<C>()
                .re;
        close(result.exterior_power.total_w_m2(), work, Z0_OHM);
    }
}

#[test]
fn continuous_te_profile_has_analytic_work_and_quadratic_power() {
    let q = 0.5 * K0;
    let kappa = (2.25 * K0 * K0 - q * q).sqrt();
    let width = 0.4e-6;
    let current = C::new(0.4, 0.3);
    let analytic_work = K0 * Z0_OHM / (4. * kappa)
        * current.norm_sqr()
        * (2. * (kappa * width / 2.).sin() / kappa).powi(2);
    for backend in BACKENDS {
        let bg = DrivenProblem::new(homogeneous(1.), omega(), [q, 0.])
            .unwrap()
            .compile(backend)
            .unwrap();
        let channels = bg.outgoing_channels(z(-0.6), z(0.8)).unwrap();
        let power = channels.power_operator().unwrap();
        let sample = |_: Length<f64>, _: LimitSide| Ok([c(0.), current, c(0.)]);
        let profile = VerticalCurrent {
            support: [z(-0.15), z(0.25)],
            discontinuities: &[],
            sample: &sample,
        };
        let settings = ProfileQuadrature {
            relative_tolerance: 1e-10,
            absolute_tolerance_v_m: 1e-17,
            ..Default::default()
        };
        let a = power.apply_current_profile(&profile, settings).unwrap();
        close(
            a.exterior_power.total_w_m2(),
            analytic_work,
            Z0_OHM * width * width,
        );
        assert_eq!(a.exterior_power.channel_w_m2[1], 0.);
        assert_eq!(a.exterior_power.channel_w_m2[3], 0.);
        let alpha = C::new(-2., 3.);
        let scaled = |_: Length<f64>, _: LimitSide| Ok([c(0.), alpha * current, c(0.)]);
        let b = power
            .apply_current_profile(
                &VerticalCurrent {
                    sample: &scaled,
                    ..profile
                },
                settings,
            )
            .unwrap();
        close(
            b.exterior_power.total_w_m2(),
            alpha.norm_sqr() * analytic_work,
            alpha.norm_sqr() * Z0_OHM * width * width,
        );
        assert!(a.response.quadrature.is_some());
    }
}

#[test]
fn projected_nonorthogonal_profile_gram_is_hermitian_psd_and_covariant() {
    use nalgebra::{SMatrix, SVector};
    let bg = DrivenProblem::new(homogeneous(1.), omega(), [0.4 * K0, 0.3 * K0])
        .unwrap()
        .compile(PlanarBackend::Scatter4)
        .unwrap();
    let channels = bg.outgoing_channels(z(-0.6), z(0.8)).unwrap();
    let power = channels.power_operator().unwrap();
    let settings = ProfileQuadrature {
        relative_tolerance: 1e-10,
        absolute_tolerance_v_m: 1e-17,
        ..Default::default()
    };
    let mut b = SMatrix::<C, 4, 3>::zeros();
    for column in 0..3 {
        let sample = |position: Length<f64>, _: LimitSide| {
            let x = position.as_centimetres() * 0.01 / 0.4e-6;
            let f = match column {
                0 => c(1.),
                1 => C::new(x, 0.3),
                _ => c(1.) + C::i() * C::new(x, 0.3),
            };
            Ok([c(0.), f, c(0.)])
        };
        let profile = VerticalCurrent {
            support: [z(-0.15), z(0.25)],
            discontinuities: &[],
            sample: &sample,
        };
        let result = power.apply_current_profile(&profile, settings).unwrap();
        for row in 0..4 {
            b[(row, column)] = result.response.amplitudes_v_m[row];
        }
    }
    let weights = power.flux_weights_per_ohm();
    let w = SMatrix::<C, 4, 4>::from_diagonal(&SVector::<C, 4>::from_fn(|i, _| c(weights[i])));
    let r = b.adjoint() * w * b;
    let scale = r.norm();
    assert!(scale > 0.);
    let mut entries = Vec::new();
    for i in 0..3 {
        for j in 0..3 {
            entries.push(format!("{:e}", r[(i, j)].re));
            entries.push(format!("{:e}", r[(i, j)].im));
        }
    }
    println!("projected_gram_matrix,{}", entries.join(","));
    assert!((r - r.adjoint()).norm() / scale < 128. * f64::EPSILON);
    // The third profile is exactly first + i*second: test the known null vector.
    let null = SVector::<C, 3>::new(c(-1.), -C::i(), c(1.));
    assert!((r * null).norm() / scale < 1e-9);
    for i in 0..12 {
        let q = SVector::<C, 3>::new(
            C::new(0.2 * i as f64, 0.3),
            C::new(-0.4, 0.1 * i as f64),
            c(0.7),
        );
        let quadratic = (q.adjoint() * r * q)[0];
        assert!(quadratic.re >= -128. * f64::EPSILON * scale * q.norm_squared());
        assert!(quadratic.im.abs() / scale < 1e-12);
        let direct = power
            .evaluate_amplitudes(std::array::from_fn(|j| (b * q)[j]))
            .unwrap()
            .total_w_m2();
        close(quadratic.re, direct, scale * q.norm_squared());
    }
    let a = SMatrix::<C, 3, 3>::new(
        c(1.),
        C::i(),
        c(0.2),
        c(0.3),
        c(1.2),
        C::new(0.2, 0.1),
        c(0.),
        c(0.4),
        c(1.),
    );
    let transformed = b * a;
    let rp = transformed.adjoint() * w * transformed;
    assert!((rp - a.adjoint() * r * a).norm() / scale < 1e-12);
}

#[test]
fn integrated_dipole_radiation_matches_analytic_total_and_quadrature_refinement() {
    let fixture: Vec<(usize, f64, f64)> = include_str!("fixtures/power_quadrature.csv")
        .lines()
        .filter(|s| !s.starts_with('#') && !s.is_empty())
        .map(|line| {
            let v: Vec<_> = line.split(',').collect();
            (
                v[0].parse().unwrap(),
                v[1].parse().unwrap(),
                v[2].parse().unwrap(),
            )
        })
        .collect();
    let dipole = 1e-29;
    let speed = 299_792_458_f64;
    let frequency = K0 * speed;
    let index = 1.5;
    // Angular integral of the independently known homogeneous dipole response.
    let expected = index * Z0_OHM * speed.powi(2) * K0.powi(4) * dipole * dipole
        / (12. * std::f64::consts::PI);
    for backend in BACKENDS {
        for axis in [0, 2] {
            let mut moment = [c(0.); 3];
            moment[axis] = -C::i() * frequency * dipole;
            let mut results = Vec::new();
            for order in [8, 16] {
                let mut total = 0.;
                for &(_, node, weight) in fixture.iter().filter(|r| r.0 == order) {
                    let theta = (node + 1.) * std::f64::consts::PI / 4.;
                    let q = index * K0 * theta.sin();
                    let measure = (index * K0).powi(2)
                        * theta.sin()
                        * theta.cos()
                        * weight
                        * std::f64::consts::PI
                        / 4.;
                    for j in 0..8 {
                        let phi = j as f64 * std::f64::consts::TAU / 8.;
                        let bg = DrivenProblem::new(
                            homogeneous(1.),
                            omega(),
                            [q * phi.cos(), q * phi.sin()],
                        )
                        .unwrap()
                        .compile(backend)
                        .unwrap();
                        let channels = bg.outgoing_channels(z(-0.1), z(0.3)).unwrap();
                        let power = channels
                            .power_operator()
                            .unwrap()
                            .electric_point(z(0.1), moment)
                            .unwrap();
                        total += power.exterior_power.total_w_m2() * measure
                            / (8. * std::f64::consts::TAU);
                    }
                }
                close(total, expected, expected);
                results.push(total);
            }
            close(results[0], results[1], expected);
            println!(
                "dipole integral {backend:?} axis {axis}: {} W; analytic {expected:e} W",
                results[1]
            );
        }
    }
}
