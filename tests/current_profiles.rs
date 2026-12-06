use lamina_core::{MaterialStack, Stack, material::Constant};
use lamina_green::{
    AngularFrequency, Complex as C, DrivenError, DrivenProblem, FieldSample, Length, LimitSide,
    PlanarBackend, ProfileError, ProfileIntegrandError, ProfileQuadrature, VerticalCurrent, Z0_OHM,
};

const K0: f64 = 2. * std::f64::consts::PI / 1.55e-6;
fn z(v: f64) -> Length<f64> {
    Length::micrometres(v)
}
fn c(v: f64) -> C {
    C::new(v, 0.)
}
fn settings() -> ProfileQuadrature {
    ProfileQuadrature {
        relative_tolerance: 1e-10,
        absolute_tolerance_v_m: 1e-17,
        ..Default::default()
    }
}
fn problem() -> DrivenProblem<lamina_core::material::MaterialHandle<C>> {
    let stack: MaterialStack<C> =
        Stack::from_materials(Constant::dielectric(2.25), Constant::dielectric(2.25)).finalise();
    DrivenProblem::new(
        stack,
        AngularFrequency::radians_per_second(K0 * 299_792_458.),
        [0.4 * K0, 0.3 * K0],
    )
    .unwrap()
}
fn norm(v: [C; 3]) -> f64 {
    v.into_iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt()
}
fn compare(a: &FieldSample, b: &FieldSample, scale: f64, tol: f64) {
    for i in 0..3 {
        assert!(
            (a.electric_fourier_v_m[i] - b.electric_fourier_v_m[i]).norm() / scale < tol,
            "E error {:?} {:?}",
            a,
            b
        );
        assert!(
            Z0_OHM * (a.magnetic_fourier_a_m[i] - b.magnetic_fourier_a_m[i]).norm() / scale < tol,
            "H error {:?} {:?}",
            a,
            b
        );
    }
}
fn analytic_constant(
    lo: f64,
    hi: f64,
    observation: f64,
    current: [C; 3],
    contact: bool,
) -> FieldSample {
    let q = [0.4 * K0, 0.3 * K0];
    let kz = (2.25 * K0 * K0 - q[0] * q[0] - q[1] * q[1]).sqrt();
    let mut e = [c(0.); 3];
    let mut h = e;
    for (sign, a, b) in [
        (1., lo, hi.min(observation)),
        (-1., lo.max(observation), hi),
    ] {
        if a >= b {
            continue;
        }
        let integral = if sign > 0. {
            ((C::i() * kz * (observation - a)).exp() - (C::i() * kz * (observation - b)).exp())
                / (C::i() * kz)
        } else {
            ((C::i() * kz * (b - observation)).exp() - (C::i() * kz * (a - observation)).exp())
                / (C::i() * kz)
        };
        let wave = [q[0], q[1], sign * kz];
        let dot: C = (0..3).map(|i| wave[i] * current[i]).sum();
        let ee: [C; 3] = std::array::from_fn(|i| {
            -K0 * Z0_OHM / (2. * kz) * integral * (current[i] - wave[i] * dot / (2.25 * K0 * K0))
        });
        let hh = [
            (wave[1] * ee[2] - wave[2] * ee[1]) / (K0 * Z0_OHM),
            (wave[2] * ee[0] - wave[0] * ee[2]) / (K0 * Z0_OHM),
            (wave[0] * ee[1] - wave[1] * ee[0]) / (K0 * Z0_OHM),
        ];
        for i in 0..3 {
            e[i] += ee[i];
            h[i] += hh[i];
        }
    }
    if contact {
        e[2] += -C::i() * Z0_OHM * current[2] / (K0 * 2.25);
    }
    FieldSample {
        electric_fourier_v_m: e,
        magnetic_fourier_a_m: h,
        attenuation_underflow_possible: false,
    }
}

#[test]
fn constant_volume_current_matches_closed_form_inside_and_outside_all_backends() {
    let p = problem();
    let current = [C::new(0.3, 0.2), C::new(-0.4, 0.1), C::new(0.7, -0.2)];
    let sample = |_: Length<f64>, _: LimitSide| Ok(current);
    let profile = VerticalCurrent {
        support: [z(-0.15), z(0.25)],
        discontinuities: &[],
        sample: &sample,
    };
    let mut comparisons = 0;
    for backend in [
        PlanarBackend::Transfer2,
        PlanarBackend::Scatter2,
        PlanarBackend::Transfer4,
        PlanarBackend::Scatter4,
    ] {
        let background = p.compile(backend).unwrap();
        for observation in [-0.6, 0.1, 0.8] {
            let f = background
                .apply_profile(&profile, z(observation), settings())
                .unwrap();
            let expected = analytic_constant(
                -0.15e-6,
                0.25e-6,
                observation * 1e-6,
                current,
                observation == 0.1,
            );
            compare(&f.fields, &expected, Z0_OHM * norm(current) * 0.4e-6, 1e-9);
            assert!(f.quadrature_evaluations > 0 && f.quadrature_evaluations <= 5000);
            assert!(f.split_positions_m.contains(&0.));
            if observation == 0.1 {
                assert!(f.contact_electric_fourier_v_m[2].norm() > 0.);
            }
            comparisons += 1;
        }
    }
    println!("analytic continuous current: {comparisons} six-field comparisons");
}

#[test]
fn declared_profile_discontinuity_has_explicit_local_contact_limits() {
    let background = problem().compile(PlanarBackend::Scatter4).unwrap();
    let left = [c(0.2), c(0.3), c(0.4)];
    let right = [c(-0.1), c(0.7), c(-0.2)];
    let position = z(0.05);
    let split = position.as_centimetres();
    let sample = |z: Length<f64>, side: LimitSide| {
        Ok(
            if z.as_centimetres() < split
                || (z.as_centimetres() == split && matches!(side, LimitSide::Below))
            {
                left
            } else {
                right
            },
        )
    };
    let discontinuities = [position];
    let profile = VerticalCurrent {
        support: [z(-0.15), z(0.25)],
        discontinuities: &discontinuities,
        sample: &sample,
    };
    assert!(matches!(
        background.apply_profile(&profile, position, settings()),
        Err(ProfileError::LimitRequired)
    ));
    let above = background
        .apply_profile_limit(&profile, position, LimitSide::Above, settings())
        .unwrap();
    let below = background
        .apply_profile_limit(&profile, position, LimitSide::Below, settings())
        .unwrap();
    let expected = -C::i() * Z0_OHM * (right[2] - left[2]) / (K0 * 2.25);
    assert!(
        ((above.fields.electric_fourier_v_m[2] - below.fields.electric_fourier_v_m[2]) - expected)
            .norm()
            / (Z0_OHM * 0.4e-6)
            < 1e-9
    );
    for i in 0..2 {
        assert!(
            (above.fields.electric_fourier_v_m[i] - below.fields.electric_fourier_v_m[i]).norm()
                / (Z0_OHM * 0.4e-6)
                < 1e-9
        );
    }
    let f = background
        .apply_profile(&profile, z(0.8), settings())
        .unwrap();
    let a = analytic_constant(-0.15e-6, 0.05e-6, 0.8e-6, left, false);
    let b = analytic_constant(0.05e-6, 0.25e-6, 0.8e-6, right, false);
    let expected = FieldSample {
        electric_fourier_v_m: std::array::from_fn(|i| {
            a.electric_fourier_v_m[i] + b.electric_fourier_v_m[i]
        }),
        magnetic_fourier_a_m: std::array::from_fn(|i| {
            a.magnetic_fourier_a_m[i] + b.magnetic_fourier_a_m[i]
        }),
        attenuation_underflow_possible: false,
    };
    compare(
        &f.fields,
        &expected,
        Z0_OHM * (norm(left) + norm(right)) * 0.4e-6,
        1e-9,
    );
}

#[test]
fn oscillatory_profile_refines_against_independent_integral() {
    let background = problem().compile(PlanarBackend::Scatter4).unwrap();
    let (a, b, observation) = (-0.15e-6, 0.25e-6, 0.8e-6);
    let alpha = 80. / (b - a);
    let sample = |z: Length<f64>, _: LimitSide| {
        Ok([
            c(0.),
            (C::i() * alpha * z.as_centimetres() * 0.01).exp(),
            c(0.),
        ])
    };
    let profile = VerticalCurrent {
        support: [z(-0.15), z(0.25)],
        discontinuities: &[],
        sample: &sample,
    };
    let coarse = background
        .apply_profile(
            &profile,
            z(0.8),
            ProfileQuadrature {
                relative_tolerance: 1e-5,
                absolute_tolerance_v_m: 1e-13,
                ..settings()
            },
        )
        .unwrap();
    let fine = background
        .apply_profile(&profile, z(0.8), settings())
        .unwrap();
    let kz = (2.25 * K0 * K0 - 0.25 * K0 * K0).sqrt();
    let mismatch = alpha - kz;
    let integral = 2. * (mismatch * (b - a) / 2.).sin() / mismatch
        * (C::i() * (kz * observation + mismatch * (a + b) / 2.)).exp();
    let amplitude = -K0 * Z0_OHM / (2. * kz) * integral;
    // Project a y-directed current onto both transverse polarisations.
    let current = [c(0.), c(1.), c(0.)];
    let wave = [0.4 * K0, 0.3 * K0, kz];
    let dot = wave[1];
    let electric =
        std::array::from_fn(|i| amplitude * (current[i] - wave[i] * dot / (2.25 * K0 * K0)));
    let magnetic = [
        (wave[1] * electric[2] - wave[2] * electric[1]) / (K0 * Z0_OHM),
        (wave[2] * electric[0] - wave[0] * electric[2]) / (K0 * Z0_OHM),
        (wave[0] * electric[1] - wave[1] * electric[0]) / (K0 * Z0_OHM),
    ];
    let expected = FieldSample {
        electric_fourier_v_m: electric,
        magnetic_fourier_a_m: magnetic,
        attenuation_underflow_possible: false,
    };
    compare(&fine.fields, &expected, Z0_OHM * (b - a), 1e-9);
    compare(&coarse.fields, &fine.fields, Z0_OHM * (b - a), 1e-7);
    assert!(fine.quadrature_evaluations >= coarse.quadrature_evaluations);
    println!(
        "oscillatory profile evaluations: coarse {}, fine {}; fine estimate {} V m",
        coarse.quadrature_evaluations,
        fine.quadrature_evaluations,
        fine.estimated_quadrature_error_v_m
    );
}

#[test]
fn relative_tolerance_is_independent_of_source_amplitude() {
    let background = problem().compile(PlanarBackend::Scatter4).unwrap();
    for amplitude in [1e-6, 1., 1e6] {
        let alpha = 80. / 0.4e-6;
        let sample = |position: Length<f64>, _: LimitSide| {
            Ok([
                c(0.),
                amplitude * (C::i() * alpha * position.as_centimetres() * 0.01).exp(),
                c(0.),
            ])
        };
        let profile = VerticalCurrent {
            support: [z(-0.15), z(0.25)],
            discontinuities: &[],
            sample: &sample,
        };
        let fields = background
            .apply_profile(
                &profile,
                z(0.8),
                ProfileQuadrature {
                    relative_tolerance: 1e-8,
                    absolute_tolerance_v_m: 0.,
                    ..settings()
                },
            )
            .unwrap();
        let scale = (0..3)
            .flat_map(|i| {
                [
                    fields.fields.electric_fourier_v_m[i].norm(),
                    Z0_OHM * fields.fields.magnetic_fourier_a_m[i].norm(),
                ]
            })
            .fold(0., f64::max);
        assert!(fields.estimated_quadrature_error_v_m <= 1e-8 * scale);
        let tight = background
            .apply_profile(
                &profile,
                z(0.8),
                ProfileQuadrature {
                    relative_tolerance: 1e-11,
                    absolute_tolerance_v_m: 0.,
                    ..settings()
                },
            )
            .unwrap();
        compare(
            &fields.fields,
            &tight.fields,
            amplitude * Z0_OHM * 0.4e-6,
            1e-9,
        );
    }
}

#[test]
fn profile_failures_preserve_source_and_budget_causes() {
    let background = problem().compile(PlanarBackend::Scatter4).unwrap();
    let failure =
        |_: Length<f64>, _: LimitSide| Err(DrivenError::InvalidInput("synthetic current failure"));
    let profile = VerticalCurrent {
        support: [z(-0.15), z(0.25)],
        discontinuities: &[],
        sample: &failure,
    };
    match background
        .apply_profile(&profile, z(0.8), settings())
        .unwrap_err()
    {
        ProfileError::Quadrature(e) => assert!(matches!(
            *e,
            quad_rs::IntegratorError::User(ProfileIntegrandError::Source(
                DrivenError::InvalidInput("synthetic current failure")
            ))
        )),
        e => panic!("wrong failure: {e:?}"),
    }
    let sample = |_: Length<f64>, _: LimitSide| Ok([c(0.), c(1.), c(0.)]);
    let profile = VerticalCurrent {
        sample: &sample,
        ..profile
    };
    assert!(
        background
            .apply_profile(
                &profile,
                z(0.8),
                ProfileQuadrature {
                    max_evaluations: 1,
                    ..settings()
                }
            )
            .is_err()
    );
    assert!(matches!(
        background.apply_profile(
            &profile,
            z(0.8),
            ProfileQuadrature {
                relative_tolerance: f64::NAN,
                ..settings()
            }
        ),
        Err(ProfileError::InvalidInput(_))
    ));
}
