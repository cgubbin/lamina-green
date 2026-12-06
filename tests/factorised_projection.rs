use lamina_core::{MaterialStack, Stack, material::Constant};
use lamina_green::{
    AngularFrequency, Complex as C, DrivenError, DrivenProblem, Length, LimitSide, PlanarBackend,
    ProfileQuadrature, ProjectionError, SourceBasis, SourceProfile, VerticalCurrent, Z0_OHM,
};
const K0: f64 = 2. * std::f64::consts::PI / 1.55e-6;
const BACKENDS: [PlanarBackend; 4] = [
    PlanarBackend::Scatter2,
    PlanarBackend::Transfer2,
    PlanarBackend::Scatter4,
    PlanarBackend::Transfer4,
];
fn c(x: f64) -> C {
    C::new(x, 0.)
}
fn z(x: f64) -> Length<f64> {
    Length::micrometres(x)
}
fn omega() -> AngularFrequency<f64> {
    AngularFrequency::radians_per_second(K0 * 299_792_458.)
}
fn stack() -> MaterialStack<C> {
    Stack::from_materials(Constant::dielectric(1.), Constant::dielectric(2.25))
        .material_layer(Constant::dielectric(4.), z(0.22))
        .finalise()
}
fn shape(i: usize, position: Length<f64>) -> [C; 3] {
    let x = position.as_centimetres() * 0.01 / 0.4e-6;
    let a = [c(0.), c(1.), c(0.)];
    let b = [C::new(0.3, x), C::new(x, 0.2), c(0.4)];
    match i {
        0 => a,
        1 => b,
        _ => std::array::from_fn(|j| a[j] + C::i() * b[j]),
    }
}
fn basis() -> SourceBasis {
    SourceBasis::new(
        (0..3)
            .map(|i| {
                SourceProfile::new([z(-0.15), z(0.25)], vec![], move |p, _| Ok(shape(i, p)))
                    .unwrap()
            })
            .collect(),
    )
    .unwrap()
}
fn settings() -> ProfileQuadrature {
    ProfileQuadrature {
        relative_tolerance: 1e-10,
        absolute_tolerance_v_m: 1e-17,
        ..Default::default()
    }
}

#[test]
fn factorised_dense_and_direct_superposition_match_all_backends() {
    let sources = basis();
    let coefficients = [C::new(0.2, 0.5), C::new(-0.3, 0.1), C::new(0.7, -0.4)];
    for backend in BACKENDS {
        let bg = DrivenProblem::new(stack(), omega(), [0.4 * K0, 0.3 * K0])
            .unwrap()
            .compile(backend)
            .unwrap();
        let channels = bg.outgoing_channels(z(-0.3), z(0.5)).unwrap();
        let projected = sources.project(&channels, settings()).unwrap();
        let actual = projected.apply(&coefficients).unwrap();
        let sample = |p: Length<f64>, _: LimitSide| {
            Ok(std::array::from_fn(|j| {
                (0..3).map(|i| coefficients[i] * shape(i, p)[j]).sum()
            }))
        };
        let direct = channels
            .power_operator()
            .unwrap()
            .apply_current_profile(
                &VerticalCurrent {
                    support: [z(-0.15), z(0.25)],
                    discontinuities: &[],
                    sample: &sample,
                },
                settings(),
            )
            .unwrap();
        for i in 0..4 {
            assert!(
                (actual.amplitudes_v_m[i] - direct.response.amplitudes_v_m[i]).norm()
                    / (Z0_OHM * 0.4e-6)
                    < 1e-9
            );
        }
        let r = projected.dense_kernel_ohm_m2().unwrap();
        let mut quadratic = c(0.);
        for i in 0..3 {
            for j in 0..3 {
                assert!(
                    (r[i * 3 + j] - r[j * 3 + i].conj()).norm() / (Z0_OHM * (0.4e-6_f64).powi(2))
                        < 128. * f64::EPSILON
                );
                quadratic += coefficients[i].conj() * r[i * 3 + j] * coefficients[j];
            }
        }
        let scale = Z0_OHM * (0.4e-6_f64).powi(2);
        assert!((quadratic.re - actual.exterior_power.total_w_m2()).abs() / scale < 1e-12);
        assert!(
            (actual.exterior_power.total_w_m2() - direct.exterior_power.total_w_m2()).abs() / scale
                < 1e-9
        );
        assert!(quadratic.im.abs() / scale < 1e-12);
        let null = projected.apply(&[c(-1.), -C::i(), c(1.)]).unwrap();
        assert!(
            null.amplitudes_v_m
                .iter()
                .all(|v| v.norm() / (Z0_OHM * 0.4e-6) < 1e-9)
        );
        assert_eq!(projected.amplitude_map_ohm_m().len(), 4 * sources.len());
        assert!(projected.apply(&[c(1.)]).is_err());
    }
}

#[test]
fn complex_basis_changes_preserve_amplitudes_and_dense_covariance() {
    use nalgebra::{SMatrix, SVector};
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
    let transformed = SourceBasis::new(
        (0..3)
            .map(|j| {
                SourceProfile::new([z(-0.15), z(0.25)], vec![], move |p, _| {
                    Ok(std::array::from_fn(|i| {
                        (0..3).map(|k| shape(k, p)[i] * a[(k, j)]).sum()
                    }))
                })
                .unwrap()
            })
            .collect(),
    )
    .unwrap();
    let bg = DrivenProblem::new(stack(), omega(), [0.4 * K0, 0.3 * K0])
        .unwrap()
        .compile(PlanarBackend::Scatter4)
        .unwrap();
    let channels = bg.outgoing_channels(z(-0.3), z(0.5)).unwrap();
    let original = basis().project(&channels, settings()).unwrap();
    let changed = transformed.project(&channels, settings()).unwrap();
    let old = SMatrix::<C, 3, 3>::from_row_slice(&original.dense_kernel_ohm_m2().unwrap());
    let new = SMatrix::<C, 3, 3>::from_row_slice(&changed.dense_kernel_ohm_m2().unwrap());
    assert!((new - a.adjoint() * old * a).norm() / old.norm() < 1e-8);
    let q = SVector::<C, 3>::new(c(0.2), C::new(0.3, 0.4), c(0.7));
    let b0 = original.apply((a * q).as_slice()).unwrap();
    let b1 = changed.apply(q.as_slice()).unwrap();
    for i in 0..4 {
        assert!((b0.amplitudes_v_m[i] - b1.amplitudes_v_m[i]).norm() / (Z0_OHM * 0.4e-6) < 1e-9);
    }
}

#[test]
fn piecewise_linear_sources_have_explicit_limits_and_validation() {
    let source = SourceProfile::piecewise_linear(
        vec![z(0.), z(0.2), z(0.4)],
        vec![
            [c(0.), c(1.), c(0.)],
            [c(0.), c(2.), c(0.)],
            [c(0.), c(0.), c(0.)],
        ],
    )
    .unwrap();
    let current = source.unit_current();
    assert_eq!(
        (current.sample)(z(0.), LimitSide::Below).unwrap(),
        [c(0.); 3]
    );
    assert_eq!((current.sample)(z(0.), LimitSide::Above).unwrap()[1], c(1.));
    assert!(((current.sample)(z(0.1), LimitSide::Above).unwrap()[1] - 1.5).norm() < 1e-14);
    assert!(SourceProfile::piecewise_linear(vec![z(0.2), z(0.)], vec![[c(0.); 3]; 2]).is_err());
    assert!(SourceBasis::new(vec![]).is_err());
    let bg = DrivenProblem::new(stack(), omega(), [0.4 * K0, 0.3 * K0])
        .unwrap()
        .compile(PlanarBackend::Scatter4)
        .unwrap();
    let channels = bg.outgoing_channels(z(-0.3), z(0.5)).unwrap();
    let good = SourceProfile::new([z(-0.15), z(0.25)], vec![], |_, _| {
        Ok([c(0.), c(1.), c(0.)])
    })
    .unwrap();
    let bad = SourceProfile::new([z(-0.15), z(0.25)], vec![], |_, _| {
        Err(DrivenError::InvalidInput("synthetic shape failure"))
    })
    .unwrap();
    assert!(matches!(
        SourceBasis::new(vec![good, bad])
            .unwrap()
            .project(&channels, settings()),
        Err(ProjectionError::Profile { basis_index: 1, .. })
    ));
}

#[test]
fn prepared_batches_preserve_order_and_report_threshold_index() {
    let sources = basis();
    let prepared = DrivenProblem::new(stack(), omega(), [0., 0.])
        .unwrap()
        .prepare()
        .unwrap();
    let coordinates = [
        [0.4 * K0, 0.3 * K0],
        [0., 0.],
        [1.2 * K0, 0.],
        [2.5 * K0, 0.2 * K0],
    ];
    for backend in BACKENDS {
        let batch = prepared
            .project_batch(
                backend,
                &coordinates,
                [z(-0.3), z(0.5)],
                &sources,
                settings(),
            )
            .unwrap();
        for (i, k) in coordinates.into_iter().enumerate() {
            let original = DrivenProblem::new(stack(), omega(), k)
                .unwrap()
                .compile(backend)
                .unwrap();
            let channels = original.outgoing_channels(z(-0.3), z(0.5)).unwrap();
            let direct = sources.project(&channels, settings()).unwrap();
            for (a, b) in batch[i]
                .amplitude_map_ohm_m()
                .iter()
                .zip(direct.amplitude_map_ohm_m())
            {
                assert!((*a - *b).norm() / (Z0_OHM * 0.4e-6) < 1e-10);
            }
        }
        let coordinates = [[0.4 * K0, 0.3 * K0], [K0, 0.]];
        assert!(matches!(
            prepared.project_batch(
                backend,
                &coordinates,
                [z(-0.3), z(0.5)],
                &sources,
                settings()
            ),
            Err(ProjectionError::Coordinate { index: 1, .. })
        ));
    }
}

#[test]
fn prepared_projection_is_shareable_between_threads() {
    let sources = basis();
    let prepared = DrivenProblem::new(stack(), omega(), [0., 0.])
        .unwrap()
        .prepare()
        .unwrap();
    let reference = prepared
        .project_at(
            PlanarBackend::Scatter4,
            [0.4 * K0, 0.3 * K0],
            [z(-0.3), z(0.5)],
            &sources,
            settings(),
        )
        .unwrap();
    std::thread::scope(|scope| {
        let jobs: Vec<_> = (0..2)
            .map(|_| {
                scope.spawn(|| {
                    prepared
                        .project_at(
                            PlanarBackend::Scatter4,
                            [0.4 * K0, 0.3 * K0],
                            [z(-0.3), z(0.5)],
                            &sources,
                            settings(),
                        )
                        .unwrap()
                })
            })
            .collect();
        for job in jobs {
            let result = job.join().unwrap();
            assert_eq!(
                result.amplitude_map_ohm_m(),
                reference.amplitude_map_ohm_m()
            );
        }
    });
}
