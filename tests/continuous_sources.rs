use lamina_core::{Stack, material::Constant};
use lamina_green::{
    AngularFrequency, Complex as C, DrivenProblem, Length, LimitSide, PlanarBackend,
    ProfileQuadrature, SourceBasis, SourceProfile,
};
fn z(value: f64) -> Length<f64> {
    Length::micrometres(value)
}
fn vector(value: f64) -> [C; 3] {
    [C::new(0., 0.), C::new(value, 0.), C::new(0., 0.)]
}

#[test]
fn piecewise_source_keeps_jumps_gaps_and_directed_endpoints() {
    let source = SourceProfile::piecewise_linear_segments(vec![
        (vec![z(0.), z(1.)], vec![vector(1.), vector(2.)]),
        (vec![z(1.), z(2.)], vec![vector(3.), vector(4.)]),
        (vec![z(3.), z(4.)], vec![vector(5.), vector(6.)]),
    ])
    .unwrap();
    let current = source.unit_current();
    for (position, side, expected) in [
        (0., LimitSide::Below, 0.),
        (0., LimitSide::Above, 1.),
        (1., LimitSide::Below, 2.),
        (1., LimitSide::Above, 3.),
        (2., LimitSide::Above, 0.),
        (2.5, LimitSide::Below, 0.),
        (3., LimitSide::Below, 0.),
        (3., LimitSide::Above, 5.),
        (4., LimitSide::Below, 6.),
        (4., LimitSide::Above, 0.),
    ] {
        assert_eq!(
            (current.sample)(z(position), side).unwrap(),
            vector(expected)
        );
    }
    assert!((current.sample)(Length::centimetres(f64::NAN), LimitSide::Above).is_err());
    assert!(SourceProfile::piecewise_linear_segments(vec![]).is_err());
    assert!(
        SourceProfile::piecewise_linear_segments(vec![
            (vec![z(0.), z(2.)], vec![vector(1.); 2]),
            (vec![z(1.), z(3.)], vec![vector(2.); 2]),
        ])
        .is_err()
    );
}

#[test]
fn source_gradient_matches_real_complex_duality_on_all_backends() {
    let k0 = std::f64::consts::TAU / 1.55e-6;
    for backend in [
        PlanarBackend::Scatter2,
        PlanarBackend::Transfer2,
        PlanarBackend::Scatter4,
        PlanarBackend::Transfer4,
    ] {
        let stack = Stack::from_materials(Constant::dielectric(1.), Constant::dielectric(2.25))
            .material_layer(Constant::dielectric(4.), z(0.22))
            .finalise();
        let compiled = DrivenProblem::new(
            stack,
            AngularFrequency::radians_per_second(k0 * 299_792_458.),
            [0.3 * k0, 0.2 * k0],
        )
        .unwrap()
        .compile(backend)
        .unwrap();
        let channel = compiled.outgoing_channels(z(-0.2), z(0.4)).unwrap();
        let first =
            SourceProfile::piecewise_linear(vec![z(0.03), z(0.08)], vec![vector(1.), vector(2.)])
                .unwrap();
        let second = SourceProfile::piecewise_linear(
            vec![z(0.13), z(0.19)],
            vec![vector(-0.5), vector(0.3)],
        )
        .unwrap();
        let joined = SourceProfile::piecewise_linear_segments(vec![
            (vec![z(0.03), z(0.08)], vec![vector(1.), vector(2.)]),
            (vec![z(0.13), z(0.19)], vec![vector(-0.5), vector(0.3)]),
        ])
        .unwrap();
        let settings = ProfileQuadrature {
            relative_tolerance: 1e-10,
            absolute_tolerance_v_m: 1e-17,
            ..Default::default()
        };
        let split = SourceBasis::new(vec![first, second])
            .unwrap()
            .project(&channel, settings)
            .unwrap();
        let single = SourceBasis::new(vec![joined])
            .unwrap()
            .project(&channel, settings)
            .unwrap();
        let q = C::new(0.7, 0.4);
        let a = split.apply(&[q, q]).unwrap();
        let b = single.apply(&[q]).unwrap();
        for c in 0..4 {
            assert!((a.amplitudes_v_m[c] - b.amplitudes_v_m[c]).norm() < 1e-14);
        }
        let weights = [0.7, -0.2, 0.9, 1.3];
        let gradient = single.power_gradient_q_conjugate(&[q], weights).unwrap()[0];
        let direction = C::new(0.2, -0.3);
        let objective = |value: C| {
            let r = single.apply(&[value]).unwrap();
            (0..4)
                .map(|i| weights[i] * r.exterior_power.channel_w_m2[i])
                .sum::<f64>()
        };
        let step = 1e-5;
        let finite =
            (objective(q + step * direction) - objective(q - step * direction)) / (2. * step);
        let analytic = 2. * (direction.conj() * gradient).re;
        assert!((finite - analytic).abs() < 1e-7 * objective(q).abs().max(analytic.abs()));
        assert!(
            single
                .power_gradient_q_conjugate(&[q], [f64::NAN; 4])
                .is_err()
        );
    }
}
