include!("support/modal_fixture.rs");
use lamina_green::ResidueFactorReference;

#[test]
fn coincident_values_match_independent_scalar_and_tensor_references() {
    for backend in [PlanarBackend::Transfer4, PlanarBackend::Scatter4] {
        for line in include_str!("fixtures/modal_diagonal.csv").lines().skip(1) {
            let v: Vec<_> = line.split(',').collect();
            let f = |i: usize| v[i].parse::<f64>().unwrap();
            let stack = Stack::from_analytical_materials(Constant::vacuum(), Constant::vacuum())
                .analytical_layer(Constant::dielectric(4.), Length::centimetres(f(1) * 100.))
                .finalise();
            let ctx = context(&stack, f(2), backend);
            let p = point(f(3));
            let r = ctx
                .coincident_residue(C::from(f(2)), CoupledPoleOrder::Count(1), p)
                .unwrap();
            let (i, j) = (
                v[4].parse::<usize>().unwrap(),
                v[5].parse::<usize>().unwrap(),
            );
            let expected = C::new(f(6), f(7));
            assert!(
                (r.green_residue[i][j] - expected).norm() < 1e-10 + 1e-7 * expected.norm(),
                "{} ({i},{j}) {:?} != {expected:?}",
                v[0],
                r.green_residue[i][j]
            );
            assert!(
                (r.current_response_residue_ohm_per_m[i][j]
                    - C::i() * K0 * Z0_OHM * r.green_residue[i][j])
                    .norm()
                    < 1e-9
            );
        }
        for line in include_str!("fixtures/modal_diagonal_tensor.csv")
            .lines()
            .skip(1)
        {
            let v: Vec<f64> = line.split(',').map(|v| v.parse().unwrap()).collect();
            let beta = C::new(v[0], v[1]);
            let ctx = context(&tensor(), beta.re, backend);
            let r = ctx
                .coincident_residue(beta, CoupledPoleOrder::Count(1), point(v[2]))
                .unwrap();
            let (i, j) = (v[3] as usize, v[4] as usize);
            let expected = C::new(v[5], v[6]);
            assert!((r.green_residue[i][j] - expected).norm() < 1e-10 + 1e-7 * expected.norm());
        }
    }
}

fn shifted(p: LayerPoint, delta_m: f64) -> LayerPoint {
    LayerPoint::new(
        p.layer.get(),
        Length::centimetres(p.depth.as_centimetres() + 100. * delta_m),
    )
}
fn check_limits<M: Clone>(
    ctx: &GuidedBetaGreen<M>,
    beta: C,
    p: LayerPoint,
    initial: f64,
    source_reference: LayerPoint,
    observer_reference: LayerPoint,
) where
    J: TensorConstitutiveLift<ComplexPlane, M>,
{
    let exact = ctx
        .coincident_residue(beta, CoupledPoleOrder::Count(1), p)
        .unwrap();
    let seed = ctx
        .residue(
            beta,
            CoupledPoleOrder::Count(1),
            source_reference,
            observer_reference,
        )
        .unwrap();
    let mut component = [0, 0];
    for i in 0..3 {
        for j in 0..3 {
            if seed.green_residue[i][j].norm()
                > seed.green_residue[component[0]][component[1]].norm()
            {
                component = [i, j];
            }
        }
    }
    let factors = ctx
        .residue_factors(
            beta,
            CoupledPoleOrder::Count(1),
            ResidueFactorReference {
                source: source_reference,
                observer: observer_reference,
                component,
            },
        )
        .unwrap();
    let factor = factors.coincident_residue(p).unwrap();
    compare(&factor.green_residue, &exact.green_residue, 1e-8, 1e-10);
    let budget = 1e-10 + 1e-6 * norm(&exact.green_residue);
    let mut errors = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for level in 0..7 {
        let h = initial * 10_f64.powi(-level);
        let plus = shifted(p, h);
        let minus = shifted(p, -h);
        assert_ne!(plus.depth.as_centimetres(), p.depth.as_centimetres());
        assert_ne!(minus.depth.as_centimetres(), p.depth.as_centimetres());
        for (d, (s, o)) in [(p, plus), (p, minus), (plus, p), (minus, p)]
            .into_iter()
            .enumerate()
        {
            let value = ctx
                .residue(beta, CoupledPoleOrder::Count(1), s, o)
                .unwrap()
                .green_residue;
            let error = std::array::from_fn(|i| {
                std::array::from_fn(|j| value[i][j] - exact.green_residue[i][j])
            });
            errors[d].push(norm(&error));
        }
    }
    for (d, values) in errors.iter().enumerate() {
        assert!(
            values[5..].iter().all(|&e| e <= budget),
            "direction{d}, beta{beta}, errors{values:?}, budget{budget:e}"
        );
    }
    println!(
        "beta={beta}, layer={}, depth_cm={}, budget={budget:e}, source/observer plus/minus errors={errors:?}",
        p.layer.get(),
        p.depth.as_centimetres()
    );
}
#[test]
fn source_and_observer_directed_limits_match_the_global_factors() {
    let started = Instant::now();
    for backend in [PlanarBackend::Transfer4, PlanarBackend::Scatter4] {
        for beta in [390.8154005915595, 304.7937680487596] {
            let ctx = context(&iso(), beta, backend);
            for p in [point(0.0017), point(0.003), point(0.0047)] {
                check_limits(&ctx, C::from(beta), p, 1e-4, point(0.0039), point(0.0011));
            }
        }
        let beta = 449.45071613062333;
        let ctx = context(&tensor(), beta, backend);
        check_limits(
            &ctx,
            C::from(beta),
            point(0.0039),
            1e-4,
            point(0.0011),
            point(0.0049),
        );
        let stack = Stack::from_analytical_materials(Constant::vacuum(), Constant::vacuum())
            .analytical_layer(Constant::dielectric(4.), Length::centimetres(0.25))
            .analytical_layer(Constant::dielectric(2.25), Length::centimetres(0.35))
            .finalise();
        let beta = 272.50016698349395;
        let ctx = context(&stack, beta, backend);
        for p in [
            LayerPoint::new(0, Length::centimetres(0.17)),
            LayerPoint::new(1, Length::centimetres(0.12)),
        ] {
            check_limits(
                &ctx,
                C::from(beta),
                p,
                1e-4,
                LayerPoint::new(0, Length::centimetres(0.07)),
                LayerPoint::new(1, Length::centimetres(0.29)),
            );
        }
    }
    println!(
        "P02 directed qualification seconds={}",
        started.elapsed().as_secs_f64()
    );
}

#[test]
fn zero_residue_at_an_electric_node_uses_absolute_limits() {
    let beta = 324.3131905593683;
    let stack = Stack::from_analytical_materials(Constant::vacuum(), Constant::vacuum())
        .analytical_layer(Constant::dielectric(4.), Length::centimetres(1.2))
        .finalise();
    let ctx = context(&stack, beta, PlanarBackend::Scatter4);
    let p = point(0.006);
    let exact = ctx
        .coincident_residue(C::from(beta), CoupledPoleOrder::Count(1), p)
        .unwrap();
    assert!(norm(&exact.green_residue) < 1e-10);
    check_limits(&ctx, C::from(beta), p, 1e-4, point(0.003), point(0.009));
    let mut errors = Vec::new();
    for level in 0..7 {
        let h = 1e-4 * 10_f64.powi(-level);
        let r = ctx
            .residue(
                C::from(beta),
                CoupledPoleOrder::Count(1),
                shifted(p, -h),
                shifted(p, h),
            )
            .unwrap();
        errors.push(norm(&r.green_residue));
    }
    assert!(errors[5..].iter().all(|&e| e < 1e-10));
    println!("node double-approach absolute errors={errors:?}");
}

#[test]
fn unsupported_or_unresolved_limits_and_offpole_coincidence_remain_failures() {
    let beta = C::from(390.8154005915595);
    let ctx = context(&iso(), beta.re, PlanarBackend::Scatter4);
    assert!(matches!(
        ctx.coincident_residue(beta, CoupledPoleOrder::Count(2), point(0.003)),
        Err(ModalGreenError::Pole(CoupledPoleError::SpectralOrder(_)))
    ));
    assert!(matches!(
        ctx.coincident_residue(beta + C::from(1.), CoupledPoleOrder::Count(1), point(0.003)),
        Err(ModalGreenError::Pole(CoupledPoleError::NotAtPole(_)))
    ));
    assert!(matches!(
        ctx.coincident_residue(C::from(0.), CoupledPoleOrder::Count(1), point(0.003)),
        Err(ModalGreenError::AnalyticSheet { .. })
    ));
    assert!(
        ctx.coincident_residue(beta, CoupledPoleOrder::Count(1), point(0.))
            .is_err()
    );
    assert!(
        ctx.coincident_residue(beta, CoupledPoleOrder::Count(1), point(0.006))
            .is_err()
    );
    assert!(
        ctx.coincident_residue(
            beta,
            CoupledPoleOrder::Count(1),
            LayerPoint::new(9, Length::centimetres(0.1))
        )
        .is_err()
    );
    assert!(ctx.at(beta + C::i(), point(0.003), point(0.003)).is_err());
    // The old distinct-point entry point retains its explicit refusal.
    assert!(
        ctx.residue(beta, CoupledPoleOrder::Count(1), point(0.003), point(0.003))
            .is_err()
    );
}
