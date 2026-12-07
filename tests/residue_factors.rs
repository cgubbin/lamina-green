include!("support/modal_fixture.rs");
use lamina_green::{ResidueFactorError, ResidueFactorReference, ResidueFactorRole};

fn reference<M: Clone>(
    ctx: &GuidedBetaGreen<M>,
    beta: C,
    s: LayerPoint,
    o: LayerPoint,
) -> ResidueFactorReference
where
    J: TensorConstitutiveLift<ComplexPlane, M>,
{
    let r = ctx.residue(beta, CoupledPoleOrder::Count(1), s, o).unwrap();
    let (mut row, mut col) = (0, 0);
    for i in 0..3 {
        for j in 0..3 {
            if r.green_residue[i][j].norm() > r.green_residue[row][col].norm() {
                (row, col) = (i, j);
            }
        }
    }
    ResidueFactorReference {
        source: s,
        observer: o,
        component: [row, col],
    }
}
fn verify<M: Clone>(ctx: &GuidedBetaGreen<M>, beta: C, points: &[LayerPoint])
where
    J: TensorConstitutiveLift<ComplexPlane, M>,
{
    let chart = reference(ctx, beta, points[0], points[1]);
    let factors = ctx
        .residue_factors(beta, CoupledPoleOrder::Count(1), chart)
        .unwrap();
    assert!(factors.relative_pivot() >= 1e-4);
    assert!(factors.rank_one_defect() < 1e-8);
    let u = factors.observation(chart.observer).unwrap();
    assert!((u.values[chart.component[0]] - C::from(1.)).norm() < 1e-12);
    let mut max_absolute = 0_f64;
    let mut max_scaled = 0_f64;
    for (n, &s) in points.iter().enumerate() {
        for (m, &o) in points.iter().enumerate() {
            if n == m {
                continue;
            }
            let direct = ctx.residue(beta, CoupledPoleOrder::Count(1), s, o).unwrap();
            let factored = factors.residue(s, o).unwrap();
            compare(&factored.green_residue, &direct.green_residue, 1e-8, 1e-10);
            let error = std::array::from_fn(|i| {
                std::array::from_fn(|j| factored.green_residue[i][j] - direct.green_residue[i][j])
            });
            max_absolute = max_absolute.max(norm(&error));
            max_scaled = max_scaled.max(norm(&error) / norm(&direct.green_residue));
            compare(
                &factored.current_response_residue_ohm_per_m,
                &direct.current_response_residue_ohm_per_m,
                1e-8,
                1e-10 * K0 * Z0_OHM,
            );
            assert_eq!(factored.source.role, ResidueFactorRole::Source);
            assert_eq!(factored.observation.role, ResidueFactorRole::Observation);
            // A source row is bilinear, not conjugated. Arbitrary complex rescaling cancels.
            let a = C::new(-0.37, 0.81);
            let changed = std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    (a * factored.observation.values[i]) * (factored.source.values[j] / a)
                })
            });
            compare(&changed, &direct.green_residue, 1e-8, 1e-10);
        }
    }
    println!(
        "beta={beta} factor_max_absolute={max_absolute:e} factor_max_scaled={max_scaled:e} pivot={} state_pivot={}",
        factors.relative_pivot(),
        factors.state_pivot_margin()
    );
    // A second caller-declared chart must differ by ONE global complex scalar,
    // rather than separately aligning phases at each sampled depth.
    let other = ctx
        .residue_factors(
            beta,
            CoupledPoleOrder::Count(1),
            reference(ctx, beta, points[2], points[3]),
        )
        .unwrap();
    let u = factors.observation(points[0]).unwrap().values;
    let v = other.observation(points[0]).unwrap().values;
    let i = (0..3)
        .max_by(|&i, &j| u[i].norm().total_cmp(&u[j].norm()))
        .unwrap();
    let a = v[i] / u[i];
    for &p in points {
        let old_u = factors.observation(p).unwrap().values;
        let new_u = other.observation(p).unwrap().values;
        let old_v = factors.source(p).unwrap().values;
        let new_v = other.source(p).unwrap().values;
        for k in 0..3 {
            assert!((new_u[k] - a * old_u[k]).norm() < 1e-10 + 1e-8 * new_u[k].norm());
            assert!((new_v[k] - old_v[k] / a).norm() < 1e-10 + 1e-8 * new_v[k].norm());
        }
    }
}
#[test]
fn common_physical_factors_reconstruct_all_components_and_complex_gauges() {
    let started = Instant::now();
    for backend in [PlanarBackend::Transfer4, PlanarBackend::Scatter4] {
        for beta in [390.8154005915595, 304.7937680487596] {
            verify(
                &context(&iso(), beta, backend),
                C::from(beta),
                &[point(0.0011), point(0.0049), point(0.0021), point(0.0039)],
            );
        }
        let beta = 449.45071613062333;
        verify(
            &context(&tensor(), beta, backend),
            C::from(beta),
            &[point(0.0011), point(0.0049), point(0.0021), point(0.0039)],
        );
    }
    println!(
        "all physical factor charts seconds={}",
        started.elapsed().as_secs_f64()
    );
}
#[test]
fn unresolved_nodes_order_and_geometries_are_refused() {
    let ctx = context(&iso(), 390.8154005915595, PlanarBackend::Scatter4);
    let chart = ResidueFactorReference {
        source: point(0.0039),
        observer: point(0.0017),
        component: [0, 0],
    };
    assert!(matches!(
        ctx.residue_factors(
            C::from(390.8154005915595),
            CoupledPoleOrder::Count(1),
            chart
        ),
        Err(ResidueFactorError::UnresolvedReference { .. })
    ));
    let chart = ResidueFactorReference {
        component: [1, 1],
        ..chart
    };
    assert!(matches!(
        ctx.residue_factors(
            C::from(390.8154005915595),
            CoupledPoleOrder::Count(2),
            chart
        ),
        Err(ResidueFactorError::Modal(ModalGreenError::Pole(
            CoupledPoleError::SpectralOrder(_)
        )))
    ));
    let f = ctx
        .residue_factors(
            C::from(390.8154005915595),
            CoupledPoleOrder::Count(1),
            chart,
        )
        .unwrap();
    assert!(f.source(point(0.)).is_err());
    assert!(
        f.observation(LayerPoint::new(2, Length::centimetres(0.1)))
            .is_err()
    );
    assert!(f.residue(point(0.001), point(0.001)).is_err());
    let tm = context(&iso(), 304.7937680487596, PlanarBackend::Scatter4);
    let node = ResidueFactorReference {
        source: point(0.0039),
        observer: point(0.003),
        component: [0, 0],
    };
    assert!(matches!(
        tm.residue_factors(C::from(304.7937680487596), CoupledPoleOrder::Count(1), node),
        Err(ResidueFactorError::UnresolvedReference { .. })
    ));
}
#[test]
fn factorised_reciprocity_reverses_signed_beta_and_transposes() {
    let beta = 449.45071613062333;
    let stack = tensor();
    let (s, o) = (point(0.0017), point(0.0043));
    let pos = context(&stack, beta, PlanarBackend::Scatter4);
    let neg = context(&stack, -beta, PlanarBackend::Scatter4);
    let p = pos
        .residue_factors(
            C::from(beta),
            CoupledPoleOrder::Count(1),
            reference(&pos, C::from(beta), s, o),
        )
        .unwrap();
    let n = neg
        .residue_factors(
            C::from(-beta),
            CoupledPoleOrder::Count(1),
            reference(&neg, C::from(-beta), o, s),
        )
        .unwrap();
    let a = p.residue(s, o).unwrap().green_residue;
    let b = n.residue(o, s).unwrap().green_residue;
    let reversed = std::array::from_fn(|i| std::array::from_fn(|j| -b[j][i]));
    compare(&a, &reversed, 1e-8, 1e-10);
}

#[test]
fn common_factors_span_distinct_material_layers_and_split_tensor_layers() {
    let stack = Stack::from_analytical_materials(Constant::vacuum(), Constant::vacuum())
        .analytical_layer(Constant::dielectric(4.), Length::centimetres(0.25))
        .analytical_layer(Constant::dielectric(2.25), Length::centimetres(0.35))
        .finalise();
    let points = [
        LayerPoint::new(0, Length::centimetres(0.07)),
        LayerPoint::new(1, Length::centimetres(0.29)),
        LayerPoint::new(0, Length::centimetres(0.18)),
        LayerPoint::new(1, Length::centimetres(0.07)),
    ];
    for backend in [PlanarBackend::Transfer4, PlanarBackend::Scatter4] {
        // Independently solved by tests/reference/bilayer_poles.py.
        for beta in [335.6101849996917, 272.50016698349395] {
            verify(&context(&stack, beta, backend), C::from(beta), &points);
        }
        let original = tensor();
        let material = original.layers_left_to_right()[0].material().clone();
        let split = Stack::builder(
            original.left_exterior().clone(),
            original.right_exterior().clone(),
        )
        .layer(material.clone(), Length::centimetres(0.25))
        .layer(material, Length::centimetres(0.35))
        .finalise();
        let beta = 449.45071613062333;
        verify(&context(&split, beta, backend), C::from(beta), &points);
    }
}

#[test]
fn total_electric_nodes_are_not_mistaken_for_well_conditioned_references() {
    // Independent scalar Robin propagation: odd TE pole, exact electric node
    // at the middle of an epsilon4 film. Matrix-relative pivot alone is blind
    // when the whole electric residue vanishes there but magnetic field does not.
    let beta = 324.3131905593683;
    let stack = Stack::from_analytical_materials(Constant::vacuum(), Constant::vacuum())
        .analytical_layer(Constant::dielectric(4.), Length::centimetres(1.2))
        .finalise();
    for backend in [PlanarBackend::Transfer4, PlanarBackend::Scatter4] {
        let ctx = context(&stack, beta, backend);
        for (s, o) in [(point(0.004), point(0.006)), (point(0.006), point(0.004))] {
            let result = ctx.residue_factors(
                C::from(beta),
                CoupledPoleOrder::Count(1),
                ResidueFactorReference {
                    source: s,
                    observer: o,
                    component: [1, 1],
                },
            );
            assert!(
                matches!(
                    result,
                    Err(ResidueFactorError::UnresolvedStateReference { .. })
                        | Err(ResidueFactorError::UnresolvedReference { .. })
                ),
                "{result:?}"
            );
        }
        // Nodes are legitimate factor samples; only using them to SET the
        // common normalisation is refused. No local renormalisation hides zeros.
        let f = ctx
            .residue_factors(
                C::from(beta),
                CoupledPoleOrder::Count(1),
                ResidueFactorReference {
                    source: point(0.003),
                    observer: point(0.009),
                    component: [1, 1],
                },
            )
            .unwrap();
        assert!(
            f.observation(point(0.006))
                .unwrap()
                .values
                .iter()
                .all(|v| v.norm() < 1e-10)
        );
        assert!(
            f.source(point(0.006))
                .unwrap()
                .values
                .iter()
                .all(|v| v.norm() < 1e-10)
        );
    }
}

#[test]
fn factor_chart_preserves_si_residue_scaling_at_optical_dimensions() {
    let beta = 304.7937680487596;
    let original = context(&iso(), beta, PlanarBackend::Scatter4);
    let scale = 1e-4;
    let small = Stack::from_analytical_materials(Constant::vacuum(), Constant::vacuum())
        .analytical_layer(Constant::dielectric(4.), Length::centimetres(0.6 * scale))
        .finalise();
    let optical = GuidedBetaGreen::compile(
        &small,
        AngularFrequency::radians_per_second(K0 / scale * 299_792_458.),
        beta / scale,
        PlanarBackend::Scatter4,
        LocalAnalyticAssumption::DeclaredLocallyAnalytic,
    )
    .unwrap();
    let reference = ResidueFactorReference {
        source: point(0.0039),
        observer: point(0.0017),
        component: [0, 0],
    };
    let scaled_reference = ResidueFactorReference {
        source: point(0.0039 * scale),
        observer: point(0.0017 * scale),
        component: [0, 0],
    };
    let a = original
        .residue_factors(C::from(beta), CoupledPoleOrder::Count(1), reference)
        .unwrap();
    let b = optical
        .residue_factors(
            C::from(beta / scale),
            CoupledPoleOrder::Count(1),
            scaled_reference,
        )
        .unwrap();
    let x = a.residue(point(0.0021), point(0.0049)).unwrap();
    let y = b
        .residue(point(0.0021 * scale), point(0.0049 * scale))
        .unwrap();
    compare(&x.green_residue, &y.green_residue, 1e-8, 1e-10);
    for i in 0..3 {
        assert!(
            (x.source.values[i] - y.source.values[i]).norm()
                < 1e-10 + 1e-8 * x.source.values[i].norm()
        );
        assert!(
            (x.observation.values[i] - y.observation.values[i]).norm()
                < 1e-10 + 1e-8 * x.observation.values[i].norm()
        );
    }
}
