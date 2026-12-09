#![allow(dead_code, unused_imports)]
include!("support/modal_fixture.rs");
use lamina_green::{
    DrivenProblem, FixedProfileAssumption, FixedResidueProjection, GreenProjectionQuadrature,
    ObservationBasis, ObservationProfile, Pairing, PoleSubtractionControls, PoleSubtractionError,
    ResidueFactorQuadrature, ResidueFactorReference, SourceBasis, SourceProfile,
};
include!("support/projection_profiles.rs");
fn prepared(
    stack: impl Into<Stack<AnalyticalMaterialRegion<C>, f64>>,
) -> lamina_green::PreparedBackground {
    DrivenProblem::new(stack.into(), omega(), [0., 0.])
        .unwrap()
        .prepare()
        .unwrap()
}
fn controls() -> PoleSubtractionControls {
    PoleSubtractionControls {
        relative_tolerance: 1e-6,
        absolute_tolerance_ohm_m2: 1e-12,
        centre_uncertainty_per_m: 0.,
        radius_per_m: 8.,
    }
}
fn profiles() -> FixedResidueProjection {
    FixedResidueProjection::new(
        sources(),
        observations(),
        Pairing::SesquilinearL2,
        FixedProfileAssumption::DeclaredSpectrallyFixed,
    )
}
fn chart<M: Clone>(ctx: &GuidedBetaGreen<M>, beta: f64) -> lamina_green::PhysicalResidueFactors<M>
where
    J: TensorConstitutiveLift<ComplexPlane, M>,
{
    let seed = ctx
        .residue(
            C::from(beta),
            CoupledPoleOrder::Count(1),
            point(0.0039),
            point(0.0017),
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
    ctx.residue_factors(
        C::from(beta),
        CoupledPoleOrder::Count(1),
        ResidueFactorReference {
            source: point(0.0039),
            observer: point(0.0017),
            component,
        },
    )
    .unwrap()
}
#[test]
fn scalar_subtraction_reconstructs_and_stays_bounded() {
    let beta = 304.7937680487596;
    let ctx = context(&iso(), beta, PlanarBackend::Scatter4);
    let chart = chart(&ctx, beta);
    let operator = profiles()
        .pole_subtracted(
            prepared(iso()),
            &chart,
            PlanarBackend::Scatter4,
            ResidueFactorQuadrature::default(),
            controls(),
        )
        .unwrap();
    let mut norms = Vec::new();
    for delta in [4., 2., 1., 0.5] {
        let start = Instant::now();
        let result = operator
            .evaluate(beta + delta, GreenProjectionQuadrature::default())
            .unwrap();
        let mut norm: f64 = 0.;
        for ((d, p), r) in result
            .direct
            .current_response_ohm_m2()
            .iter()
            .zip(&result.pole_current_response_ohm_m2)
            .zip(&result.remainder_current_response_ohm_m2)
        {
            assert!((*d - *p - *r).norm() < 1e-12 + 1e-8 * d.norm());
            norm += r.norm_sqr();
        }
        norms.push(norm.sqrt());
        println!(
            "delta {delta} remainder {} condition {:?} time {:?}",
            norm.sqrt(),
            result.evidence.cancellation_condition,
            start.elapsed()
        );
        assert!(result.apply_remainder(&[C::from(1.)]).is_err());
    }
    assert!(norms[3] < 2. * norms[0]);
    assert!(
        operator
            .evaluate(beta, GreenProjectionQuadrature::default())
            .is_err()
    );
    assert!(
        operator
            .evaluate(beta + 9., GreenProjectionQuadrature::default())
            .is_err()
    );
}
#[test]
fn mismatched_context_rounded_centres_and_unresolved_offsets_fail() {
    let beta = 304.7937680487596;
    let ctx = context(&iso(), beta, PlanarBackend::Scatter4);
    let chart = chart(&ctx, beta);
    let wrong = Stack::from_analytical_materials(Constant::vacuum(), Constant::vacuum())
        .analytical_layer(Constant::dielectric(4.01), Length::centimetres(0.6))
        .finalise();
    assert!(matches!(
        profiles().pole_subtracted(
            prepared(wrong),
            &chart,
            PlanarBackend::Scatter4,
            ResidueFactorQuadrature::default(),
            controls()
        ),
        Err(PoleSubtractionError::Invalid(_))
    ));
    // The existing residue eligibility accepts this centre, while P05 must
    // reject it at the much stricter subtraction precision requirement.
    let rounded = 304.793768;
    let rounded_chart = chart_fn(&ctx, rounded);
    let chart = rounded_chart
        .expect("rounded centre remains eligible for the older point-residue envelope");
    {
        assert!(matches!(
            profiles().pole_subtracted(
                prepared(iso()),
                &chart,
                PlanarBackend::Scatter4,
                ResidueFactorQuadrature::default(),
                controls()
            ),
            Err(PoleSubtractionError::Centre { .. })
        ));
    }
}
fn chart_fn<M: Clone>(
    ctx: &GuidedBetaGreen<M>,
    beta: f64,
) -> Result<lamina_green::PhysicalResidueFactors<M>, lamina_green::ResidueFactorError>
where
    J: TensorConstitutiveLift<ComplexPlane, M>,
{
    ctx.residue_factors(
        C::from(beta),
        CoupledPoleOrder::Count(1),
        ResidueFactorReference {
            source: point(0.0039),
            observer: point(0.0017),
            component: [2, 2],
        },
    )
}
#[test]
fn independent_tm_robin_reference_preserves_contact_and_complex_regular_remainder() {
    let reference: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/pole_subtracted.json")).unwrap();
    assert!((Z0_OHM - reference["z0"].as_f64().unwrap()).abs() < 1e-9);
    let beta = reference["pole"].as_str().unwrap().parse::<f64>().unwrap();
    let source = SourceProfile::piecewise_linear(
        vec![Length::centimetres(0.07), Length::centimetres(0.53)],
        vec![[C::from(0.), C::from(0.), C::from(1.)]; 2],
    )
    .unwrap();
    let p = FixedResidueProjection::new(
        SourceBasis::new(vec![source.clone()]).unwrap(),
        ObservationBasis::new(vec![ObservationProfile::from_dimensionless_shape(source)]).unwrap(),
        Pairing::SesquilinearL2,
        FixedProfileAssumption::DeclaredSpectrallyFixed,
    );
    let ctx = context(&iso(), beta, PlanarBackend::Scatter4);
    let factors = chart(&ctx, beta);
    let budget = reference["absolute_budget_ohm_m2"].as_f64().unwrap();
    let decode = |v: &serde_json::Value| C::new(v[0].as_f64().unwrap(), v[1].as_f64().unwrap());
    let contact = decode(&reference["contact"]);
    let mut magnitudes = Vec::new();
    for backend in [
        PlanarBackend::Scatter2,
        PlanarBackend::Transfer2,
        PlanarBackend::Scatter4,
        PlanarBackend::Transfer4,
    ] {
        let operator = p
            .pole_subtracted(
                prepared(iso()),
                &factors,
                backend,
                ResidueFactorQuadrature::default(),
                PoleSubtractionControls {
                    absolute_tolerance_ohm_m2: budget,
                    ..controls()
                },
            )
            .unwrap();
        let r = operator.factors().dense_green_residue_m2().unwrap()[0] * C::i() * K0 * Z0_OHM;
        assert!((r - decode(&reference["residue"])).norm() < 1e-8 * r.norm() + budget);
        for row in reference["real"].as_array().unwrap() {
            let delta = row["offset"][0].as_f64().unwrap();
            let result = operator
                .evaluate(beta + delta, GreenProjectionQuadrature::default())
                .unwrap();
            let expected = decode(&row["direct"]);
            let expected_remainder = decode(&row["remainder"]);
            let direct = result.direct.current_response_ohm_m2()[0];
            let remainder = result.remainder_current_response_ohm_m2[0];
            assert!(
                (direct - expected).norm() < budget + 1e-8 * expected.norm(),
                "direct {direct:?} expected {expected:?}"
            );
            assert!(
                (remainder - expected_remainder).norm() < budget + 1e-8 * expected_remainder.norm(),
                "remainder {remainder:?} expected {expected_remainder:?}"
            );
            // Omission and doubling each miss the independently known contact.
            assert!((remainder - contact - expected_remainder).norm() > contact.norm() * 0.99);
            assert!((remainder + contact - expected_remainder).norm() > contact.norm() * 0.99);
            magnitudes.push(remainder.norm());
        }
    }
    // Complex analytic reference remains separate from real-only D08. Independent
    // Robin values demonstrate bounded non-pole behaviour on both imaginary rays.
    let values: Vec<_> = reference["complex"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| decode(&x["remainder"]).norm())
        .collect();
    assert!(values.iter().copied().fold(0., f64::max) < 2. * values[0]);
}
#[test]
fn tensor_context_and_signed_scalar_poles_keep_independent_paths() {
    for (stack, beta) in [
        (tensor(), 449.45071613062333),
        (iso().into(), -304.7937680487596),
    ] {
        let ctx = context(&stack, beta, PlanarBackend::Scatter4);
        let factor = chart(&ctx, beta);
        let fixed = profiles();
        let op = fixed
            .pole_subtracted(
                prepared(stack.clone()),
                &factor,
                PlanarBackend::Scatter4,
                ResidueFactorQuadrature::default(),
                controls(),
            )
            .unwrap();
        let transfer = fixed
            .pole_subtracted(
                prepared(stack),
                &factor,
                PlanarBackend::Transfer4,
                ResidueFactorQuadrature::default(),
                controls(),
            )
            .unwrap();
        for delta in [2., 1., 0.5] {
            let result = op
                .evaluate(beta + delta, GreenProjectionQuadrature::default())
                .unwrap();
            let independent = transfer
                .evaluate(beta + delta, GreenProjectionQuadrature::default())
                .unwrap();
            for (a, b) in result
                .remainder_current_response_ohm_m2
                .iter()
                .zip(independent.remainder_current_response_ohm_m2)
            {
                assert!((*a - b).norm() < 1e-12 + 1e-8 * b.norm());
            }
            let q = [C::new(0.3, 0.2), C::new(-0.1, 0.7)];
            let applied = result.apply_remainder(&q).unwrap();
            let direct = result.direct.apply(&q).unwrap();
            let residue = op.factors().apply_current(&q).unwrap();
            for ((a, d), r) in applied.iter().zip(direct).zip(residue) {
                assert!((*a - d + r / delta).norm() < 1e-12 + 1e-8 * d.norm());
            }
        }
    }
}
#[test]
fn fixed_profile_covariance_and_independent_quadrature_refinement() {
    let beta = 304.7937680487596;
    let ctx = context(&iso(), beta, PlanarBackend::Scatter4);
    let factor = chart(&ctx, beta);
    let a = C::new(0.3, 0.7);
    let b = C::new(-0.4, 0.8);
    let fixed = |obs: C, src: C| {
        let source = |value: C| {
            SourceProfile::piecewise_linear(
                vec![Length::centimetres(0.07), Length::centimetres(0.53)],
                vec![[C::from(0.), C::from(0.), value]; 2],
            )
            .unwrap()
        };
        FixedResidueProjection::new(
            SourceBasis::new(vec![source(src)]).unwrap(),
            ObservationBasis::new(vec![ObservationProfile::from_dimensionless_shape(source(
                obs,
            ))])
            .unwrap(),
            Pairing::SesquilinearL2,
            FixedProfileAssumption::DeclaredSpectrallyFixed,
        )
    };
    let original = fixed(C::from(1.), C::from(1.))
        .pole_subtracted(
            prepared(iso()),
            &factor,
            PlanarBackend::Scatter4,
            ResidueFactorQuadrature::default(),
            controls(),
        )
        .unwrap();
    let changed = fixed(a, b)
        .pole_subtracted(
            prepared(iso()),
            &factor,
            PlanarBackend::Scatter4,
            ResidueFactorQuadrature::default(),
            controls(),
        )
        .unwrap();
    let reference = original
        .evaluate(beta + 1., GreenProjectionQuadrature::default())
        .unwrap()
        .remainder_current_response_ohm_m2[0];
    for (inner, outer) in [(1e-7, 1e-7), (1e-9, 1e-7), (1e-9, 1e-9)] {
        let mut quadrature = GreenProjectionQuadrature::default();
        quadrature.source.relative_tolerance = inner;
        quadrature.observation.relative_tolerance = outer;
        let result = changed.evaluate(beta + 1., quadrature).unwrap();
        assert!(
            (result.remainder_current_response_ohm_m2[0] - a.conj() * reference * b).norm()
                < 1e-12 + 1e-8 * reference.norm()
        );
    }
    let mut impossible = controls();
    impossible.absolute_tolerance_ohm_m2 = 1e-30;
    impossible.relative_tolerance = 1e-16;
    let rejected = fixed(C::from(1.), C::from(1.))
        .pole_subtracted(
            prepared(iso()),
            &factor,
            PlanarBackend::Scatter4,
            ResidueFactorQuadrature::default(),
            impossible,
        )
        .unwrap();
    assert!(matches!(
        rejected.evaluate(beta + 1., GreenProjectionQuadrature::default()),
        Err(PoleSubtractionError::Cancellation { .. })
    ));
}
#[test]
fn independent_complex_point_quadrature_matches_scalar_analytic_remainder() {
    let data: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/pole_subtracted.json")).unwrap();
    let beta = data["pole"].as_str().unwrap().parse::<f64>().unwrap();
    let ctx = context(&iso(), beta, PlanarBackend::Transfer4);
    let decode = |v: &serde_json::Value| C::new(v[0].as_f64().unwrap(), v[1].as_f64().unwrap());
    let residue = decode(&data["residue"]);
    let contact = decode(&data["contact"]);
    let gauss: Vec<(f64, f64)> = include_str!("fixtures/gauss12.csv")
        .lines()
        .map(|l| {
            let (a, b) = l.split_once(',').unwrap();
            (a.parse().unwrap(), b.parse().unwrap())
        })
        .collect();
    let (a, b) = (0.0007, 0.0053);
    for row in data["complex"].as_array().unwrap() {
        let delta = decode(&row["offset"]);
        let coordinate = C::from(beta) + delta;
        let mut sum = C::from(0.);
        for &(x, wx) in &gauss {
            let z = a + (b - a) * x;
            for &(y, wy) in &gauss {
                let zp = a + (z - a) * y;
                let upper = ctx.at(coordinate, point(zp), point(z)).unwrap();
                let lower = ctx.at(coordinate, point(z), point(zp)).unwrap();
                sum +=
                    (upper.regular_m[2][2] + lower.regular_m[2][2]) * (b - a) * (z - a) * wx * wy;
            }
        }
        let direct = C::i() * K0 * Z0_OHM * sum + contact;
        let remainder = direct - residue / delta;
        let expected = decode(&row["remainder"]);
        assert!((direct - decode(&row["direct"])).norm() < 1e-12 + 1e-8 * direct.norm());
        assert!(
            (remainder - expected).norm() < 1e-12 + 1e-8 * expected.norm(),
            "{delta:?}: {remainder:?} expected {expected:?}"
        );
    }
}
#[test]
fn piecewise_cross_layer_profiles_keep_directed_projection_context() {
    let beta = 272.50016698349395;
    let stack = Stack::from_analytical_materials(Constant::vacuum(), Constant::vacuum())
        .analytical_layer(Constant::dielectric(4.), Length::centimetres(0.25))
        .analytical_layer(Constant::dielectric(2.25), Length::centimetres(0.35))
        .finalise();
    let ctx = context(&stack, beta, PlanarBackend::Scatter4);
    let source = LayerPoint::new(0, Length::centimetres(0.07));
    let observer = LayerPoint::new(1, Length::centimetres(0.29));
    let seed = ctx
        .residue(C::from(beta), CoupledPoleOrder::Count(1), source, observer)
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
            C::from(beta),
            CoupledPoleOrder::Count(1),
            ResidueFactorReference {
                source,
                observer,
                component,
            },
        )
        .unwrap();
    let v = [C::new(0.3, 0.1), C::new(0.2, -0.4), C::new(0.7, 0.2)];
    let profile = SourceProfile::piecewise_linear_segments(vec![
        (
            vec![Length::centimetres(0.07), Length::centimetres(0.25)],
            vec![v; 2],
        ),
        (
            vec![Length::centimetres(0.25), Length::centimetres(0.53)],
            vec![v.map(|x| x * C::new(0.4, 0.3)); 2],
        ),
    ])
    .unwrap();
    let fixed = FixedResidueProjection::new(
        SourceBasis::new(vec![profile.clone()]).unwrap(),
        ObservationBasis::new(vec![ObservationProfile::from_dimensionless_shape(profile)]).unwrap(),
        Pairing::SesquilinearL2,
        FixedProfileAssumption::DeclaredSpectrallyFixed,
    );
    let a = fixed
        .pole_subtracted(
            prepared(stack.clone()),
            &factors,
            PlanarBackend::Scatter4,
            ResidueFactorQuadrature::default(),
            controls(),
        )
        .unwrap();
    let b = fixed
        .pole_subtracted(
            prepared(stack),
            &factors,
            PlanarBackend::Transfer4,
            ResidueFactorQuadrature::default(),
            controls(),
        )
        .unwrap();
    for delta in [2., 1.] {
        let first = a
            .evaluate(beta + delta, GreenProjectionQuadrature::default())
            .unwrap();
        let other = b
            .evaluate(beta + delta, GreenProjectionQuadrature::default())
            .unwrap();
        let x = first.remainder_current_response_ohm_m2[0];
        let y = other.remainder_current_response_ohm_m2[0];
        assert!((x - y).norm() < 1e-12 + 1e-8 * y.norm());
        assert!(
            first.direct.evidence[0]
                .observation_split_positions_m
                .contains(&0.0025)
        );
    }
    assert!(
        a.evaluate(beta + 1e-12, GreenProjectionQuadrature::default())
            .is_err()
    );
}
