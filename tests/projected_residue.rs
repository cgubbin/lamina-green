// Shared fixture defines additional references used by neighbouring tests.
#![allow(dead_code, unused_imports)]
include!("support/modal_fixture.rs");
use lamina_green::{
    FixedProfileAssumption, FixedResidueProjection, ObservationBasis, ObservationProfile,
    ResidueProjectionQuadrature, SourceBasis, SourceProfile,
};
fn sources() -> SourceBasis {
    SourceBasis::new(
        vec![
            (
                [C::new(0.2, 0.3), C::new(1., -0.2), C::new(0., 0.4)],
                C::new(0.3, 0.2),
            ),
            (
                [C::new(1., -0.5), C::new(0., 0.3), C::new(0.7, 0.1)],
                C::new(-0.4, 0.1),
            ),
        ]
        .into_iter()
        .map(|(v, w)| {
            SourceProfile::new(
                [Length::centimetres(0.07), Length::centimetres(0.53)],
                vec![],
                move |z, _| Ok(v.map(|x| x * (1. + w * z.as_centimetres() / 0.6))),
            )
            .unwrap()
        })
        .collect(),
    )
    .unwrap()
}
fn observations() -> ObservationBasis {
    ObservationBasis::new(
        vec![
            (
                [C::new(1., 0.2), C::new(0.2, -0.1), C::new(0., 0.6)],
                C::new(0.2, -0.4),
            ),
            (
                [C::new(0., 0.4), C::new(1., 0.3), C::from(0.2)],
                C::new(-0.7, 0.2),
            ),
            (
                [C::from(0.3), C::new(0.4, 0.1), C::new(1., -0.2)],
                C::new(0.1, 0.3),
            ),
        ]
        .into_iter()
        .map(|(v, w)| {
            ObservationProfile::new(
                [Length::centimetres(0.07), Length::centimetres(0.53)],
                vec![],
                move |z, _| Ok(v.map(|x| x * (1. + w * z.as_centimetres() / 0.6))),
            )
            .unwrap()
        })
        .collect(),
    )
    .unwrap()
}
#[test]
fn nested_projection_matches_independent_closed_forms_and_units() {
    let start = Instant::now();
    let fixed = FixedResidueProjection::new(
        sources(),
        observations(),
        lamina_green::Pairing::SesquilinearL2,
        FixedProfileAssumption::DeclaredSpectrallyFixed,
    );
    for backend in [PlanarBackend::Scatter4, PlanarBackend::Transfer4] {
        for beta in [390.8154005915595, 304.7937680487596] {
            let result = fixed
                .project(
                    &context(&iso(), beta, backend),
                    C::from(beta),
                    CoupledPoleOrder::Count(1),
                    ResidueProjectionQuadrature::default(),
                )
                .unwrap();
            assert_eq!(result.shape(), [3, 2]);
            for line in include_str!("fixtures/projected_residue.csv")
                .lines()
                .skip(1)
            {
                let v: Vec<f64> = line.split(',').map(|s| s.parse().unwrap()).collect();
                if (v[1] - beta).abs() > 1e-8 {
                    continue;
                }
                let i = v[2] as usize * 2 + v[3] as usize;
                let expected = C::new(v[4], v[5]);
                assert!(
                    (result.green_residue_m2()[i] - expected).norm()
                        < 1e-10 * 0.0046 * 0.0046 + 1e-7 * expected.norm(),
                    "{backend:?} beta={beta} pair{i}: {:?} expected {expected:?}",
                    result.green_residue_m2()[i]
                );
            }
            let q = [C::new(0.2, 0.4), C::new(-0.3, 0.1)];
            let applied = result.apply_current(&q).unwrap();
            let matrix = result.current_response_residue_ohm_m().unwrap();
            for m in 0..3 {
                assert!(
                    (applied[m] - matrix[m * 2] * q[0] - matrix[m * 2 + 1] * q[1]).norm() < 1e-14
                )
            }
            assert!(result.apply_current(&[C::from(1.)]).is_err());
            for e in &result.evidence {
                assert!(e.point_evaluations > 0);
                assert!(e.minimum_transversality > 0.);
            }
        }
    }
    println!(
        "P03 scalar3x2 four projections elapsed_s={}",
        start.elapsed().as_secs_f64()
    );
}
