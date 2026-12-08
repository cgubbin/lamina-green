#![allow(dead_code, unused_imports)]
include!("support/modal_fixture.rs");
use lamina_green::{
    FixedProfileAssumption, FixedResidueProjection, ObservationBasis, ObservationProfile, Pairing,
    ResidueFactorQuadrature, ResidueFactorReference, ResidueProjectionQuadrature, SourceBasis,
    SourceProfile,
};
include!("support/projection_profiles.rs");
#[test]
fn separated_couplings_match_the_independent_direct_projection_and_chart_changes() {
    let profiles = FixedResidueProjection::new(
        sources(),
        observations(),
        Pairing::SesquilinearL2,
        FixedProfileAssumption::DeclaredSpectrallyFixed,
    );
    let started = Instant::now();
    for beta in [390.8154005915595, 304.7937680487596] {
        let ctx = context(&iso(), beta, PlanarBackend::Scatter4);
        let direct = profiles
            .project(
                &ctx,
                C::from(beta),
                CoupledPoleOrder::Count(1),
                ResidueProjectionQuadrature::default(),
            )
            .unwrap();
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
                    component = [i, j]
                }
            }
        }
        let chart = ctx
            .residue_factors(
                C::from(beta),
                CoupledPoleOrder::Count(1),
                ResidueFactorReference {
                    source: point(0.0039),
                    observer: point(0.0017),
                    component,
                },
            )
            .unwrap();
        let projected = profiles
            .project_factors(&chart, ResidueFactorQuadrature::default())
            .unwrap();
        let dense = projected.dense_green_residue_m2().unwrap();
        assert_eq!(projected.shape(), [3, 2]);
        let scale = direct
            .green_residue_m2()
            .iter()
            .map(|v| v.norm_sqr())
            .sum::<f64>()
            .sqrt();
        for (a, b) in dense.iter().zip(direct.green_residue_m2()) {
            assert!((*a - *b).norm() < 1e-10 * 0.0046 * 0.0046 + 1e-7 * scale)
        }
        let q = [C::new(0.2, 0.3), C::new(-0.4, 0.1)];
        let a = projected.apply_current(&q).unwrap();
        let b = direct.apply_current(&q).unwrap();
        for (a, b) in a.iter().zip(b) {
            assert!((*a - b).norm() < 1e-10 + 1e-7 * b.norm())
        }
        assert!(projected.apply_current(&[C::from(1.)]).is_err());
        let other = ctx
            .residue_factors(
                C::from(beta),
                CoupledPoleOrder::Count(1),
                ResidueFactorReference {
                    source: point(0.0011),
                    observer: point(0.0049),
                    component,
                },
            )
            .unwrap();
        let other = profiles
            .project_factors(&other, ResidueFactorQuadrature::default())
            .unwrap();
        for (a, b) in dense.iter().zip(other.dense_green_residue_m2().unwrap()) {
            assert!((*a - b).norm() < 1e-10 * 0.0046 * 0.0046 + 1e-8 * scale)
        }
        let separated_calls: usize = projected
            .source_evidence
            .iter()
            .chain(&projected.observation_evidence)
            .map(|e| e.evaluations)
            .sum();
        let direct_calls: usize = direct.evidence.iter().map(|e| e.point_evaluations).sum();
        assert!(separated_calls < direct_calls);
        println!(
            "beta={beta} direct_point_calls={direct_calls} separated_factor_calls={separated_calls} matrix_bytes={} coupling_bytes={}",
            dense.len() * 16,
            (projected.source_couplings_m().len() + projected.observation_couplings_m().len()) * 16
        );
    }
    println!(
        "P04 two-pole qualification_s={}",
        started.elapsed().as_secs_f64()
    );
}
